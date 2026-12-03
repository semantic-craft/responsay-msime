# W4 云候选服务（人工部署手册）

目标：阿里云杭州 ECS `<CLOUD_IME_HOST>`。本变更只交付服务与手册，**不登录、不部署该机器**。上线必须由协调者人工放行，确认 `<CLOUD_IME_DOMAIN>` 的 DNS、TLS、访问令牌及词库许可后由操作者执行下列步骤。

## 构建与配置

在构建机执行 `cargo build --release -p cloud-ime-server`，将对应 Linux 架构的二进制交给操作者。服务账户使用预先创建的无登录账户 `cloud-ime`，二进制放 `/opt/cloud-ime/bin/cloud-ime-server`。在 `/opt/cloud-ime/lexicon/` 放入拼音词库（`msime-pinyin.mmap` 或 `msime-pinyin.db`）和英文词库（`msime-english.mmap` 或 `msime-english.db`）。推荐同时提供 `msime-bigram.bin` 和 `msime-trigram.bin`。可选 `sentence-model.safetensors` 由引擎启用 `SentenceModel` 重排；服务不调用远程大模型。

先创建 `/etc/cloud-ime` 目录（`0750`、`root:cloud-ime`），再创建 `/etc/cloud-ime/server.env`（`root:root`、`0600`），使用原生安全输入设置非空 `CLOUD_IME_BEARER_TOKEN`，不要把真实值粘贴进命令历史、PR 或日志。此文件还可配置：

```ini
MSIME_LEXICON_DIR=/opt/cloud-ime/lexicon
CLOUD_IME_TIMEOUT_MS=120
```

未设置令牌时关闭鉴权；生产必须设置。空令牌视为配置错误，拒绝启动。令牌必须是 1–4096 字节可见非空白 ASCII（`33..=126`）；任何空格或控制字符均拒绝启动。默认监听 `127.0.0.1:8787`；`--listen` 可覆盖。服务不记录请求正文、上下文或令牌。失败响应仅返回固定错误码，不回显输入。

## systemd

由操作者创建 `/etc/systemd/system/cloud-ime-server.service`：

```ini
[Unit]
Description=Responsay cloud IME candidates
After=network.target

[Service]
Type=simple
User=cloud-ime
Group=cloud-ime
EnvironmentFile=/etc/cloud-ime/server.env
ExecStart=/opt/cloud-ime/bin/cloud-ime-server --trending-tsv /etc/cloud-ime/trending.tsv
Restart=on-failure
RestartSec=2
TimeoutStopSec=10
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
MemoryMax=1G
TasksMax=64
LimitNOFILE=4096

[Install]
WantedBy=multi-user.target
```

先创建可由 `cloud-ime` 读取的空 `/etc/cloud-ime/trending.tsv`（如 `root:cloud-ime`、`0640`），不要对词库授予写权限。操作者在人工放行后执行 `systemctl daemon-reload` 与 `systemctl enable --now cloud-ime-server`。本地 `GET http://127.0.0.1:8787/healthz` 应返回 `status: "ok"`；该端点无鉴权，只包含资源/缓存状态，不含输入。

## Caddy TLS

域名占位符必须先经协调者确认再替换，不能把裸 IP 当 iOS ATS 的 HTTPS 地址：

```caddyfile
<CLOUD_IME_DOMAIN> {
    request_body {
        max_size 16KB
    }
    reverse_proxy 127.0.0.1:8787
}
```

使用现有 Caddy 服务账户与证书存储。人工验证配置、重载 Caddy 后，经 HTTPS 请求 `/healthz`；候选端点验证缺令牌 `401` 和正确令牌 `200`。不要开放 `8787` 公网端口。服务端自行限制请求体为 16 KiB；经 Caddy 的超大请求可能先返回 `413`，JSON 字段非法统一返回 `400`。

## 协议与边界

`POST /v1/ime/cloud-candidates`，`Content-Type: application/json`：

```json
{"pinyin":"nihao","raw":"nihao","scheme":"quanpin","segments":["ni","hao"],"limit":8,"context":"","client_req":"synthetic-1"}
```

`pinyin`、`raw` 必填，1–128 字节可打印 ASCII，`pinyin` 不得为纯空白；`scheme` 为 `quanpin`（默认）或 `shuangpin`，表示客户端来源方案。**`pinyin` 始终是客户端已展开的全拼**（允许空格或 `'` 分隔），双拼原码放 `raw`；不重复解码双拼。`segments` 是全拼分段描述，`client_req` 是不回显的可选字符串标识，两者不改变解码。`limit` 默认 8，钳位 1–16；`context` 默认空，取末尾 64 个 Unicode 标量，所有描述字段也拒绝控制字符。语法或类型错误返回 `400`。客户端应以自己的 `client_req`/当前组字代次丢弃过时 HTTP 回包。

响应为 `{candidates: [{text, pinyin, score}], latency_ms, source, cache_hit}`；`score` 保留引擎权重，候选来自原生引擎：先解码 6 条路径，首选为整句且读音逐字匹配输入时再扩展至 64 条；纠错输入保持小池控制尾延迟。词典、热词和英文候选保留引擎原位；仅在连续整句区块内部优先覆盖不同词长分区，保留组内原始顺序；不应用该字段重新排序。UTF-8 字符串拒绝控制字符，完整响应不超过 4096 字节。`latency_ms` 是服务端处理时间（含排队，不含网络），超时返回 `504`，内部故障返回 `503`。默认总请求预算 120 ms；超时中的阻塞解码无法抢占，但继续持有唯一并发许可，后续请求在预算内排队或超时，不能无限生成阻塞任务。

鉴权在启动时仅保存 SHA-256 摘要，请求对固定 32 字节摘要做完整 XOR 比较，比较工作量不随密钥长度或正确前缀变化。

缓存容量 16,384，以 `(pinyin, scheme, context, trending_epoch, limit)` 为键。仅保存候选，不保存请求描述字段。服务显式关闭 `local_modes` 的全部开关，不产生日期菜单或时钟候选；服务为无学习只读会话，跨请求清空组字和上下文。健康字段 `lexicon_loaded` 表示词库会话就绪；`reranker_mode: "engine_native"` 表示原生整句重排路径；引擎按有效性加载可选 n-gram / SentenceModel 资源，缺失或损坏时退回词库路径，不把仅存在的文件宣称为已加载模型；热词数量和缓存容量为实时值。

## 热词原子刷新

TSV 每行 `pinyin<TAB>word<TAB>weight`，全拼用 `'` 分音节，如：

```tsv
ni'hao	拟好云端	9000000
```

热词为引擎 Overlay，参与原词库检索与排序，不是额外硬编码候选表。限制 512 KiB、8192 条，正整数权重；空文件清除热词。必须先写同目录新文件，校验并设好读取权限，再用原子 rename 替换 `trending.tsv`，避免读取半文件。然后由操作者执行：

```sh
systemctl kill --kill-who=main --signal=HUP cloud-ime-server
```

Unix 在监听就绪前注册 `SIGHUP` 句柄，信号立即触发读取；每 500 ms 同时检查 mtime/大小，无信号也在正常负载下 2 秒内生效。解析和安装都在阻塞线程中完成；Overlay 成功替换后推进 `trending_epoch`，旧缓存不再命中，连接保持可用。非法文件保留旧 Overlay 与 epoch，只记录固定拒绝信息。更新后检查 `trending_terms_count` 并查询新词；回滚用旧 TSV 原子替换并发送同一信号。词库与模型本身升级须重启服务，不支持就地覆写被映射的文件。

## 决策

复用引擎原生整句路径与 bigram/trigram，避免自由文本生成产生幻觉。单会话加有界许可最易核对状态隔离，也限制 ECS 内存与线程数；代价是冷请求串行，容量扩展应先量测再调整固定池大小。启用换位及漏/多字母纠错，云端不探索邻键替换，以约束搜索量和尾延迟。不猜补完整音节；`qukanhuahaishiquhuachuan` 与 `qukanhuahaihaishiquhuachuan` 分别覆盖“去看花还是去划船”与“去看花海还是去划船”，预期候选的拼音必须与各自输入一致。原生池中的同结构同音字变体会挤满有限名额，因此返回前保留分词结构多样性，不生成引擎以外的句子。曾考虑每请求创建会话（并行隔离简单），但词库打开与模型预热增加尾延迟；也考虑独立热词结果拼接（刷新容易），但绕过引擎排序与 Overlay 删除语义，均不采用。
