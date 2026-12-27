# Agent Note: 全拼整句连打的三处错键原型

Status: implemented

## Problem

按完一句才敲空格，句中的连续错键可能落在同一个词里。若先按单个音节修复，再给完整词评分，正确的词可能根本进不了词图。整句排序也就无从补救。用户关心最终首选和连打节奏，两者要分开量。

## Decision

`msime-engine` 的 `sentence-prototype` 特性默认关闭。用 `sentence::SentenceIndex::load` 在按键线程外读取同一代映射词库及二、三元表。`SentenceSession` 按下一个键更新一次结果，空格读取已有结果。试验没有改宿主会话、默认纠错、学习与上屏行为。

- 反向拼音树只枚举以新键结束的词。分支不存在就停止。相邻两键交换可跨音节。补键必须沿现有子节点推进。每词至多一次漏按、多按或交换，其余可为同排邻键替换。重复键按多按计一次。各词共用三次改动，换词时继承前驱已用次数。
- 每列按零到三处各留至多六条路径。仅在起点、前驱和词条相同时去重。扩展时加二元分，剪枝后算幸存路径的三元增量，缓存的三元分只参与终点排序。保留词边对齐，退格删除最后一列。输入上限 128 键，拒绝越界并保留原状态。
- 连续偏移可能相关，同一多音节词内的第二、第三次替换降低附加代价。跳过实按字母仍收全价。早期把两者一起打折，会让长词吞掉中间音节。键心输入有完整原拼时优先保留原拼，只有零改动路径复用既有词图的同音排序，关闭二次纠错并核对全长读音。
- 旧版 Lokey 的源码仅用于理解前缀有效性、有限分支和触点证据。旧路径出现过局部替换上限，不能据此推断新版本处理同词三错的方式。反向索引、全句累计和分层保留是本仓的实验选择。

### 音节恢复后的整句选字

第二批中三错且读音恢复的 471 条里，仍有 232 条整句选字错误。为分开衡量读音和选字，`SentenceSession::contextual` 只在相同读音、相同音节边界、相同字数下重排，不改变错键位置。原有 `SentenceSession::new` 作为同一构建里的对照。均在扩展时用二元表最高加分跳过不可能进入前六的前驱。

1. 展示首选前先检查词边界和禁词，暂不展示的备选延后到后台检查。同步取完整词库的整句读法，复用已有只读词图的词段、二元和前缀缓存。只在差异局限于长词或句末语气词时直接替换纠错首选。已有原拼的固定词不参加语义竞争。
2. 后台补查同音词，比较左、右搭配。以整句平均对数概率还原总分，再合入有上限的词图分差。模型是宿主提供的正向模型，替换前面的词会影响后文概率。与反向模型分别打分仍有差异。沿用已有的上文截断、未知字降权和模型失败回退。
3. 宿主在按键外启动 `ContextWorker`。每次追加前可 `poll`，编辑后 `submit`，空格只 `poll` 后读 `best`，上屏即 `clear`。最多一个执行中和一个待处理。结果必须通过同一会话同一版本的检查。已采纳的高分前缀只在向后延伸不超过三个音节、原改动仍一致、当前候选也存在时复用。退格、清空、换上文均失效。卸载时可直接丢弃工作线程，回放退出前用 `shutdown` 回收资源。

只读参考 Helios 的 Lokey 存档 `09d5b16` 中 `ViterbiDecoder.swift` 和 `NeuralSentenceScorer.swift` 的上界剪枝、固定读音替换和在计算繁忙时跳过语义打分。存档里的一条替换路径集中在句首，本分支检查句中位置。没有运行旧版或移植代码、模型。

## Alternatives considered

[原有字母级纠错](../bug-fix/2026-11-14-quanpin-letter-edits-and-rerank-margin.md)继续服务普通会话。直接扩大全句候选数量，无法恢复在成词前已丢弃的读音。等空格再纠错会把计算集中到上屏时。用精简词库同时接管正确输入的同音选择，第一批 200 个无错句里首选从 98 降到 91，原始读音却完整保留，因此保留现有字面路径。

## Consequences

原型只取每个读音前五项中权重至少一万、拼音不超过十二个字母的词，另建内存索引。长词、低频词和专名可能缺失。只接收小写全拼，使用标准键盘横向触点。键心误按组成另一个合法词时会倾向原拼。整句无解或禁词检查失败时可返回空。尚无生产候选列表、设备内存门槛及上屏事务接线。

## Testing

单测覆盖同词三替换、漏键加两替换、跨词总预算、交换和重按、逐键回退与重新输入一致、后文改变同音词及长句边界。回放只使用离线公开语料或合成数据。两组各 200 个不同句子来自仓库 typing-chat 和 typing-tatoeba 的 test 分区，保留来源编号，出处及许可见各 TSV 文件头。第二组在选词调整后使用。每句在中间同一标注词内生成两错和三错，各有键心、边缘和漏键混合三种扰动。边缘落点按两键中心连线的 54% 合成。目标汉字不传给解码器。

以下命令在仓库根目录运行，LEX 指向含主词库映射和二、三元表的绝对目录。输出依次为首选、逐键纳秒和原型恢复的读音。按原句配对重采样，三条扰动一起抽取。

```sh
work=$(mktemp -d)
export REPLAY="$work/cases.tsv"
python3 scripts/sentence_cases.py --batch 2 > "$REPLAY"
unset PROTOTYPE
OUTPUT="$work/off.tsv" cargo test -p msime-engine --release --lib sentence_replay::compare -- --ignored
PROTOTYPE=1 OUTPUT="$work/on.tsv" cargo test -p msime-engine --release --lib sentence_replay::compare -- --ignored
python3 scripts/sentence_report.py "$REPLAY" "$work/off.tsv" "$work/on.tsv"
```

第二组复核的 200 个无错句中，双方各有 105 句首选正确，无首选命中得失。两错 63/600 提到 228/600，三错 12/600 提到 239/600。三错仅看恢复读音是 471/600。还差的 232 条是读音正确、汉字不符。同词漏键混两次替换的首选只有 60/200。分母按受测样本保留，无结果算失败。

这些数值只对应本次离线词库和合成落点。基线跑只读全拼查询，原型返回一条整句且没有候选栏工作。均无额外神经重排，结果不代表真实键盘顶行、上屏或下一键的耗时。变更仍留在显式实验入口。接入前需补测真实落点、禁词和低频词覆盖、内存、无错误改、连续空格上屏与退格回编。

### 整句选字回放

下面的所有回放使用同一个 Release 二进制。除 LEX 外，MODEL 要指向宿主的 `rerank-model-small` 目录，含 lm_step.ort、model.json 和 vocab.json。按仓库的脚本准备当前平台的 ONNX Runtime 并设置 ORT_LIB_LOCATION。第三批来自 dev 和 warmup，去除 test 的所有原句，只用于固定方案后的复核。上游可能已经用这些分区开发，不能视为真实用户盲测。

```sh
python3 scripts/fetch_onnxruntime.py --target aarch64-apple-darwin
export ORT_LIB_LOCATION="$PWD/target/onnxruntime/aarch64-apple-darwin"
cargo build --release -p msime-onnx-rerank --features sentence-prototype --example sentence_context
runner=target/release/examples/sentence_context
work=$(mktemp -d)
unset BASELINE GAP_US PACE_US PROTOTYPE
for batch in 2 3; do
    export REPLAY="$work/batch-$batch.tsv"
    python3 scripts/sentence_cases.py --batch "$batch" > "$REPLAY"
    OUTPUT="$work/diagnostic" "$runner"
    for us in 0 8000; do
        BASELINE=1 GAP_US=$us OUTPUT="$work/base" "$runner"
        GAP_US=$us OUTPUT="$work/async" "$runner"
        python3 scripts/sentence_context_report.py "$REPLAY" "$work/base" "$work/diagnostic" "$work/async"
    done
done
```

诊断模式不计入上屏结果。只在末键后完整运行一次模型，用于区分漏召回和排序错误。设置 GAP_US 后，每键提交后台任务，末键到空格的间隔由回放器模拟，实际间隔单列记录。PACE_US 另外控制两次按键开始之间的间隔。未设置时连续压入全部字母。引擎没有等待时间。输出依次是末键文字、逐键纳秒、规范读音去掉分隔符、最终文字、诊断耗时或实测间隔纳秒、诊断候选、是否取到结果、空格取值纳秒。每组逐行检查读音一致和每键耗时条数，计入没有结果的失败。空格取值只包括轮询及读取已有首选。

本次在 Apple M5 Pro 上的同构建结果如下。模拟间隔设为 8 毫秒，受调度影响实测中位数约 12 毫秒。立即空格为整串字母也无间隔的压力条件。完整打分只说明这份模型的离线选字能力。

| 组别 | 对照 | 立即空格 | 模拟间隔空格 | 完整打分 |
| --- | ---: | ---: | ---: | ---: |
| 第二批音对字错 232 条 | 0 | 30 | 104 | 107 |
| 第二批同词三错 600 条 | 239 | 269 | 341 | 346 |
| 第二批同词两错 600 条 | 228 | 258 | 324 | 333 |
| 第二批无错 200 条 | 105 | 105 | 129 | 146 |
| 第三批同词三错 600 条 | 220 | 243 | 320 | 325 |
| 第三批同词两错 600 条 | 213 | 234 | 300 | 304 |
| 第三批无错 200 条 | 99 | 99 | 124 | 141 |

第二批的 232 条来自 97 个原句，165 条的目标在候选中，完整打分仍有 58 条选错，另有 67 条没有召回。试过先用模型按前文补单字再比较全句，命中降为 100 条，第二批无错句由对变错从 1 条升至 4 条，未采用。第三批同词三错在立即空格下改对 33 条、改错 10 条，模拟间隔下改对 103 条、改错 3 条。两批无错句在立即空格时均无损失，模拟间隔下第二批有 2 条损失。后续要分别约束无错句误改和空格前未及时返回的比例，不能靠延后上屏提高数字。当前原型未计宿主绘制、系统上屏、真实键间隔、内存峰值和功耗，不能据此判定设备端速度达标。

两批共 84,194 次按键。连续压入、末键立即空格，先关后开和先开后关的整体逐键 P95 分别从 0.1330 降至 0.1137 毫秒、从 0.1203 降至 0.1140 毫秒。细分仍有波动，例如第二轮无错组的逐键 P95 从 0.1793 升至 0.1883 毫秒。不能把整体值当作所有输入均无退步。

### 末键之前的增量语义解码

上一阶段只有收齐音节才能交出完整的模型请求。最后一个音节未闭合时，前一列常常没有可用的整句。比如“我觉得最重要的是打字的时候不用停下来”，即使连续按键时每两个字母之间有 30 毫秒，末尾 `la` 还没有给 `lai` 排序，最后立即空格仍可能得到“十大字”。

只读对照 Helios 存档 `09d5b16` 的 ViterbiDecoder.swift 第 917–930 行、第 1034–1065 行和 NeuralSentenceScorer.swift 第 1287–1334 行。借鉴了前缀可复用条件、繁忙时收窄分支以及缓存上下文投影。接下来描述的是本仓实现。没有执行旧版，也不能从存档确认现版 Lokey 使用同样的预测方式。

- 显式组合 `SentenceSession::incremental` 与 `ContextWorker::incremental`，两端共用同一份 `Arc<SentenceIndex>`。先在每次编辑前轮询，编辑后投递，空格只读已有结果。默认会话和 `contextual` 保持原有入口。输入线程保留最近五个字母范围内的有效边界、已恢复的读音和修改位置，只向后台传本次需要的短尾和边界，不向模型传入原始按键或触点。
- 后台对已有 3 至 31 个字的前缀枚举补一个字母后能形成完整音节的读法，按长尾优先至多五种。每轮在共同前缀处分叉，先退到最后一列相同的字母，再只算变化的后缀。模型共用这批整句的前缀，按每个读法分别选字。只用完整词库的前十二条会丢掉“是打字”这条切词，因而这里也复用主解码器的紧凑词图。主线程在未命中时走默认大小的即时词图，后台按十二条扩展备选。试算使用的是修复后的字母，发生过纠错时保留修改列表，不能用新切分替代实际输入。
- 每个预测只有一次机会。后一键先走原有三次编辑预算的主解码器，实按末字母、全长音节边界、紧凑首选、字数及全部编辑操作必须吻合。还须通过相同词库的完整候选和禁词检查。命中时不重复查词打分。预测尚未返回、分支未覆盖、触点改变了改键路径或模型失败时使用已完成的即时首选。上下文、退格、清空和重新输入作废旧请求，过期结果不会在上屏后补写。工作线程只有一个可覆盖的待处理请求，不在按键线程等待推理。
- 试过为每个按键保留十二条同步备选。极限压入时两批逐键 P95 都多约四微秒，因而将即时回退改为词典默认宽度。该优化需要继续监测低频整句召回，不能从整体 P95 推断每个分组都不变。

新增单测在同一个“明天”内替换三键，验证下一个字母尚未输入时不展示预判、最后一键输入即得整句、退格恢复实按、换字母与切换会话拒绝旧结果，以及模型晚到时不改首选。以下命令沿用上节的 MODEL、LEX、ORT_LIB_LOCATION 和 runner。TIMING 额外记录本键是否复用预测、最后两键开始时刻的实际间隔纳秒。空格间隔从末键返回到第一次读取的开始计时。GAP_US=0 不睡眠，不在空格启动模型。

```sh
unset BASELINE INCREMENTAL TAIL_KEYS
export TIMING=1 GAP_US=0 PACE_US=20000
export REPLAY="$work/continuous.tsv"
python3 scripts/sentence_cases.py --batch 4 > "$REPLAY"
OUTPUT="$work/off" "$runner"
INCREMENTAL=1 OUTPUT="$work/on" "$runner"
python3 scripts/sentence_advance_report.py --group "$REPLAY" "$work/off" "$work/on"
```

第四批从第三批打乱后的序列继续取 32 个新句，未使用前面三批原句。另可设置 PACE_US=0 连续压入整串字母，或者 TAIL_KEYS=1 只在最后两个字母间模拟打字间隔。这三种条件都在末键后立刻取首选，分别检验持续连打、无计算时间的回退和只给一个按键间隔时的复用。

在 Helios Apple M5 Pro 的同构建对照中，原 232 条先按每个字母间隔 20 毫秒重放。两组各分三段并行，末两键实际间隔中位数约 30 毫秒，末键后立即取首选。关闭时命中 32 条，开启时命中 98 条，改对 66 条且没有由对变错。216 条预测被复用，另 16 条回退。命中缓存不等于汉字正确，其中仍有 118 条错选。示例原拼的“十大字”恢复为“是打字”，同词三错 fsxi 也正确，合法读音 faxi 仍失败。

第二、三批合计 2,800 条，前面不留时间，只有末两键间隔设 16 毫秒，实测中位数约 24 毫秒。立即空格同词三错 512/1,200 提高到 663/1,200，同词两错 492/1,200 提高到 625/1,200。无错 204/400 提高到 281/400，其中“动词变位”被误改成“动词变为”。两组规范读音逐条相同。全串无间隔时两组均为 1,208/2,800，来不及生成预测。两轮连续压入的整体逐键 P95 均未增加，第一轮末键 P95 多约 0.8 微秒。原 232 条的全程回放中末键 P99 多约 11 微秒。本次只测引擎，没有实际绘制、上屏或 iPhone 端内存、温升与续航证据，不作为上线开关依据。

固定算法后复核第四批，全程模拟相同按键节奏。32 个原句共 224 条，立即空格 105 → 116，无错 18 → 20，同词两错 43 → 47，同词三错 44 → 49。没有由对变错，但新增命中只涉及三个原句。该组与原 232 条不同，保留了拼音也没修好的样本。不能把复用成功率或一组错题的提升直接当作整体输入准确率。

### 逐音节神经搜索和可选的白霜数据

已有的同音替换从第一条整句出发，每处只留一个替换项。当两处歧义互相影响、一个低频词在中间列已经掉出或词边界被切错，后续完整句子打分无从比较。现增加独立的词图搜索分支，在工作线程逐列预测，同一拼音可保留不同汉字路径。输入线程继续沿用纠错列和即时回退。特性、入口和资源都需显式开启。

- 仅在主解码已经修复好的读音上尝试，限定四至三十二个音节。保留单字及最长四个音节的整词，跨列接回低频词，每列用原有模型一次比较一批前缀，最多保留六条。重复前缀复用相同上文、相同已完成音节的列，后缀变动只丢弃分歧后的列。无效打分不加入新路径。所有补选都需通过整句过滤和长度检查。
- 新路径需要额外的分数优势，防止弱证据改写已有整句。冷启动先交付普通预测，神经搜索在同一工作线程继续。结果只在同一个预测请求仍有效时交付。末键校验拼音、原紧凑首选和纠错对齐；不会等待模型。失效、未命中和词库不匹配均走原路径。这里没有修改触点代价、三错预算或宿主事务。
- 公开数据只读参考 [白霜 v0.9.12](https://github.com/Kianuni/lokey-frost-pack/releases/tag/v0.9.12) 的构建格式，用外部只读目录内的 rime-frost.lokeypack，固定文件名、长度和 SHA-256。白霜精确全拼边、万象 LGRM 搭配、LNS6 单字局部投影分别可开关。万象在每列剪枝前查前十二项末端搭配，最后比较整句时按每个字间边界取最强的搭配。LNS6 只做独立消融，不使用话题记忆。未引入 Rime 运行库，未复制旧引擎源码，不分发词库或参数。数据来源、署名及不同组件许可见[上游声明](https://github.com/Kianuni/lokey-frost-pack/blob/v0.9.12/THIRD_PARTY_NOTICES.md)。
- 原先拼音正确而首选错误的 232 条中，67 条原来没有正确候选。诊断模式允许工作线程算完，用于区分未入池和入池后误排，不能当作立即上屏。第五批从第四批之后取 100 个原句，包含干净输入和同词两错、三错各三种。准确率按整句严格匹配，扰动样本按原句聚类解读。

运行命令沿用本笔记前面的 LEX、MODEL、runner 和 work。pack 指向只读目录，包含经核验的外部资源。每组都用相同的最新构建，关闭新增分支时仍启用上一阶段的逐键预计算。

```sh
unset BASELINE NEURAL FROST_DIR FROST_WORDS WANXIANG LNS6
export REPLAY="$work/independent.tsv"
python3 scripts/sentence_cases.py --batch 5 > "$REPLAY"
export TIMING=1 INCREMENTAL=1 GAP_US=0 TAIL_KEYS=1 PACE_US=16000
OUTPUT="$work/off" "$runner"
NEURAL=1 OUTPUT="$work/beam" "$runner"
FROST_DIR="$pack" WANXIANG=1 OUTPUT="$work/gram" "$runner"
FROST_DIR="$pack" WANXIANG=1 FROST_WORDS=1 OUTPUT="$work/words" "$runner"
python3 scripts/sentence_advance_report.py --group "$REPLAY" "$work/off" "$work/words"
```

取消 TAIL_KEYS 时每键都有间隔，PACE_US=0 时完全不留间隔。去掉 GAP_US 和 INCREMENTAL 后可从第六列核验候选覆盖。额外启用 LNS6=1 可比较局部投影。真机扩展的内存、发热、功耗和按空格至系统上屏延迟需要另测。

### 零拷贝映射、自有搭配表与主干收口

为消除跨仓依赖实验分支的孤岛状态并支持无 ONNX Runtime 的移动端链接，原型进一步补齐三项基础设施并合入 `responsay-main`（默认开关与出厂手感均不变）：

- **零拷贝整句索引**：`SentenceIndex::compile` 与 `SentenceIndex::mapped`（`crates/engine/src/lattice/sentence/image.rs`）将整句索引与字序表落盘为自校验 `sentence.idx`，绑定三张主表指纹，避免按键扩展时重复重建内存索引。
- **自有精简搭配表与去 ORT 解耦**：`sentence.colloc`（`MSQCLM01`，`crates/engine/src/lattice/sentence/colloc.rs`）仅保留精简只读搭配数据；`msime-onnx-rerank` 的 `mapped` 特性（`SharedMappedScorer` 与 `MSQ8LM01` 权重）不再依赖 `ort` 原生静态库，`runtime` 特性继续默认关闭。
- **调试下溢修复**：修复 `crates/engine/src/lattice/sentence.rs` 中五字母零编辑音节在 debug 溢出检查下的减法下溢。
- **默认关闭门禁不变**：`msime-engine/sentence-prototype` 与 `msime-onnx-rerank/mapped` 继续默认关闭；原自动开启门槛（跨词效果提升及真机 120Hz、内存、同机对照盲打）尚未满足，宿主出厂默认值不变。

#### 合入后待加固项（非阻塞）

- `sentence.colloc` 当前仅抽查首尾行并校验自哈希，未绑定 `msime-pinyin.mmap` 指纹；后续可补全全行 `first + count <= edges` 边界与主词库指纹校验。
- `sentence.idx` 映射快检可补充拼音字符集与树边字母一致性核验，避免篡改后的自哈希文件触发位移 panic。
- `crates/engine/src/lattice/ngram.rs` 中 `NgramTable::load` 的 SHA-256 计算条件包含 `test`，默认特性单测会额外开哈希线程（不影响非测试构建）。

### 移动端三次编辑路径复核

两次错键可以带来一条看似流畅的三次改写，尤其在漏一键、又碰到邻键时。若在词图只剩一种读音后再用语义模型选字，正确读音已经不可见。移动宿主可在挂载字序表后调用 `with_mobile_recall()`。其余宿主保留原行为。

- 只在至少九键、没有零编辑路径、没有强偏触、原有两轮复核仍选三次编辑时介入。每次从已有的一、二错路径各取至多六条，词图分含调整项须在原结果下方八分以内。原有词图、字序缓存、后台语义任务、空格提交均不增加候选或推理步骤。
- 用编辑次数、漏按、多按、换序、改动跨度、同词集中程度、受影响词数和位置等特征做成对逻辑回归。以词图分为单位，领先超过三分才改选。如果原先的错误集中在一个词且原字序领先超过两倍键心代价，改选还要多领先半分。字序不可比较或新路径触发禁词检查，保留旧决策。设置 `RESPONSAY_NO_SENTENCE_RECALL=1` 在复核时关闭，已映射的词库可继续用。
- 数据来自本仓 [整句语料](../../../../resources/eval/README.md) 的 dev 与 warmup，剔除 test 原句后保留 431 句。普通话语料来自 [Tatoeba](https://tatoeba.org/)（CC BY 2.0 FR，逐句作者在 `resources/eval/typing-tatoeba-v1.tsv`），另有本仓聊天样例。种子 261226，按词内与跨词邻键、漏键、重按、换序生成共 19,340 条。无字面路径时，在八分窗口内取首条命中目标读音的路径与每条错读路径配对，共 109,030 对。21 维特征差，负对数似然之和加十倍权重平方和，BFGS 从零开始，按词图系数归一化后保留三位小数，同一计数项合并查表。没有读取个人输入，也没有引入第三方词库、模型或运行时。
- 按 `scripts/sentence_cases.py --batch 1` 和 `--batch 2` 生成 400 句，各取原拼及四种无偏触错键，按同一顺序回放 2,000 条。输入时仅提供按键串，最后一键才请求结果，主机上分进程开关对照。Android 桥空格上屏 922 → 931，iOS 桥末键返回 928 → 937。两端均修正九条，未把正确整句改错。调试时已用这批样本挑阈值并修正过度改写，不能当作独立盲测。
- 另用种子 7718 给 450 条 test 原句生成 10,324 条含跨词的新组合，部分原句与上面重合。Android 桥首选 3,860 → 3,892，修正 34 条，损失两条，均为漏键加两个错键。无错 450 条的上屏文字均不变。上述只测主机合成输入，不能代表实际触点、真机内存和速度。

### 移动端句中孤立元音纠错

上一轮只处理没有原拼的三错路径。另一种歧义是拼音整串可切分，但错按相邻键使句中多切出一个独立元音。比如 `renfuomeishi` 切成「人夫哦没事」，正确的「人多没事」仍在一错词图内。两个移动端通过同一个 `with_mobile_recall()` 使用这项复核。

- 保留词库整词、强偏触、首尾语气词、称呼前缀「阿」和多个独立元音。只复核至少九键、五字、首条零编辑路径中的孤立 a、e 或 o。字序表须有效。一、二错束各最多看六条。候选须少一字，改动覆盖该元音，变动范围不超过编辑数，词图不降且字序提升。
- 复用已算好的列和字序状态。对词图分、字序分、词频、切分、改动范围和编辑类型等 16 个特征做一次 8 单元 ReLU 评分。隐藏层含偏置及输出权重共 144 个有符号字节，另存一个缩放值与输出偏置。单错超过零、双错超过二才改选。只有最终胜出的局部修复标记 `repaired_fragment`，本次放弃末键预测与整句同音改写，避免改动无关位置。空格不再算一次。
- 训练复用上轮的 dev 和 warmup 原句，剔除 test 以及重复原句，Tatoeba 署名见 `resources/eval/typing-tatoeba-v1.tsv`。合成错键种子 261226，原句 UTF-8 的 SHA-256 按大端对五取模，零留作验证。训练 331 个原句、3,302 组有候选的输入，验证 100 个原句、987 组。原读音正确时负例权重为五，正确读音的候选权重为三。舍弃原拼错误且所有候选都未命中的组。共 26,970 个训练对，按去分隔符的拼音标注，种子 1227，L-BFGS-B 最小化加权逻辑损失与二倍参数平方和，逐层对称 int8 量化。这些数字描述读音训练，移动端验收另按整句文字计分。
- 可用 `RESPONSAY_NO_FRAGMENT_REPAIR=1` 独立停用。以移动端资产目录设置 `DICT_PATH`，执行 `cargo test -p msime-engine --features sentence-prototype --lib fusion:: -- --ignored`，覆盖开关、释放后台线程后继续输入、强偏触、称呼与语气词。

### 移动端同音精排与空格

- 只在同一读音、相同长度且至少六字的整句中比较原首选和最多六个备选。沿用当前有效的词图、词条屏蔽、强词、前缀及局部纠错结果。改字不超过三处，不能凭模型猜测「他、她、它」之间的替换。原词图覆盖的三字及以上词条不参与即时替换。
- 移动端首选、提前预测及无语义线程的低内存路径共享一份 `student.q8`。小模型只改候选顺序，不直接写入文本。已经显示的候选参与有限行数的语义比较，早批次暂借的末位会在完整搜索之前还原。后台超出截止时间、版本已变或发生清空时，结果作废。主动关闭语义的宿主可保留原配置。内存降级的宿主可用 `with_mobile_distill()` 复用已有字序表，无需语义权重或新线程。
- 训练用 [Tatoeba 贡献者公开的普通话句子](https://downloads.tatoeba.org/exports/per_language/cmn/)，按[下载页](https://tatoeba.org/en/downloads)所列 [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/) 署名。原始 `cmn_sentences_detailed.tsv.bz2` 的 SHA-256 为 `75c63bf363f524c806fb4a62f25f7764fba047140cb52f8d4a54ed3443111ca3`。转简体、去标点、按目标去重，排除既有测试和手机保留集，以无调拼音 SHA-256 的前四字节按大端对十取余，0 至 7 训练，8 开发，9 留出。三份各有 54,680、6,934、6,926 句。54,358 个训练组可形成 265,591 对同音比较。语料、键入记录和原句不随引擎分发。
- 其余来源为[AISHELL-1](https://www.openslr.org/33/) 和 [AISHELL-3](https://www.openslr.org/93/) 普通话文字转写（北京希尔贝壳科技有限公司，[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)）、[LCCC-base 训练分区](https://huggingface.co/datasets/silver/lccc/tree/5bd582fa28cd7143f2f9c852e08e23089d677c44)（[thu-coai/CDial-GPT](https://github.com/thu-coai/CDial-GPT)，[MIT © 2020 lemon234071](https://github.com/thu-coai/CDial-GPT/blob/master/LICENSE)）。使用公开转写和训练分区生成无调全拼。同组比较只用当前合法候选，训练截取 Tatoeba 与 AISHELL-3 的 431,359 对、AISHELL-1 的 512,159 对和 LCCC 的 440,470 对。先以同读替换作为负例，独立预训练局部编码器十轮。输入法不上传用户输入或在设备上训练。
- [VimeML Chinese v2 20M](https://huggingface.co/Voltline/vimeml-zh-v2/tree/4f2432b38d686d1079ea9cadb0f2d6be539dd995) 仅用于离线打分。感谢 Voltline 与 VimeML contributors。原项目提供 [GPL-3.0-or-later](https://huggingface.co/Voltline/vimeml-zh-v2/blob/4f2432b38d686d1079ea9cadb0f2d6be539dd995/LICENSE)、[附加许可](https://huggingface.co/Voltline/vimeml-zh-v2/blob/4f2432b38d686d1079ea9cadb0f2d6be539dd995/LICENSE-EXCEPTION)和[训练数据署名](https://huggingface.co/Voltline/vimeml-zh-v2/blob/4f2432b38d686d1079ea9cadb0f2d6be539dd995/NOTICE.md)。混合任务与语言分差的权重为 1 比 10，除以温度 2 后取 sigmoid。将教师偏好与已知整句、局部正误加权平均，三项权重为 1、2、0.6。缺少明确硬标签时只用有监督的项。按候选对数量的平方根倒数平衡，同批内 LCCC 和 AISHELL-1 样本分别乘以 0.55 和 0.2。AdamW 训练，批大小 4096，种子 20261227，采用第 14 轮量化参数。不同设备重复训练有浮点差异，以已导出的 q8 文件和下列摘要为准。
- 词表覆盖 4,093 个常见汉字，另有未收录、句首、句末三行。变动位置各看左右两字，五个十六维向量经过共享的 80 → 40 → 8 网络，最多累加三处差值。未收录的中心字跳过神经网络差值，仍保留已知一侧的频次。另按训练库单字和最常见的 12,000 种相邻字对，分别取变字及左右相邻对的对数频次之差和均值。相邻字频统计还使用了 [AllenAI C4 中文训练数据](https://huggingface.co/datasets/allenai/c4/tree/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/multilingual)。C4 数据库依 [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/) 提供。
- 64 个词图及字序特征、6 个频率特征、8 个局部网络差值送入 78 → 24 → 12 → 1 分类器。前 80,654 字节依次存放词表、向量、标准化参数及五层网络。其后是 P16A 标记、字对总数、单字表、行偏移、右字编号和计数。小端、行优先，编译时校验长度、偏移、编号和顺序。总长 128,952 字节，SHA-256 为 `ff0069fc9feb5ecc665bb1b565ab6a66716d88b31913e4aad8e46299ccc5dde4`。前排按分数大于 0.8、与第二名不平分选择。靠后词典候选要求分数大于 1.5 且分差大于 0.5。
- 若没有拿到完整预测，后台在交付现有答案与下一键预测之后，用本键剩余的 18 至 24 毫秒总预算复核原拼长句。复核时按键、触点、上文、版本与当前展示均须匹配。不挤掉能改变首选或带来高置信前缀的常规结果。要求相对实际展示句的模型与综合优势都至少 2.5。复核的结果单独存放，只供 `poll_ready` 取一次，不更新下一键的前缀。
- 完整搜索明确击败原首选，且只替换非长词中的一个字时，`confirmed_homophone` 可帮助宿主识别这对候选。宿主仍须核实读音、切词、用户词、置顶和显示状态。清空、换上文、重打及退格会使证据失效。可用 `RESPONSAY_NO_FULL_SETTLE=1` 与 `RESPONSAY_NO_SEMANTIC_CONFIRM=1` 依次隔离复核和确认。
- `RESPONSAY_NO_DISTILL=1` 停用学生精排，`RESPONSAY_NO_FAST_SPACE=1` 恢复英文完整拼写的前缀查找及新会话的 32 组历史缓存。设 `DICT_PATH` 指向移动端词库，运行 `cargo test --locked -p msime-engine --features sentence-prototype --lib distilled_preview -- --ignored`。配对测试分别用默认值和两个开关运行 `cargo test --release --locked -p msime-engine --features sentence-prototype --lib mobile_first_candidate_replay -- --ignored --nocapture`。候选生成、整句刷新和清空耗时分开记录。端到端写入时间需另在宿主测量。
