# AGENTS.md

架构边界、原生界面迁移（`packages/ui` 只修缺陷、设置说明收进标题旁「?」）与平台覆盖面见 [ARCHITECTURE.md](docs/ARCHITECTURE.md)，贡献流程见 [CONTRIBUTING.md](.github/CONTRIBUTING.md)。静态校验与笔记格式由 `scripts/run-checks.sh`、`pnpm run verify-notes` 强制执行，本文只留非机械操作、真机安全与发版边界：

## 改动、语言与代码健康

- **范围与默认手感保护**：只暂存明确路径（禁 `git add -A`），一 issue 一 PR（`Fixes #N`，有缺口写 `Refs #N`），同轮调查合并单条评论；**平台对齐只求能力可达，未经单独授权严禁改既有出厂默认值或缺字段读法**（差异只记笔记）。
- **代码健康**：新断言写行为测试（禁向 `platforms/{harmony/tests/run.sh,android/check-host.sh}` 加源码 `grep`）；禁往巨型宿主文件塞新业务（拆同目录新文件）；运行时外部资源须编译期钉死主机、文件名与摘要。
- **中文与决策笔记**：新增/触及的代码注释、PR 标题（保留英文 `type(scope): ` 前缀）与正文、评论及 review **一律用简体中文**，禁加 AI 署名或 `Co-Authored-By`；非平凡改动在 `.agents/notes/` 就地更新或新建笔记并过 `pnpm run verify-notes`。
- **界面截图**：视觉改动保留原图并经 `sugi up`（回退 `files.catbox.moe`，禁用广告站，禁含真实输入/账号/路径）上传字节回验后嵌入 PR 正文。

## 真机、构建与本机安装

- **原生宿主与模拟器**：产品本体是 `platforms/<os>` 原生宿主（禁拿 Tauri `apps/desktop` 当产品验收；Xcode 27 看画面开 `DeviceHub.app` 而非已移除的 `Simulator.app`）；改文件/权限/安卓资源合并前须过本机 Android API 28/35 模拟器，触及 `verify-local.sh` `special_checks` 须本机实跑。
- **整包安装**：本机「安装 / 更新安装」须用 `platforms/macos/package-release.sh` 打完整 universal 包替换 `/Applications/MSIME.app` 并启动装好内嵌 `水杉输入法.app`（禁只跑 `platforms/macos/scripts/install.sh`）。
- **构建水位与清理**：新起构建前查 `df -h ~`（`< 50 GB` 禁在本机起新构建树），只用规定 `target/` 与 `target/macos-isolated`（Windows 仅改原生复用 `-RustOutputs`）；删 worktree 前须用 `lsof +D` 与 `pgrep` 查**整个 worktree 目录**并确认分支已并入。

## 合并与发版

- **推送与合并纪律**：推送前查 `gh pr list --head <branch> --state all` 防推已合并死分支；`develop` 红着先修红，连合相关 PR 须逐个 `update-branch` 等全绿（含 `android-device-pr` 与正文自设条件）并核对 `headRefOid == HEAD` 后再合，禁用 `--admin` 或改旧回归测试前提迁就新改动。
- **发版例外**：先把 `platforms/<os>/version.txt`（macOS 含 `build-number.txt`）经 PR 合入 `develop`，再切 `release/<版本号>` 向 `main` 开 PR 用 **merge commit** 合入（禁 squash）；`main` 无后缀且独占 `@msime/web-engine` `publish`，`develop` 加 `-beta`，其余分支加 `-alpha`。
