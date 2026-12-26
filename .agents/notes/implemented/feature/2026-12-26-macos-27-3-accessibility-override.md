# Agent Note: macOS 27.3 系统与 App 保护覆盖四态判定与早退权限探针

Status: implemented

## Problem

macOS 27.3 将原有的辅助功能全局开关收紧为「系统与App保护覆盖（System & App Protection Override）」，拆出「选取App（Choose Apps）」单应用范围与「覆盖系统保护（Override System Protections）」全局范围两档，并在运行中进程获授全局权限后保留旧进程的 `CGPreflightPostEventAccess()` 拒绝缓存。原有实现仅调用无选项的 `AXIsProcessTrusted()`：

1. 用户误选单应用范围时，`AXIsProcessTrusted()` 仍返回真值，`MSIMEGlobalVoiceCoordinator` 尝试创建全局 `CGEventTap` 失败却无法区分「范围受限需升级全局覆盖」与「已获全局覆盖但旧进程需重切刷新」，`EditableShiftFocus` 也会对未获授权的前台应用发起无效跨进程 AX 查询。
2. 外部本机权限导引工具无法在不触发 `ProcessExitGuard` 或占用 `IMKServer` 连接的前提下，以目标输入法自身签名身份探测真实四态 TCC 状态。

本篇与[macOS 跨输入法语音快捷键](2026-11-02-macos-global-voice.md)部分重叠，保留其全局语音生命周期、后台项登记与交付边界，仅升级 macOS 27.3+ 下的权限状态机与启动前探针契约。

## Decision

新增头文件 `platforms/macos/src/core/MacOSAccessibilityOverride.h`，以运行时 `dlsym(RTLD_DEFAULT, ...)` 动态解析 `kAXTrustedCheckOptionTargetBundleIdentifier` 与 `kAXTrustedCheckTargetAllApplications`（`"*"`），在不抬高最低部署目标 SDK 的前提下统一提供四态评估：

- `granted`：macOS 27.3+ 全局目标 `"*"` 获准且 `CGPreflightPostEventAccess()` 为真（27.0–27.2 为进程获准且事件通道为真；27.0 之前维持原有进程二态）。
- `needs_restart`：全局目标已获准，但当前运行进程的 `CGPreflightPostEventAccess()` 仍为旧缓存假值；`MSIMEGlobalVoiceCoordinator` 提示切换一次输入法或重新登录刷新事件通道，不再重复弹出系统授权请求。
- `limited`：macOS 27.3+ 下 `AXIsProcessTrusted()` 为真而全局目标 `"*"` 为假（即仅授予了部分单应用）；协调器附带全局目标 `"*"` 预热系统设置「最近请求」列表，并按 `SecurityPrivacyExtension.appex` 的 `.loctable` 本地化面板名提示升级为「覆盖系统保护」。
- `denied`：进程未获任何授权；协调器按全局目标请求授权并提示对应系统设置面板名。

`EditableShiftFocus` 的两次权限门禁改调 `IsTargetBundleAccessibilityTrusted(clientBundle)`：在 macOS 27.3+ 上按当前客户端 `bundleIdentifier` 精确查询目标授权，仅授权无关应用时立即保守拒绝，不改变任何出厂默认开关或手势判定。

`input_method_main.mm` 在安装 `ProcessExitGuard`、初始化 `NSApplication`、加载 `MSIMEBackend.dylib` 及注册 `IMKServer` 之前优先处理 `--macos-perm-probe <path.json> [--prompt]`（自动忽略 Launch Services 注入的 `-psn_*` 参数），原子写出 `macos-perm-probe-v1` JSON 后直接返回退出码，不影响正常输入法或独立设置窗口启动。

## Alternatives considered

- 直接将 CMake 部署目标与编译 SDK 锁死到 macOS 27.3 并硬编码新常量符号：实现最直接，但会破坏旧版 macOS 构建兼容性与跨机器编译；运行时 `dlsym` 查询可在同一二进制中兼容旧系统与 27.3+。
- 仅在外部工具里读取系统 `TCC.db` 判断输入法权限：普通用户态进程受 SIP 与 Full Disk Access 保护无法直读系统级 TCC 库，且无法获知运行中进程的事件通道缓存态；由宿主可执行文件自身提供非激活早退 `--macos-perm-probe` 才能拿到内核对当前签名的真实裁决。

## Consequences

跨输入法全局语音与仅可编辑框 Shift 切换在 macOS 27.3+ 下能准确区分 `limited` 与 `needs_restart`，不再把单应用受限授权误判为完整可用，也不在已授权待刷新态重复触发授权框。外部权限工具可通过 `--macos-perm-probe` 零副作用读取四态 JSON。`EditableShiftFocusTest` 新增跨系统版本四态矩阵、目标 `bundleIdentifier` 范围隔离、面板名解析与早退探针参数校验回归。
