#pragma once
#import <AppKit/AppKit.h>
#import <ApplicationServices/ApplicationServices.h>
#import <CoreGraphics/CoreGraphics.h>
#import "EditionIdentity.h"
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <unistd.h>

namespace msime::mac {

// macOS 27.3+「系统与App保护覆盖」四态模型：区分完整全局放行、旧进程事件缓存未刷新、仅单应用受限放行与未授权。
enum class AccessibilityTrustState {
    Granted,
    NeedsRestart,
    Limited,
    Denied,
};

struct MacOSVersion {
    NSInteger major = 0;
    NSInteger minor = 0;
    NSInteger patch = 0;
};

struct AccessibilityTrustSnapshot {
    AccessibilityTrustState state = AccessibilityTrustState::Denied;
    bool processTrusted = false;
    // -1 表示当前系统无 27.3 全局目标查询键，0 表示未获全局覆盖，1 表示已获全局覆盖。
    int allAppsTrustedTriState = -1;
    bool postEventTrusted = false;
};

inline const char *AccessibilityTrustStateName(AccessibilityTrustState state) {
    switch (state) {
    case AccessibilityTrustState::Granted: return "granted";
    case AccessibilityTrustState::NeedsRestart: return "needs_restart";
    case AccessibilityTrustState::Limited: return "limited";
    case AccessibilityTrustState::Denied: return "denied";
    }
    return "denied";
}

inline bool ParseMacOSVersion(NSString *raw, MacOSVersion *out) {
    if (!raw || !out) return false;
    NSString *trimmed = [raw stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    if (!trimmed.length) return false;
    NSArray<NSString *> *parts = [trimmed componentsSeparatedByString:@"."];
    if (!parts.count || !parts[0].length) return false;
    NSScanner *majorScanner = [NSScanner scannerWithString:parts[0]];
    NSInteger major = 0;
    if (![majorScanner scanInteger:&major] || !majorScanner.atEnd || major <= 0) return false;
    NSInteger minor = 0;
    if (parts.count > 1 && parts[1].length) {
        NSScanner *minorScanner = [NSScanner scannerWithString:parts[1]];
        if (![minorScanner scanInteger:&minor] || !minorScanner.atEnd || minor < 0) minor = 0;
    }
    NSInteger patch = 0;
    if (parts.count > 2 && parts[2].length) {
        NSScanner *patchScanner = [NSScanner scannerWithString:parts[2]];
        if (![patchScanner scanInteger:&patch] || !patchScanner.atEnd || patch < 0) patch = 0;
    }
    *out = {major, minor, patch};
    return true;
}

inline MacOSVersion CurrentMacOSVersion(NSDictionary<NSString *, NSString *> *environment = NSProcessInfo.processInfo.environment) {
    MacOSVersion parsed;
    if (ParseMacOSVersion(environment[@"MACOS_PERM_OS_VERSION"], &parsed)) return parsed;
    const NSOperatingSystemVersion host = NSProcessInfo.processInfo.operatingSystemVersion;
    return {host.majorVersion, host.minorVersion, host.patchVersion};
}

inline NSString *FormatMacOSVersion(MacOSVersion version) {
    return [NSString stringWithFormat:@"%ld.%ld.%ld",
            static_cast<long>(version.major),
            static_cast<long>(version.minor),
            static_cast<long>(version.patch)];
}

inline bool IsMacOS270OrLater(MacOSVersion version) {
    return version.major >= 27;
}

inline bool IsMacOS273OrLater(MacOSVersion version) {
    return version.major > 27 || (version.major == 27 && version.minor >= 3);
}

// 兼容较低部署目标 SDK，运行时经 dlsym 解析 macOS 27.3 新增的 TCC 目标范围符号。
inline NSString *LoadAXCFStringSymbol(const char *symbolName) {
    void *symbol = dlsym(RTLD_DEFAULT, symbolName);
    if (!symbol) return nil;
    const CFStringRef *refPtr = reinterpret_cast<const CFStringRef *>(symbol);
    return (refPtr && *refPtr) ? [(__bridge NSString *)(*refPtr) copy] : nil;
}

inline NSString *TargetBundleOptionKey() {
    return LoadAXCFStringSymbol("kAXTrustedCheckOptionTargetBundleIdentifier");
}

inline NSString *TargetAllApplicationsValue() {
    NSString *value = LoadAXCFStringSymbol("kAXTrustedCheckTargetAllApplications");
    return value.length ? value : @"*";
}

// 纯函数判定四态：27.3+ 区分全局覆盖、已授权待重启刷新事件通道、仅单应用 Choose Apps 受限与未授权。
inline AccessibilityTrustState EvaluateAccessibilityTrustState(
    MacOSVersion osVersion,
    bool processTrusted,
    int allAppsTrustedTriState,
    bool postEventTrusted) {
    if (IsMacOS273OrLater(osVersion)) {
        const bool globalTrusted = (allAppsTrustedTriState >= 0)
            ? (allAppsTrustedTriState > 0)
            : (processTrusted && postEventTrusted);
        if (globalTrusted) {
            return postEventTrusted ? AccessibilityTrustState::Granted : AccessibilityTrustState::NeedsRestart;
        }
        return processTrusted ? AccessibilityTrustState::Limited : AccessibilityTrustState::Denied;
    }
    if (IsMacOS270OrLater(osVersion)) {
        if (!processTrusted) return AccessibilityTrustState::Denied;
        return postEventTrusted ? AccessibilityTrustState::Granted : AccessibilityTrustState::NeedsRestart;
    }
    return processTrusted ? AccessibilityTrustState::Granted : AccessibilityTrustState::Denied;
}

inline AccessibilityTrustSnapshot QueryAccessibilityTrustSnapshot(MacOSVersion osVersion = CurrentMacOSVersion()) {
    const bool processTrusted = AXIsProcessTrusted() != false;
    int allAppsTriState = -1;
    if (IsMacOS273OrLater(osVersion)) {
        NSString *targetKey = TargetBundleOptionKey();
        if (targetKey.length) {
            NSDictionary *options = @{targetKey: TargetAllApplicationsValue()};
            allAppsTriState = AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)options) ? 1 : 0;
        }
    }
    const bool postEventTrusted = CGPreflightPostEventAccess() != false;
    const AccessibilityTrustState state = EvaluateAccessibilityTrustState(
        osVersion, processTrusted, allAppsTriState, postEventTrusted);
    return {state, processTrusted, allAppsTriState, postEventTrusted};
}

inline AccessibilityTrustState QueryAccessibilityTrustState(MacOSVersion osVersion = CurrentMacOSVersion()) {
    return QueryAccessibilityTrustSnapshot(osVersion).state;
}

// 针对单宿主 AX 元数据读取做目标应用范围校验，避免 27.3+ 下仅授权了无关应用时误放行。
template <typename TargetChecker>
inline bool EvaluateTargetBundleAccessibilityTrust(
    NSString *bundleID,
    MacOSVersion osVersion,
    bool processTrusted,
    TargetChecker &&targetChecker) {
    if (!IsMacOS273OrLater(osVersion)) return processTrusted;
    NSString *trimmed = [bundleID stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    NSString *target = trimmed.length ? trimmed : TargetAllApplicationsValue();
    return targetChecker(target);
}

inline bool IsTargetBundleAccessibilityTrusted(
    NSString *bundleID,
    MacOSVersion osVersion = CurrentMacOSVersion()) {
    const bool processTrusted = AXIsProcessTrusted() != false;
    return EvaluateTargetBundleAccessibilityTrust(
        bundleID,
        osVersion,
        processTrusted,
        [&](NSString *target) -> bool {
            NSString *targetKey = TargetBundleOptionKey();
            if (!targetKey.length) return processTrusted && (CGPreflightPostEventAccess() != false);
            NSDictionary *options = @{targetKey: target};
            return AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)options) != false;
        });
}

// 主动申请或升级全局覆盖权限，并在 27.3+ 预热系统设置「最近请求」列表。
inline void RequestGlobalAccessibilityOverridePrompt(MacOSVersion osVersion = CurrentMacOSVersion()) {
    NSMutableDictionary *options = [NSMutableDictionary dictionaryWithObject:@YES
                                                                      forKey:(__bridge NSString *)kAXTrustedCheckOptionPrompt];
    if (IsMacOS273OrLater(osVersion)) {
        NSString *targetKey = TargetBundleOptionKey();
        if (targetKey.length) options[targetKey] = TargetAllApplicationsValue();
    }
    (void)AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)options);
}

inline NSArray<NSString *> *CleanLanguageArray(id rawValue) {
    if (![rawValue isKindOfClass:NSArray.class]) return nil;
    NSMutableArray<NSString *> *cleaned = [NSMutableArray array];
    for (id item in (NSArray *)rawValue) {
        if (![item isKindOfClass:NSString.class]) continue;
        NSString *trimmed = [(NSString *)item stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
        if (trimmed.length) [cleaned addObject:trimmed];
    }
    return cleaned.count ? cleaned : nil;
}

inline NSArray<NSString *> *SystemSettingsPreferredLanguages(
    NSDictionary<NSString *, NSString *> *environment = NSProcessInfo.processInfo.environment) {
    NSString *overrideRaw = [environment[@"MACOS_PERM_LOCALE"]
        stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    if (overrideRaw.length) {
        NSArray<NSString *> *split = CleanLanguageArray([overrideRaw componentsSeparatedByString:@","]);
        if (split.count) return split;
    }
    id settingsPref = CFBridgingRelease(
        CFPreferencesCopyAppValue(CFSTR("AppleLanguages"), CFSTR("com.apple.systempreferences")));
    if (NSArray<NSString *> *langs = CleanLanguageArray(settingsPref)) return langs;
    id globalPref = CFBridgingRelease(
        CFPreferencesCopyAppValue(CFSTR("AppleLanguages"), kCFPreferencesAnyApplication));
    if (NSArray<NSString *> *langs = CleanLanguageArray(globalPref)) return langs;
    NSArray<NSString *> *preferred = NSLocale.preferredLanguages;
    return preferred.count ? preferred : @[@"en-US"];
}

inline NSString *MatchLoctableLocale(NSArray<NSString *> *preferredLanguages, NSArray<NSString *> *availableKeys) {
    NSMutableDictionary<NSString *, NSString *> *keyMap = [NSMutableDictionary dictionary];
    for (NSString *available in availableKeys) {
        keyMap[available.lowercaseString] = available;
    }
    for (NSString *raw in preferredLanguages) {
        NSString *norm = [[raw stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet]
            stringByReplacingOccurrencesOfString:@"-" withString:@"_"];
        if (!norm.length) continue;
        NSString *lower = norm.lowercaseString;
        if (NSString *exact = keyMap[lower]) return exact;
        if ([lower hasPrefix:@"zh_hans"] || [lower isEqual:@"zh"] || [lower isEqual:@"zh_cn"] || [lower isEqual:@"zh_sg"]) {
            if (NSString *hit = keyMap[@"zh_cn"]) return hit;
        }
        if ([lower hasPrefix:@"zh_hant_hk"] || [lower hasPrefix:@"zh_hant_mo"] || [lower isEqual:@"zh_hk"]) {
            if (NSString *hit = keyMap[@"zh_hk"] ?: keyMap[@"zh_tw"]) return hit;
        }
        if ([lower hasPrefix:@"zh_hant"] || [lower isEqual:@"zh_tw"]) {
            if (NSString *hit = keyMap[@"zh_tw"] ?: keyMap[@"zh_hk"]) return hit;
        }
        NSArray<NSString *> *parts = [lower componentsSeparatedByString:@"_"];
        if (parts.count >= 2) {
            NSString *pair = [NSString stringWithFormat:@"%@_%@", parts.firstObject, parts.lastObject];
            if (NSString *hit = keyMap[pair]) return hit;
        }
        if (parts.count >= 1) {
            if (NSString *hit = keyMap[parts.firstObject]) return hit;
        }
    }
    return keyMap[@"en"] ?: @"en";
}

// 读取系统设置扩展 SecurityPrivacyExtension.appex 的 .loctable，保证各系统语言下面板名称与真机一致。
inline NSString *ResolveAccessibilityPaneTitle(
    MacOSVersion osVersion = CurrentMacOSVersion(),
    NSArray<NSString *> *preferredLanguages = nil,
    NSString *appexPath = @"/System/Library/ExtensionKit/Extensions/SecurityPrivacyExtension.appex") {
    NSArray<NSString *> *langs = preferredLanguages.count ? preferredLanguages : SystemSettingsPreferredLanguages();
    NSString *loctablePath = [appexPath stringByAppendingPathComponent:@"Contents/Resources/Localizable.loctable"];
    NSDictionary *rawRoot = nil;
    NSData *data = [NSData dataWithContentsOfFile:loctablePath];
    if (data.length) {
        id plist = [NSPropertyListSerialization propertyListWithData:data options:NSPropertyListImmutable format:nullptr error:nullptr];
        if ([plist isKindOfClass:NSDictionary.class]) rawRoot = (NSDictionary *)plist;
    }
    NSMutableArray<NSString *> *available = [NSMutableArray array];
    for (id key in rawRoot) {
        if ([key isKindOfClass:NSString.class] && ![key isEqual:@"LocProvenance"] &&
            [rawRoot[key] isKindOfClass:NSDictionary.class]) {
            [available addObject:(NSString *)key];
        }
    }
    if (!available.count) [available addObjectsFromArray:@[@"en", @"zh_CN", @"zh_TW"]];
    NSString *localeKey = MatchLoctableLocale(langs, available);
    const bool isTrad = [localeKey isEqual:@"zh_TW"] || [localeKey isEqual:@"zh_HK"];
    const bool isSimp = [localeKey isEqual:@"zh_CN"];
    NSDictionary *table = [rawRoot[localeKey] isKindOfClass:NSDictionary.class] ? rawRoot[localeKey] : nil;

    if (IsMacOS273OrLater(osVersion)) {
        if ([table[@"ACCESSIBILITY_BYPASS_ALLOW"] isKindOfClass:NSString.class] &&
            [table[@"ACCESSIBILITY"] isKindOfClass:NSString.class]) {
            NSString *live = [(NSString *)table[@"ACCESSIBILITY"]
                stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
            if (live.length) return live;
        }
        return isTrad ? @"覆蓋系統與App防護" : (isSimp ? @"系统与App保护覆盖" : @"System & App Protection Override");
    }
    if (IsMacOS270OrLater(osVersion)) {
        return (isSimp || isTrad) ? @"设备控制与数据访问" : @"Device Control and Data Access";
    }
    if ([table[@"ACCESSIBILITY_APPS"] isKindOfClass:NSString.class]) {
        NSString *live = [(NSString *)table[@"ACCESSIBILITY_APPS"]
            stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
        if (live.length) return live;
    }
    return isTrad ? @"輔助使用" : (isSimp ? @"辅助功能" : @"Accessibility");
}

// 非激活早退权限探针：处理 `--macos-perm-probe <out.json> [--prompt]`，在退出守卫与 IMK 启动前写盘退出。
inline bool HandleMacOSPermProbeCLI(
    int argc,
    const char *argv[],
    int *outExitCode,
    NSDictionary<NSString *, NSString *> *environment = NSProcessInfo.processInfo.environment) {
    bool hasProbeFlag = false;
    for (int i = 1; i < argc; ++i) {
        if (argv[i] && std::strcmp(argv[i], "--macos-perm-probe") == 0) {
            hasProbeFlag = true;
            break;
        }
    }
    if (!hasProbeFlag) return false;

    NSString *outputPath = nil;
    bool shouldPrompt = false;
    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (!arg) continue;
        if (std::strncmp(arg, "-psn_", 5) == 0) continue;
        if (std::strcmp(arg, "--macos-perm-probe") == 0) {
            if (i + 1 >= argc || !argv[i + 1]) {
                std::fputs("MSIME: --macos-perm-probe requires an output path\n", stderr);
                if (outExitCode) *outExitCode = 2;
                return true;
            }
            NSString *candidate = [[NSString stringWithUTF8String:argv[i + 1]]
                stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
            if (!candidate.length || [candidate hasPrefix:@"-"]) {
                std::fputs("MSIME: invalid --macos-perm-probe output path\n", stderr);
                if (outExitCode) *outExitCode = 2;
                return true;
            }
            outputPath = candidate;
            ++i;
        } else if (std::strcmp(arg, "--prompt") == 0) {
            shouldPrompt = true;
        } else {
            std::fprintf(stderr, "MSIME: unsupported argument with --macos-perm-probe: %s\n", arg);
            if (outExitCode) *outExitCode = 2;
            return true;
        }
    }
    if (!outputPath.length) {
        std::fputs("MSIME: missing --macos-perm-probe output path\n", stderr);
        if (outExitCode) *outExitCode = 2;
        return true;
    }

    const MacOSVersion osVer = CurrentMacOSVersion(environment);
    if (shouldPrompt) {
        const AccessibilityTrustState initial = QueryAccessibilityTrustState(osVer);
        if (initial == AccessibilityTrustState::Denied || initial == AccessibilityTrustState::Limited) {
            RequestGlobalAccessibilityOverridePrompt(osVer);
        }
    }
    const AccessibilityTrustSnapshot snapshot = QueryAccessibilityTrustSnapshot(osVer);
    NSArray<NSString *> *langs = SystemSettingsPreferredLanguages(environment);
    id allAppsObj = snapshot.allAppsTrustedTriState < 0 ? (id)NSNull.null : @(snapshot.allAppsTrustedTriState > 0);
    NSDictionary *payload = @{
        @"schema": @"macos-perm-probe-v1",
        @"bundle_id": NSBundle.mainBundle.bundleIdentifier ?: MSIMEInputMethodBundleIdentifier(),
        @"pid": @(getpid()),
        @"os_version": FormatMacOSVersion(osVer),
        @"ax_state": [NSString stringWithUTF8String:AccessibilityTrustStateName(snapshot.state)],
        @"process_trusted": @(snapshot.processTrusted),
        @"all_apps_trusted": allAppsObj,
        @"post_event_access": @(snapshot.postEventTrusted),
        @"input_monitoring": @(CGPreflightListenEventAccess() != false),
        @"pane_title": ResolveAccessibilityPaneTitle(osVer, langs),
    };

    NSString *parentDir = [outputPath stringByDeletingLastPathComponent];
    NSError *error = nil;
    if (parentDir.length &&
        ![NSFileManager.defaultManager createDirectoryAtPath:parentDir
                                 withIntermediateDirectories:YES
                                                  attributes:nil
                                                       error:&error]) {
        std::fprintf(stderr, "MSIME: failed creating probe directory: %s\n",
                     error.localizedDescription.UTF8String ?: "unknown");
        if (outExitCode) *outExitCode = 1;
        return true;
    }
    NSData *json = [NSJSONSerialization dataWithJSONObject:payload options:NSJSONWritingSortedKeys error:&error];
    if (!json || ![json writeToFile:outputPath options:NSDataWritingAtomic error:&error]) {
        std::fprintf(stderr, "MSIME: failed writing probe JSON: %s\n",
                     error.localizedDescription.UTF8String ?: "unknown");
        if (outExitCode) *outExitCode = 1;
        return true;
    }
    if (outExitCode) *outExitCode = 0;
    return true;
}

}
