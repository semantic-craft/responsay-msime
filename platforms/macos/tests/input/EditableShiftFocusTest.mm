#include "../../src/core/EditableShiftFocus.h"
#include "../../src/core/ModifierTap.h"
#include <cassert>

@interface EditableShiftEvent : NSEvent
@property(nonatomic) NSEventType eventType;
@property(nonatomic) NSEventModifierFlags flags;
@property(nonatomic) unsigned short code;
@property(nonatomic) NSTimeInterval time;
@end
@implementation EditableShiftEvent
- (NSEventType)type { return self.eventType; }
- (NSEventModifierFlags)modifierFlags { return self.flags; }
- (unsigned short)keyCode { return self.code; }
- (NSTimeInterval)timestamp { return self.time; }
@end

static NSEvent *Event(NSEventType type, unsigned short code, NSEventModifierFlags flags, double time) {
    EditableShiftEvent *event = [EditableShiftEvent new];
    event.eventType = type; event.code = code; event.flags = flags; event.time = time;
    return event;
}

int main() {
    @autoreleasepool {
        using msime::mac::EditableShiftFocus;
        msime::mac::EditableShiftGate gate;
        MSIMEModifierTap tap;
        tap.setKeyHeldProbe([](unsigned short) { return false; });
        EditableShiftFocus focus{1, @"synthetic-field"};
        NSUInteger captures = 0;
        auto capture = [&] { ++captures; return focus; };
        auto down = Event(NSEventTypeFlagsChanged, 56, NSEventModifierFlagShift, 1.0);
        auto up = Event(NSEventTypeFlagsChanged, 56, 0, 1.1);
        auto observe = [&](NSEvent *event, bool restricted = true) {
            const bool allowed = gate.observe(event, restricted, capture);
            const bool toggled = tap.observe(event, true, true);
            const bool shift = event.keyCode == 56 || event.keyCode == 60;
            return toggled && (!shift || allowed);
        };
        auto reset = [&] { gate.reset(); tap.reset(); captures = 0; focus = {1, @"synthetic-field"}; };
        assert(!observe(up) && captures == 0);
        assert(!observe(down) && gate.armed() && captures == 1);
        assert(observe(up) && !gate.armed() && captures == 2);
        // 权限不足、未知或只读焦点都由捕获失败表达；按下或松开时失败均不得切换。
        for (bool failOnPress : {false, true}) {
            reset();
            if (failOnPress) focus = {};
            assert(!observe(down));
            focus = failOnPress ? EditableShiftFocus{1, @"synthetic-field"} : EditableShiftFocus{};
            assert(!observe(up));
        }
        for (EditableShiftFocus changed : {EditableShiftFocus{1, @"other-field"}, EditableShiftFocus{2, @"synthetic-field"}, EditableShiftFocus{1, @"synthetic-field", 1}}) {
            reset(); assert(!observe(down)); focus = changed; assert(!observe(up));
        }
        reset(); assert(!observe(down));
        gate.cancel(); // 鼠标监视器取消，随后按另一侧 Shift 也不能重新布防。
        assert(!observe(Event(NSEventTypeFlagsChanged, 60, NSEventModifierFlagShift, 1.02)));
        assert(!observe(Event(NSEventTypeFlagsChanged, 56, NSEventModifierFlagShift, 1.04)));
        assert(!observe(Event(NSEventTypeFlagsChanged, 60, 0, 1.1)));
        assert(captures == 1);
        reset(); assert(!observe(down));
        assert(!observe(Event(NSEventTypeFlagsChanged, 60, NSEventModifierFlagShift, 1.02)));
        assert(!observe(Event(NSEventTypeFlagsChanged, 56, NSEventModifierFlagShift, 1.04)));
        assert(observe(Event(NSEventTypeFlagsChanged, 60, 0, 1.1)));
        assert(captures == 2);
        for (NSEvent *interruption : @[
            Event(NSEventTypeKeyDown, 0, NSEventModifierFlagShift, 1.02),
            Event(NSEventTypeKeyUp, 0, NSEventModifierFlagShift, 1.02),
            Event(NSEventTypeFlagsChanged, 55, NSEventModifierFlagShift | NSEventModifierFlagCommand, 1.02)]) {
            reset(); assert(!observe(down)); assert(!observe(interruption));
            assert(!observe(up) && captures == 1);
        }
        reset(); assert(!observe(down));
        gate.reset(); tap.reset(); assert(!observe(up));
        reset(); assert(!observe(down));
        assert(!observe(Event(NSEventTypeFlagsChanged, 56, 0, 1.8)));
        reset(); focus = {};
        assert(!observe(down, false)); assert(observe(up, false)); assert(captures == 0);
        reset(); focus = {};
        assert(!observe(Event(NSEventTypeFlagsChanged, 59, NSEventModifierFlagControl, 1.0)));
        assert(observe(Event(NSEventTypeFlagsChanged, 59, 0, 1.1)) && captures == 0);
        // 不依赖系统授权也能验证空客户端必定拒绝，且不弹授权框。
        assert(!msime::mac::CaptureEditableShiftFocus(nil));

        // 校验 macOS 27.3+ 四态权限模型、宿主目标应用范围判定与非激活早退权限探针。
        using msime::mac::AccessibilityTrustState;
        using msime::mac::EvaluateAccessibilityTrustState;
        using msime::mac::EvaluateTargetBundleAccessibilityTrust;
        using msime::mac::HandleMacOSPermProbeCLI;
        using msime::mac::MacOSVersion;
        using msime::mac::ResolveAccessibilityPaneTitle;

        const MacOSVersion v264{26, 4, 0};
        const MacOSVersion v271{27, 1, 0};
        const MacOSVersion v273{27, 3, 1};

        // 27.0 之前维持二态判定。
        assert(EvaluateAccessibilityTrustState(v264, true, -1, false) == AccessibilityTrustState::Granted);
        assert(EvaluateAccessibilityTrustState(v264, false, -1, false) == AccessibilityTrustState::Denied);

        // 27.0 至 27.2 区分旧进程 CGEvent 通道缓存未刷新（needs_restart）。
        assert(EvaluateAccessibilityTrustState(v271, true, -1, true) == AccessibilityTrustState::Granted);
        assert(EvaluateAccessibilityTrustState(v271, true, -1, false) == AccessibilityTrustState::NeedsRestart);
        assert(EvaluateAccessibilityTrustState(v271, false, -1, true) == AccessibilityTrustState::Denied);

        // 27.3+ 完整区分 granted / needs_restart / limited / denied 四态。
        assert(EvaluateAccessibilityTrustState(v273, true, 1, true) == AccessibilityTrustState::Granted);
        assert(EvaluateAccessibilityTrustState(v273, true, 1, false) == AccessibilityTrustState::NeedsRestart);
        assert(EvaluateAccessibilityTrustState(v273, true, 0, false) == AccessibilityTrustState::Limited);
        assert(EvaluateAccessibilityTrustState(v273, true, 0, true) == AccessibilityTrustState::Limited);
        assert(EvaluateAccessibilityTrustState(v273, false, 0, false) == AccessibilityTrustState::Denied);

        // 27.3+ 下仅授权了无关应用时，EditableShiftFocus 目标应用校验必须拒绝误放行。
        NSMutableArray<NSString *> *queriedTargets = [NSMutableArray array];
        auto onlyTextEdit = [&](NSString *target) -> bool {
            [queriedTargets addObject:target];
            return [target isEqual:@"com.apple.TextEdit"];
        };
        assert(EvaluateTargetBundleAccessibilityTrust(@"com.apple.TextEdit", v273, true, onlyTextEdit));
        assert(!EvaluateTargetBundleAccessibilityTrust(@"com.apple.Notes", v273, true, onlyTextEdit));
        assert(!EvaluateTargetBundleAccessibilityTrust(nil, v273, true, onlyTextEdit));
        assert(queriedTargets.count == 3);

        // 动态面板名回退覆盖中英文系统设置。
        assert([ResolveAccessibilityPaneTitle(v273, @[@"en-US"], @"/nonexistent")
            isEqual:@"System & App Protection Override"]);
        assert([ResolveAccessibilityPaneTitle(v273, @[@"zh-Hans-CN"], @"/nonexistent")
            isEqual:@"系统与App保护覆盖"]);

        // 早退探针忽略普通参数，处理 -psn_* 并原子输出 macos-perm-probe-v1 JSON。
        int exitCode = 99;
        const char *normalArgv[] = {"MSIME", "--preferences"};
        assert(!HandleMacOSPermProbeCLI(2, normalArgv, &exitCode) && exitCode == 99);

        NSString *probeDir = [NSTemporaryDirectory()
            stringByAppendingPathComponent:[@"msime-perm-probe-" stringByAppendingString:NSUUID.UUID.UUIDString]];
        NSString *probeFile = [probeDir stringByAppendingPathComponent:@"probe.json"];
        const char *probeArgv[] = {"MSIME", "-psn_0_1234", "--macos-perm-probe", probeFile.UTF8String};
        NSDictionary<NSString *, NSString *> *probeEnv = @{
            @"MACOS_PERM_OS_VERSION": @"27.3.1",
            @"MACOS_PERM_LOCALE": @"en-US",
        };
        assert(HandleMacOSPermProbeCLI(4, probeArgv, &exitCode, probeEnv) && exitCode == 0);
        NSData *probeData = [NSData dataWithContentsOfFile:probeFile];
        assert(probeData.length > 0);
        NSDictionary *payload = [NSJSONSerialization JSONObjectWithData:probeData options:0 error:nil];
        assert([payload[@"schema"] isEqual:@"macos-perm-probe-v1"]);
        assert([payload[@"os_version"] isEqual:@"27.3.1"]);
        assert([payload[@"pane_title"] isEqual:@"System & App Protection Override"]);
        NSArray<NSString *> *validStates = @[@"granted", @"needs_restart", @"limited", @"denied"];
        assert([validStates containsObject:payload[@"ax_state"]]);

        const char *missingPathArgv[] = {"MSIME", "--macos-perm-probe"};
        assert(HandleMacOSPermProbeCLI(2, missingPathArgv, &exitCode, probeEnv) && exitCode == 2);
        const char *badFlagArgv[] = {"MSIME", "--macos-perm-probe", probeFile.UTF8String, "--unknown"};
        assert(HandleMacOSPermProbeCLI(4, badFlagArgv, &exitCode, probeEnv) && exitCode == 2);
        [NSFileManager.defaultManager removeItemAtPath:probeDir error:nil];
    }
}
