// Window for `bob-metal view`: shows the path tracer's latest image and passes raw input events to
// view.rs (button, modifier keys, motion and cursor position). What each gesture does is set in
// ~/.config/bob/view.conf. q and cmd-w always close the window.
#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>

void view_press(double cx, double cy);
void view_drag(int button, unsigned int mods, double dx, double dy);
void view_scroll(unsigned int mods, double dx, double dy, int precise, double cx, double cy);
void view_pinch(unsigned int mods, double magnification, double cx, double cy);
void view_rotate(unsigned int mods, double degrees);
void view_resize(double width, double height, double scale);
void view_key(unsigned int c);

static NSView *gView;
static NSTextField *gStatus;

@interface BobView : NSView
@end

@implementation BobView
- (BOOL)acceptsFirstResponder { return YES; }
- (BOOL)wantsUpdateLayer { return YES; }
- (BOOL)isFlipped { return YES; }

- (void)reportSize {
    NSRect r = self.bounds;
    view_resize(r.size.width, r.size.height, self.window ? self.window.backingScaleFactor : 2.0);
}
- (void)setFrameSize:(NSSize)size { [super setFrameSize:size]; [self reportSize]; }
- (void)viewDidChangeBackingProperties { [super viewDidChangeBackingProperties]; [self reportSize]; }

// Bits: 1 shift, 2 ctrl, 4 alt, 8 cmd.
static unsigned int mods(NSEvent *e) {
    NSEventModifierFlags f = e.modifierFlags;
    return ((f & NSEventModifierFlagShift) ? 1 : 0) | ((f & NSEventModifierFlagControl) ? 2 : 0) |
           ((f & NSEventModifierFlagOption) ? 4 : 0) | ((f & NSEventModifierFlagCommand) ? 8 : 0);
}
- (NSPoint)cursor:(NSEvent *)e { return [self convertPoint:e.locationInWindow fromView:nil]; }

- (void)press:(NSEvent *)e { NSPoint c = [self cursor:e]; view_press(c.x, c.y); }
- (void)mouseDown:(NSEvent *)e { [self press:e]; }
- (void)rightMouseDown:(NSEvent *)e { [self press:e]; }
- (void)otherMouseDown:(NSEvent *)e { [self press:e]; }
- (void)mouseDragged:(NSEvent *)e { view_drag(0, mods(e), e.deltaX, e.deltaY); }
- (void)rightMouseDragged:(NSEvent *)e { view_drag(1, mods(e), e.deltaX, e.deltaY); }
- (void)otherMouseDragged:(NSEvent *)e { view_drag(2, mods(e), e.deltaX, e.deltaY); }
- (void)scrollWheel:(NSEvent *)e {
    NSPoint c = [self cursor:e];
    view_scroll(mods(e), e.scrollingDeltaX, e.scrollingDeltaY, e.hasPreciseScrollingDeltas, c.x, c.y);
}
- (void)magnifyWithEvent:(NSEvent *)e {
    NSPoint c = [self cursor:e];
    view_pinch(mods(e), e.magnification, c.x, c.y);
}
- (void)rotateWithEvent:(NSEvent *)e { view_rotate(mods(e), e.rotation); }
- (void)keyDown:(NSEvent *)e {
    NSString *s = e.charactersIgnoringModifiers.lowercaseString;
    if (s.length == 0) return;
    unichar c = [s characterAtIndex:0];
    if (c == 'q') { [NSApp terminate:nil]; return; }
    view_key(c);
}
@end

@interface BobApp : NSObject <NSApplicationDelegate, NSWindowDelegate>
@end
@implementation BobApp
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)app { return YES; }
@end

void view_present(const unsigned char *rgb, size_t w, size_t h) {
    CFDataRef data = CFDataCreate(NULL, rgb, (CFIndex)(w * h * 3));
    dispatch_async(dispatch_get_main_queue(), ^{
        CGDataProviderRef prov = CGDataProviderCreateWithCFData(data);
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGImageRef img = CGImageCreate(w, h, 8, 24, w * 3, cs, (CGBitmapInfo)kCGImageAlphaNone,
                                       prov, NULL, false, kCGRenderingIntentDefault);
        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        gView.layer.contents = (__bridge id)img;
        [CATransaction commit];
        CGImageRelease(img);
        CGColorSpaceRelease(cs);
        CGDataProviderRelease(prov);
        CFRelease(data);
    });
}

void view_status(const char *text, int error) {
    NSString *s = [NSString stringWithUTF8String:text] ?: @"";
    dispatch_async(dispatch_get_main_queue(), ^{
        gStatus.stringValue = s;
        gStatus.textColor = error ? NSColor.whiteColor : NSColor.labelColor;
        gStatus.backgroundColor = error ? [NSColor colorWithRed:0.78 green:0.16 blue:0.16 alpha:0.92]
                                        : [NSColor colorWithWhite:1.0 alpha:0.75];
        NSSize t = [gStatus sizeThatFits:NSMakeSize(gView.bounds.size.width - 24, CGFLOAT_MAX)];
        gStatus.frame = NSMakeRect(12, 12, MIN(t.width + 8, gView.bounds.size.width - 24), t.height + 4);
    });
}

void view_main(const char *title) {
    @autoreleasepool {
        NSApplication *app = NSApplication.sharedApplication;
        app.activationPolicy = NSApplicationActivationPolicyRegular;
        BobApp *delegate = [BobApp new];
        app.delegate = delegate;

        NSMenu *bar = [NSMenu new], *menu = [NSMenu new];
        NSMenuItem *item = [NSMenuItem new];
        [menu addItemWithTitle:@"Close" action:@selector(performClose:) keyEquivalent:@"w"];
        [menu addItemWithTitle:@"Quit" action:@selector(terminate:) keyEquivalent:@"q"];
        item.submenu = menu;
        [bar addItem:item];
        app.mainMenu = bar;

        NSWindow *w = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 1100, 800)
                                                  styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                                            NSWindowStyleMaskResizable | NSWindowStyleMaskMiniaturizable
                                                    backing:NSBackingStoreBuffered defer:NO];
        w.title = [NSString stringWithUTF8String:title];
        w.delegate = delegate;
        BobView *v = [[BobView alloc] initWithFrame:w.contentView.bounds];
        v.wantsLayer = YES;
        v.layer.backgroundColor = NSColor.blackColor.CGColor;
        v.layer.contentsGravity = kCAGravityResize;
        v.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
        w.contentView = v;
        gView = v;

        NSTextField *t = [NSTextField wrappingLabelWithString:@"loading…"];
        t.font = [NSFont monospacedSystemFontOfSize:12 weight:NSFontWeightRegular];
        t.drawsBackground = YES;
        t.backgroundColor = [NSColor colorWithWhite:1.0 alpha:0.75];
        t.selectable = YES;
        t.frame = NSMakeRect(12, 12, 300, 20);
        [v addSubview:t];
        gStatus = t;

        [w center];
        [w makeKeyAndOrderFront:nil];
        [w makeFirstResponder:v];
        [v reportSize];
        [app activateIgnoringOtherApps:YES];
        [app run];
    }
}
