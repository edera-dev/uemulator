use super::*;
use std::sync::atomic::AtomicU64;
use std::time::Instant;

const WIDTH: u32 = 8;
const HEIGHT: u32 = 4;
const SHORT_TIMEOUT: Duration = Duration::from_millis(5);
const NEVER_EXPIRES: Duration = Duration::from_secs(30);

fn rect(x: u32, y: u32, width: u32, height: u32) -> Rect {
    Rect {
        x,
        y,
        width,
        height,
    }
}

/// Paints `rect` with `value` and reports it as the change.
fn paint(display: &DisplayHandle, area: Rect, value: u8) {
    let (width, height) = display.size();
    display.publish(width, height, |pixels, stride| {
        for row in area.y..area.y + area.height {
            let start = row as usize * stride + area.x as usize * BYTES_PER_PIXEL;
            pixels[start..start + area.width as usize * BYTES_PER_PIXEL].fill(value);
        }
        Some(area)
    });
}

#[test]
fn a_new_display_is_black_at_its_size_with_generation_zero() {
    let display = DisplayHandle::with_size(WIDTH, HEIGHT);
    assert_eq!(display.size(), (WIDTH, HEIGHT));
    assert_eq!(display.generation(), 0);
    let frame = display.frame();
    assert_eq!(
        frame.pixels,
        vec![0; (WIDTH * HEIGHT) as usize * BYTES_PER_PIXEL]
    );
    assert_eq!(display.update_since(0, &mut Vec::new()), None);
}

#[test]
fn an_update_carries_the_changed_rectangle_and_its_pixels() {
    let display = DisplayHandle::with_size(WIDTH, HEIGHT);
    paint(&display, rect(2, 1, 3, 2), 7);
    let mut pixels = vec![1, 2, 3];
    let update = display.update_since(0, &mut pixels).unwrap();
    assert_eq!(update.generation, 1);
    assert_eq!((update.width, update.height), (WIDTH, HEIGHT));
    assert_eq!(update.rect, rect(2, 1, 3, 2));
    assert_eq!(pixels, vec![7; 3 * 2 * BYTES_PER_PIXEL]);
    assert_eq!(display.update_since(1, &mut pixels), None, "seen already");
}

#[test]
fn several_changes_add_up_to_the_rectangle_holding_them() {
    let display = DisplayHandle::with_size(WIDTH, HEIGHT);
    paint(&display, rect(0, 0, 1, 1), 1);
    paint(&display, rect(6, 3, 2, 1), 2);
    paint(&display, rect(3, 2, 1, 1), 3);
    let update = display.update_since(1, &mut Vec::new()).unwrap();
    assert_eq!(
        update.rect,
        rect(3, 2, 5, 2),
        "everything after generation 1"
    );
    assert_eq!(
        display.update_since(0, &mut Vec::new()).unwrap().rect,
        rect(0, 0, 8, 4)
    );
}

#[test]
fn a_frontend_further_behind_than_the_history_gets_the_whole_screen() {
    let display = DisplayHandle::with_size(WIDTH, HEIGHT);
    for _ in 0..DAMAGE_HISTORY + 5 {
        paint(&display, rect(0, 0, 1, 1), 1);
    }
    let behind = display.update_since(2, &mut Vec::new()).unwrap();
    assert_eq!(behind.rect, rect(0, 0, WIDTH, HEIGHT));
    let recent = display.generation() - 1;
    assert_eq!(
        display.update_since(recent, &mut Vec::new()).unwrap().rect,
        rect(0, 0, 1, 1)
    );
}

#[test]
fn a_size_change_clears_the_screen_and_reports_all_of_it() {
    let display = DisplayHandle::with_size(WIDTH, HEIGHT);
    paint(&display, rect(0, 0, WIDTH, HEIGHT), 9);
    let before = display.generation();
    display.publish(4, 2, |_, _| None);
    assert_eq!(display.size(), (4, 2));
    assert_eq!(display.generation(), before + 1);
    let mut pixels = Vec::new();
    let update = display.update_since(before, &mut pixels).unwrap();
    assert_eq!(update.rect, rect(0, 0, 4, 2));
    assert_eq!(pixels, vec![0; 4 * 2 * BYTES_PER_PIXEL]);
}

#[test]
fn painting_nothing_is_no_change() {
    let display = DisplayHandle::with_size(WIDTH, HEIGHT);
    display.publish(WIDTH, HEIGHT, |_, _| None);
    display.publish(WIDTH, HEIGHT, |_, _| Some(Rect::default()));
    assert_eq!(display.generation(), 0);
}

#[test]
fn damage_is_clipped_to_the_screen() {
    let display = DisplayHandle::with_size(WIDTH, HEIGHT);
    display.publish(WIDTH, HEIGHT, |_, _| Some(rect(6, 2, 100, 100)));
    let update = display.update_since(0, &mut Vec::new()).unwrap();
    assert_eq!(update.rect, rect(6, 2, 2, 2));
}

/// A screen big enough for several tiles each way, with a ragged right and bottom edge.
const MIRROR_WIDTH: u32 = 3 * MIRROR_TILE + 10;
const MIRROR_HEIGHT: u32 = 2 * MIRROR_TILE + 5;

fn tile(column: u32, row: u32) -> Rect {
    rect(
        column * MIRROR_TILE,
        row * MIRROR_TILE,
        MIRROR_TILE,
        MIRROR_TILE,
    )
}

#[test]
fn a_new_mirror_gets_the_whole_screen_and_then_nothing_until_a_change() {
    let display = DisplayHandle::with_size(MIRROR_WIDTH, MIRROR_HEIGHT);
    paint(&display, rect(5, 5, 3, 3), 4);
    let mut mirror = ScreenMirror::new();
    assert_eq!(mirror.size(), (0, 0));
    assert_eq!(
        display.sync_mirror(&mut mirror),
        Some(vec![rect(0, 0, MIRROR_WIDTH, MIRROR_HEIGHT)])
    );
    assert_eq!(mirror.size(), (MIRROR_WIDTH, MIRROR_HEIGHT));
    assert_eq!(mirror.generation(), Some(display.generation()));
    assert_eq!(mirror.pixels(), display.frame().pixels);
    assert_eq!(display.sync_mirror(&mut mirror), None);
}

#[test]
fn distant_changes_come_back_as_their_own_tiles_not_their_union() {
    let display = DisplayHandle::with_size(MIRROR_WIDTH, MIRROR_HEIGHT);
    let mut mirror = ScreenMirror::new();
    display.sync_mirror(&mut mirror);
    paint(&display, rect(1, 1, 2, 2), 1);
    paint(
        &display,
        rect(2 * MIRROR_TILE + 3, MIRROR_TILE + 3, 2, 2),
        2,
    );
    let mut rects = display.sync_mirror(&mut mirror).unwrap();
    rects.sort_by_key(|rect| (rect.y, rect.x));
    assert_eq!(rects, vec![tile(0, 0), tile(2, 1)]);
    assert_eq!(mirror.pixels(), display.frame().pixels);
    let mut pixels = Vec::new();
    mirror.copy_rect(tile(2, 1), &mut pixels);
    assert_eq!(
        pixels.len(),
        (MIRROR_TILE * MIRROR_TILE) as usize * BYTES_PER_PIXEL
    );
    let corner = ((3 * MIRROR_TILE + 3) as usize) * BYTES_PER_PIXEL;
    assert_eq!(pixels[corner], 2);
}

#[test]
fn a_change_that_puts_back_the_same_pixels_is_no_rectangle() {
    let display = DisplayHandle::with_size(MIRROR_WIDTH, MIRROR_HEIGHT);
    let mut mirror = ScreenMirror::new();
    display.sync_mirror(&mut mirror);
    // A flush of the whole screen that changed nothing, as compositors send.
    paint(&display, rect(0, 0, MIRROR_WIDTH, MIRROR_HEIGHT), 0);
    assert_eq!(display.sync_mirror(&mut mirror), Some(Vec::new()));
}

#[test]
fn runs_of_tiles_grow_down_into_the_rows_below_and_are_clipped_to_the_screen() {
    let display = DisplayHandle::with_size(MIRROR_WIDTH, MIRROR_HEIGHT);
    let mut mirror = ScreenMirror::new();
    display.sync_mirror(&mut mirror);
    // Columns 1 to the ragged edge in every tile row, ragged bottom included: one rectangle.
    paint(
        &display,
        rect(MIRROR_TILE + 1, 0, 2 * MIRROR_TILE + 9, MIRROR_HEIGHT),
        5,
    );
    assert_eq!(
        display.sync_mirror(&mut mirror),
        Some(vec![rect(
            MIRROR_TILE,
            0,
            2 * MIRROR_TILE + 10,
            MIRROR_HEIGHT
        )])
    );
    // A run whose columns differ from the one above stays apart.
    paint(&display, rect(0, 0, 1, 1), 6);
    paint(&display, rect(0, MIRROR_TILE, MIRROR_TILE + 1, 1), 6);
    let mut rects = display.sync_mirror(&mut mirror).unwrap();
    rects.sort_by_key(|rect| (rect.y, rect.x));
    assert_eq!(
        rects,
        vec![
            tile(0, 0),
            rect(0, MIRROR_TILE, 2 * MIRROR_TILE, MIRROR_TILE)
        ]
    );
    assert_eq!(mirror.pixels(), display.frame().pixels);
}

#[test]
fn a_size_change_or_a_mirror_far_behind_is_synced_in_full() {
    let display = DisplayHandle::with_size(MIRROR_WIDTH, MIRROR_HEIGHT);
    let mut mirror = ScreenMirror::new();
    display.sync_mirror(&mut mirror);
    // Further behind than the damage history: compared everywhere, sent where it differs.
    for _ in 0..DAMAGE_HISTORY + 5 {
        paint(&display, rect(MIRROR_TILE, 0, 1, 1), 3);
    }
    assert_eq!(display.sync_mirror(&mut mirror), Some(vec![tile(1, 0)]));
    display.publish(MIRROR_WIDTH / 2, MIRROR_HEIGHT / 2, |_, _| None);
    assert_eq!(
        display.sync_mirror(&mut mirror),
        Some(vec![rect(0, 0, MIRROR_WIDTH / 2, MIRROR_HEIGHT / 2)])
    );
    assert_eq!(mirror.size(), (MIRROR_WIDTH / 2, MIRROR_HEIGHT / 2));
    assert_eq!(mirror.pixels(), display.frame().pixels);
}

#[test]
fn rect_union_ignores_empty_rectangles() {
    let a = rect(1, 1, 2, 2);
    assert_eq!(a.union(&Rect::default()), a);
    assert_eq!(Rect::default().union(&a), a);
    assert_eq!(a.union(&rect(5, 0, 1, 1)), rect(1, 0, 5, 3));
}

#[test]
fn update_callbacks_get_each_new_generation() {
    let display = DisplayHandle::with_size(WIDTH, HEIGHT);
    let seen = Arc::new(AtomicU64::new(0));
    let record = seen.clone();
    display.on_update(move |generation| record.store(generation, Ordering::SeqCst));
    paint(&display, rect(0, 0, 1, 1), 1);
    paint(&display, rect(0, 0, 1, 1), 2);
    assert_eq!(seen.load(Ordering::SeqCst), 2);
}

#[test]
fn waiting_returns_at_once_when_there_is_news_and_after_the_timeout_otherwise() {
    let display = DisplayHandle::with_size(WIDTH, HEIGHT);
    paint(&display, rect(0, 0, 1, 1), 1);
    assert_eq!(display.wait_for_update(0, NEVER_EXPIRES), 1);
    let started = Instant::now();
    assert_eq!(display.wait_for_update(1, SHORT_TIMEOUT), 1);
    assert!(started.elapsed() >= SHORT_TIMEOUT);
}

#[test]
fn a_waiting_frontend_wakes_when_the_screen_changes() {
    let display = DisplayHandle::with_size(WIDTH, HEIGHT);
    let painter = display.clone();
    let thread = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        paint(&painter, rect(0, 0, 1, 1), 1);
    });
    let started = Instant::now();
    let mut generation = 0;
    while generation == 0 && started.elapsed() < NEVER_EXPIRES {
        generation = display.wait_for_update(0, NEVER_EXPIRES);
    }
    assert_eq!(generation, 1);
    assert!(started.elapsed() < NEVER_EXPIRES);
    thread.join().unwrap();
}

#[test]
fn a_requested_size_is_clamped_and_taken_once() {
    let display = DisplayHandle::with_size(WIDTH, HEIGHT);
    display.request_size(10_000, 1);
    assert_eq!(display.take_requested_size(), Some((MAX_WIDTH, MIN_HEIGHT)));
    assert_eq!(display.take_requested_size(), None);
}

#[test]
fn usb_usages_map_to_the_linux_keys_of_a_usb_keyboard() {
    let cases = [
        (0x04, 30),  // a
        (0x14, 16),  // q
        (0x1d, 44),  // z
        (0x1e, 2),   // 1
        (0x27, 11),  // 0
        (0x28, 28),  // enter
        (0x29, 1),   // escape
        (0x2c, 57),  // space
        (0x35, 41),  // grave
        (0x39, 58),  // caps lock
        (0x3a, 59),  // F1
        (0x45, 88),  // F12
        (0x4c, 111), // delete
        (0x4f, 106), // right
        (0x52, 103), // up
        (0x58, 96),  // keypad enter
        (0x62, 82),  // keypad 0
        (0x63, 83),  // keypad .
        (0x64, 86),  // 102nd
        (0x68, 183), // F13
        (0x73, 194), // F24
        (0xe0, 29),  // left ctrl
        (0xe1, 42),  // left shift
        (0xe7, 126), // right meta
        (0x80, 115), // volume up
    ];
    for (usage, code) in cases {
        assert_eq!(
            linux_key_for_usb_usage(usage),
            Some(code),
            "usage {usage:#x}"
        );
    }
    for usage in [0x00, 0x01, 0x03, 0xa5, 0xe8, 0xffff] {
        assert_eq!(linux_key_for_usb_usage(usage), None, "usage {usage:#x}");
    }
}

#[test]
fn every_mapped_usage_lands_on_a_key_the_keyboard_advertises() {
    for usage in 0..=0xffu16 {
        if let Some(code) = linux_key_for_usb_usage(usage) {
            assert!(
                (1..=KEY_CODE_MAX).contains(&code),
                "usage {usage:#x} -> {code}"
            );
        }
    }
}

#[test]
fn an_input_handle_without_a_display_scales_against_its_pointer_area() {
    let input = InputHandle::without_display(640, 480);
    assert_eq!(input.pointer_area(), (640, 480));
    assert!(input.pointer_move(639, 240));
    let batch = input.peek(InputDevice::Tablet).unwrap();
    assert_eq!(batch[0].value, POINTER_AXIS_MAX);
    assert_eq!(batch[1].value, 240 * POINTER_AXIS_MAX / 479);
}

#[test]
fn an_input_handle_with_a_display_follows_the_screen_size() {
    let display = DisplayHandle::with_size(800, 600);
    let input = InputHandle::for_display(display.clone());
    assert_eq!(input.pointer_area(), (800, 600));
    display.publish(1024, 768, |_, _| None);
    assert_eq!(input.pointer_area(), (1024, 768));
}

#[test]
fn a_cursor_change_bumps_its_own_counter_wakes_waiters_and_calls_back() {
    let display = DisplayHandle::with_size(64, 64);
    let calls = Arc::new(Mutex::new(Vec::new()));
    let seen = calls.clone();
    display.on_update(move |generation| seen.lock().unwrap().push(generation));
    assert_eq!(display.cursor(), (0, Cursor::Host));
    display.set_cursor(Cursor::Hidden);
    assert_eq!(display.cursor(), (1, Cursor::Hidden));
    assert_eq!(display.generation(), 0, "the screen did not change");
    display.set_cursor(Cursor::Hidden);
    assert_eq!(display.cursor().0, 1, "the same cursor is no change");
    assert_eq!(*calls.lock().unwrap(), vec![0]);
}

fn gpu_scanout(display: &DisplayHandle) -> GpuScanout {
    match display.scanout_source() {
        ScanoutSource::Gpu(scanout) => scanout,
        ScanoutSource::Pixels => panic!("the scanout is not a GPU resource"),
    }
}

#[test]
fn a_gpu_scanout_blanks_the_pixels_at_its_size_and_says_so() {
    let display = DisplayHandle::with_size(WIDTH, HEIGHT);
    paint(&display, rect(0, 0, WIDTH, HEIGHT), 9);
    assert_eq!(display.scanout_source(), ScanoutSource::Pixels);
    let calls = Arc::new(AtomicU64::new(0));
    let counter = calls.clone();
    display.on_update(move |_| {
        counter.fetch_add(1, Ordering::Relaxed);
    });
    let shown = rect(2, 1, WIDTH * 2, HEIGHT);
    display.set_gpu_scanout(3, shown);
    let scanout = gpu_scanout(&display);
    assert_eq!((scanout.resource, scanout.rect), (3, shown));
    assert_eq!(
        scanout.damage,
        rect(0, 0, WIDTH * 2, HEIGHT),
        "nothing published yet"
    );
    // The old picture is not left on the screen as if it were current.
    let frame = display.frame();
    assert_eq!((frame.width, frame.height), (WIDTH * 2, HEIGHT));
    assert!(frame.pixels.iter().all(|byte| *byte == 0));
    assert!(calls.load(Ordering::Relaxed) >= 1);
    display.set_pixel_source();
    assert_eq!(display.scanout_source(), ScanoutSource::Pixels);
}

#[test]
fn flushes_bump_the_gpu_generation_and_add_up_their_damage_on_the_screen() {
    let display = DisplayHandle::with_size(WIDTH, HEIGHT);
    // The scanout shows the resource from (4, 2) on.
    display.set_gpu_scanout(3, rect(4, 2, WIDTH, HEIGHT));
    let first = gpu_scanout(&display);
    assert!(display.publish_scanout(&first, rect(0, 0, WIDTH, HEIGHT), &[0; 128]));
    assert_eq!(gpu_scanout(&display).damage, Rect::default());
    let screen_generation = display.generation();
    let calls = Arc::new(AtomicU64::new(0));
    let counter = calls.clone();
    display.on_update(move |_| {
        counter.fetch_add(1, Ordering::Relaxed);
    });
    display.gpu_flush(3, rect(5, 3, 1, 1));
    display.gpu_flush(3, rect(0, 0, 6, 3));
    // Another resource's flush and one outside the part shown change nothing.
    display.gpu_flush(4, rect(4, 2, 1, 1));
    display.gpu_flush(3, rect(0, 0, 4, 2));
    let scanout = gpu_scanout(&display);
    assert!(scanout.generation > first.generation);
    assert_eq!(scanout.damage, rect(0, 0, 2, 2));
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    assert_eq!(
        display.generation(),
        screen_generation,
        "the pixels did not change"
    );
}

#[test]
fn published_scanout_pixels_land_on_the_screen_and_settle_the_damage_they_cover() {
    let display = DisplayHandle::with_size(WIDTH, HEIGHT);
    display.set_gpu_scanout(3, rect(0, 0, WIDTH, HEIGHT));
    let before = gpu_scanout(&display);
    display.gpu_flush(3, rect(1, 1, 2, 1));
    let read = gpu_scanout(&display);
    // Pixels read back before the latest flush are shown but leave its damage standing.
    assert!(display.publish_scanout(&before, rect(1, 1, 2, 1), &[5; 8]));
    assert_eq!(screen_pixel(&display, 2, 1), [5; 4]);
    assert_eq!(gpu_scanout(&display).damage, rect(0, 0, WIDTH, HEIGHT));
    let generation = display.generation();
    assert!(display.publish_scanout(&read, rect(1, 1, 2, 1), &[6; 8]));
    assert_eq!(gpu_scanout(&display).damage, Rect::default());
    assert_eq!(
        display
            .update_since(generation, &mut Vec::new())
            .unwrap()
            .rect,
        rect(1, 1, 2, 1)
    );
    // Too few bytes, another resource, or a scanout that moved on: refused, nothing changes.
    display.gpu_flush(3, rect(0, 0, 1, 1));
    let flushed = gpu_scanout(&display);
    assert_ne!(flushed.damage, Rect::default());
    assert!(!display.publish_scanout(&flushed, rect(0, 0, 2, 2), &[7; 15]));
    assert_eq!(gpu_scanout(&display).damage, flushed.damage);
    assert!(!display.publish_scanout(&read, rect(0, 0, 2, 2), &[7; 15]));
    let other = GpuScanout {
        resource: 4,
        ..read
    };
    assert!(!display.publish_scanout(&other, rect(0, 0, 1, 1), &[7; 4]));
    display.set_pixel_source();
    assert!(!display.publish_scanout(&read, rect(0, 0, 1, 1), &[7; 4]));
    assert_eq!(screen_pixel(&display, 0, 0), [0; 4]);
}

#[test]
fn switching_between_gpu_resources_of_the_same_size_keeps_the_last_picture() {
    let display = DisplayHandle::with_size(WIDTH, HEIGHT);
    display.set_gpu_scanout(3, rect(0, 0, WIDTH, HEIGHT));
    let first = gpu_scanout(&display);
    assert!(display.publish_scanout(&first, rect(0, 0, 1, 1), &[8; 4]));
    let generation = display.generation();
    display.set_gpu_scanout(4, rect(0, 0, WIDTH, HEIGHT));
    let second = gpu_scanout(&display);
    assert_eq!(second.resource, 4);
    assert!(second.generation > first.generation);
    assert_eq!(second.damage, rect(0, 0, WIDTH, HEIGHT));
    assert_eq!(
        display.generation(),
        generation,
        "page flips cost no blank frame"
    );
    assert_eq!(screen_pixel(&display, 0, 0), [8; 4]);
}

fn screen_pixel(display: &DisplayHandle, x: u32, y: u32) -> [u8; 4] {
    let frame = display.frame();
    let at = ((y * frame.width + x) as usize) * BYTES_PER_PIXEL;
    frame.pixels[at..at + BYTES_PER_PIXEL].try_into().unwrap()
}
