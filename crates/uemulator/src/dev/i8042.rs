//! The i8042 keyboard controller, with a PS/2 keyboard on its first port and a PS/2 mouse on its
//! second (aux) port: ports 60h (data) and 64h (status and command), IRQ 1 and IRQ 12.
//!
//! Only machines that ask for it have one (`DevConfig::i8042`): Linux on the virtio machine
//! would otherwise find and probe it. Windows (i8042prt.sys), NTDETECT and DOS talk to it.
//!
//! The controller holds one byte in its output buffer at a time; responses to its own commands,
//! then keyboard bytes, then mouse bytes wait in queues behind it and move in as the guest reads
//! port 60h. Every byte that moves in raises the IRQ of the port it came from when the command
//! byte enables it, and the read lowers it again. Keys arrive as Linux key codes and leave as
//! scan code set 1, which is what the keyboard's set 2 looks like through the controller's
//! translation (command byte bit 6, on by default and in every OS this targets). A guest that
//! turns translation off still gets set 1 (logged once by the caller).
//!
//! Behaviour follows the IBM PC/AT technical reference and QEMU's `hw/input/pckbd.c` and
//! `ps2.c` where the two are silent.

use crate::display::{
    ABS_X, ABS_Y, BTN_LEFT, BTN_MIDDLE, BTN_RIGHT, EV_ABS, EV_KEY, EV_REL, InputDevice,
    InputHandle, KEY_CODE_MAX, POINTER_AXIS_MAX, REL_WHEEL,
};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::snapshot::Snapshot;
use alloc::collections::VecDeque;

pub(crate) const DATA_PORT: u16 = 0x60;
pub(crate) const STATUS_COMMAND_PORT: u16 = 0x64;
pub(crate) const IRQ_KEYBOARD: u8 = 1;
pub(crate) const IRQ_MOUSE: u8 = 12;
/// How long a byte from the keyboard or mouse takes to reach the output buffer, after the
/// command that asked for it or after the guest read the byte before it. A real device clocks
/// 11 bits at 10-17 kHz, about a millisecond. Software depends on there being some delay:
/// NTDETECT sends Identify (F2h), turns interrupts back on, and then polls for each reply byte
/// with them off; an instant reply raises IRQ 1 in that gap, the BIOS's `int 09h` eats the
/// bytes, NTDETECT reports UNKNOWN_KEYBOARD and Windows never creates a keyboard device. It
/// must stay well under NTDETECT's poll budget (2 x 65536 reads of port 64h, about 0.5 ms of
/// virtual time at one instruction per nanosecond), so it is shorter than a real device's.
const DEVICE_BYTE_NS: u64 = 100_000;

/// Status register (port 64h reads).
const STATUS_OUTPUT_FULL: u8 = 1 << 0;
const STATUS_SYSTEM_FLAG: u8 = 1 << 2;
/// The last write went to port 64h (a command), not 60h.
const STATUS_LAST_WRITE_WAS_COMMAND: u8 = 1 << 3;
/// The keyboard is not inhibited by the key lock.
const STATUS_NOT_INHIBITED: u8 = 1 << 4;
/// The byte in the output buffer came from the mouse.
const STATUS_AUX_OUTPUT_FULL: u8 = 1 << 5;

/// Command byte (controller RAM byte 0).
const COMMAND_KEYBOARD_INTERRUPT: u8 = 1 << 0;
const COMMAND_AUX_INTERRUPT: u8 = 1 << 1;
const COMMAND_SYSTEM_FLAG: u8 = 1 << 2;
const COMMAND_KEYBOARD_DISABLED: u8 = 1 << 4;
const COMMAND_AUX_DISABLED: u8 = 1 << 5;
pub(crate) const COMMAND_TRANSLATE: u8 = 1 << 6;
/// What a BIOS leaves: keyboard interrupt on, POST passed, translation on, the mouse port off
/// until a driver enables it.
const COMMAND_BYTE_AFTER_POST: u8 =
    COMMAND_KEYBOARD_INTERRUPT | COMMAND_SYSTEM_FLAG | COMMAND_AUX_DISABLED | COMMAND_TRANSLATE;

/// Controller commands (port 64h writes).
const CMD_READ_COMMAND_BYTE: u8 = 0x20;
const CMD_READ_RAM_LAST: u8 = 0x3f;
const CMD_WRITE_COMMAND_BYTE: u8 = 0x60;
const CMD_WRITE_RAM_LAST: u8 = 0x7f;
const CMD_DISABLE_AUX: u8 = 0xa7;
const CMD_ENABLE_AUX: u8 = 0xa8;
const CMD_TEST_AUX: u8 = 0xa9;
const CMD_SELF_TEST: u8 = 0xaa;
const CMD_TEST_KEYBOARD: u8 = 0xab;
const CMD_DISABLE_KEYBOARD: u8 = 0xad;
const CMD_ENABLE_KEYBOARD: u8 = 0xae;
const CMD_READ_INPUT_PORT: u8 = 0xc0;
const CMD_READ_OUTPUT_PORT: u8 = 0xd0;
const CMD_WRITE_OUTPUT_PORT: u8 = 0xd1;
const CMD_WRITE_KEYBOARD_OUTPUT: u8 = 0xd2;
const CMD_WRITE_AUX_OUTPUT: u8 = 0xd3;
const CMD_WRITE_TO_AUX: u8 = 0xd4;
const CMD_READ_TEST_INPUTS: u8 = 0xe0;
/// F0h-FFh pulse output port lines low; a clear bit 0 pulses the CPU reset line.
const CMD_PULSE_FIRST: u8 = 0xf0;
const PULSE_RESET_LINE: u8 = 1 << 0;

const SELF_TEST_PASSED: u8 = 0x55;
const INTERFACE_TEST_PASSED: u8 = 0x00;
/// Input port: bit 7 set is "keyboard not inhibited", bit 4 set is "more than 256 KiB of RAM".
const INPUT_PORT: u8 = 0xb0;
/// Output port: reset line high (not reset) and the A20 gate open.
const OUTPUT_PORT_RESET_HIGH: u8 = 1 << 0;
const OUTPUT_PORT_A20: u8 = 1 << 1;
const OUTPUT_PORT_KEYBOARD_FULL: u8 = 1 << 4;
const OUTPUT_PORT_AUX_FULL: u8 = 1 << 5;

/// Device replies, keyboard and mouse alike.
pub(crate) const ACK: u8 = 0xfa;
const RESEND: u8 = 0xfe;
const BASIC_ASSURANCE_PASSED: u8 = 0xaa;
const ECHO: u8 = 0xee;

/// Keyboard commands (port 60h writes that are not a controller command's data).
const KEYBOARD_SET_LEDS: u8 = 0xed;
const KEYBOARD_ECHO: u8 = 0xee;
const KEYBOARD_SCAN_CODE_SET: u8 = 0xf0;
const KEYBOARD_IDENTIFY: u8 = 0xf2;
const KEYBOARD_TYPEMATIC: u8 = 0xf3;
const KEYBOARD_ENABLE: u8 = 0xf4;
const KEYBOARD_DISABLE: u8 = 0xf5;
const KEYBOARD_DEFAULTS: u8 = 0xf6;
/// F7h-FDh set per-key typematic/make/break behaviour in scan code set 3: acknowledged, ignored.
const KEYBOARD_SET3_FIRST: u8 = 0xf7;
const KEYBOARD_SET3_LAST: u8 = 0xfd;
const KEYBOARD_RESEND: u8 = 0xfe;
const KEYBOARD_RESET: u8 = 0xff;
/// An MF2 keyboard's id. Through translation the second byte reads 41h, which is what the
/// guest sees when the command byte has translation on.
const KEYBOARD_ID_FIRST: u8 = 0xab;
const KEYBOARD_ID_SECOND: u8 = 0x83;
const KEYBOARD_ID_SECOND_TRANSLATED: u8 = 0x41;
/// The keyboard powers up in set 2 and stays there: set 1 is the translation of it.
const SCAN_CODE_SET: u8 = 2;

/// Mouse commands (bytes sent with controller command D4h).
pub(crate) const MOUSE_SCALING_1_TO_1: u8 = 0xe6;
pub(crate) const MOUSE_SCALING_2_TO_1: u8 = 0xe7;
pub(crate) const MOUSE_SET_RESOLUTION: u8 = 0xe8;
pub(crate) const MOUSE_STATUS: u8 = 0xe9;
const MOUSE_STREAM_MODE: u8 = 0xea;
const MOUSE_READ_DATA: u8 = 0xeb;
const MOUSE_RESET_WRAP: u8 = 0xec;
const MOUSE_WRAP: u8 = 0xee;
const MOUSE_REMOTE_MODE: u8 = 0xf0;
pub(crate) const MOUSE_IDENTIFY: u8 = 0xf2;
pub(crate) const MOUSE_SAMPLE_RATE: u8 = 0xf3;
pub(crate) const MOUSE_ENABLE: u8 = 0xf4;
pub(crate) const MOUSE_DISABLE: u8 = 0xf5;
pub(crate) const MOUSE_DEFAULTS: u8 = 0xf6;
const MOUSE_RESEND: u8 = 0xfe;
pub(crate) const MOUSE_RESET: u8 = 0xff;
const MOUSE_ID_STANDARD: u8 = 0x00;
/// An IntelliMouse (3 buttons and a wheel, 4-byte packets), which a driver unlocks by setting
/// the sample rate to 200, 100 and 80 in a row.
const MOUSE_ID_INTELLIMOUSE: u8 = 0x03;
const INTELLIMOUSE_KNOCK: [u8; 3] = [200, 100, 80];
const MOUSE_DEFAULT_SAMPLE_RATE: u8 = 100;
const MOUSE_DEFAULT_RESOLUTION: u8 = 2;
/// Status byte 0 bits (`MOUSE_STATUS`), and the first byte of a movement packet.
const MOUSE_STATUS_SCALING_2_TO_1: u8 = 1 << 4;
pub(crate) const MOUSE_STATUS_ENABLED: u8 = 1 << 5;
const MOUSE_STATUS_REMOTE: u8 = 1 << 6;
const PACKET_ALWAYS_ONE: u8 = 1 << 3;
const PACKET_X_NEGATIVE: u8 = 1 << 4;
const PACKET_Y_NEGATIVE: u8 = 1 << 5;
/// A packet's deltas are 9-bit two's complement: -256..=255.
const PACKET_DELTA_MIN: i32 = -256;
const PACKET_DELTA_MAX: i32 = 255;
pub(crate) const MOUSE_BUTTON_LEFT: u8 = 1 << 0;
pub(crate) const MOUSE_BUTTON_RIGHT: u8 = 1 << 1;
pub(crate) const MOUSE_BUTTON_MIDDLE: u8 = 1 << 2;

/// Bytes a device will hold for the guest before it drops input: a key press is at most six
/// bytes (Pause), so this is several dozen keys of slack.
const DEVICE_QUEUE_LIMIT: usize = 256;
/// The same for answers to commands: more, so that a queue full of input still takes them, but not
/// without end for a guest that sends commands and reads nothing.
const REPLY_QUEUE_LIMIT: usize = 2 * DEVICE_QUEUE_LIMIT;

/// Prefix of the keys the AT keyboard added (cursor block, right Ctrl and Alt...).
const EXTENDED_PREFIX: u8 = 0xe0;
/// Set 1 marks a release with bit 7 of the make code.
const BREAK_BIT: u8 = 0x80;
/// Pause has no release and its own sequence: E1 1D 45 E1 9D C5.
const PAUSE_SEQUENCE: [u8; 6] = [0xe1, 0x1d, 0x45, 0xe1, 0x9d, 0xc5];
const LINUX_KEY_PAUSE: u16 = 119;
/// Linux key codes 1 to 88 are the set 1 make codes of the same keys (Linux took them from the
/// PC keyboard); these are the rest, as (Linux code, set 1 code after E0).
const LINUX_EXTENDED_KEYS: [(u16, u8); 19] = [
    (96, 0x1c),  // KEY_KPENTER
    (97, 0x1d),  // KEY_RIGHTCTRL
    (98, 0x35),  // KEY_KPSLASH
    (99, 0x37),  // KEY_SYSRQ (Print Screen)
    (100, 0x38), // KEY_RIGHTALT
    (102, 0x47), // KEY_HOME
    (103, 0x48), // KEY_UP
    (104, 0x49), // KEY_PAGEUP
    (105, 0x4b), // KEY_LEFT
    (106, 0x4d), // KEY_RIGHT
    (107, 0x4f), // KEY_END
    (108, 0x50), // KEY_DOWN
    (109, 0x51), // KEY_PAGEDOWN
    (110, 0x52), // KEY_INSERT
    (111, 0x53), // KEY_DELETE
    (125, 0x5b), // KEY_LEFTMETA
    (126, 0x5c), // KEY_RIGHTMETA
    (127, 0x5d), // KEY_COMPOSE (menu)
    (116, 0x5e), // KEY_POWER
];
const LINUX_LAST_PLAIN_KEY: u16 = 88;
/// KEY_102ND sits in the plain range but is not at its set 1 code there; it is 56h either way.
const LINUX_KEY_102ND: u16 = 86;

/// The set 1 bytes for a press or release of a Linux key code, or nothing for a key the PC
/// keyboard does not have.
pub(crate) fn set1_bytes(code: u16, pressed: bool) -> Vec<u8> {
    let release = if pressed { 0 } else { BREAK_BIT };
    if code == LINUX_KEY_PAUSE {
        return if pressed {
            PAUSE_SEQUENCE.to_vec()
        } else {
            Vec::new()
        };
    }
    if (1..=LINUX_LAST_PLAIN_KEY).contains(&code) || code == LINUX_KEY_102ND {
        return vec![code as u8 | release];
    }
    match LINUX_EXTENDED_KEYS.iter().find(|(linux, _)| *linux == code) {
        Some((_, make)) => vec![EXTENDED_PREFIX, make | release],
        None => Vec::new(),
    }
}

/// A controller command waiting for its data byte on port 60h, or a device command waiting for
/// its argument.
#[derive(Clone, Copy, Debug, PartialEq, Snapshot)]
#[snapshot(new)]
enum Pending {
    None,
    WriteRam(u8),
    WriteOutputPort,
    WriteKeyboardOutput,
    WriteAuxOutput,
    WriteToAux,
    KeyboardArgument(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Snapshot)]
#[snapshot(new)]
enum Source {
    Controller,
    Keyboard,
    Mouse,
}

/// What a port access asks of the machine.
#[derive(Default, Debug, PartialEq)]
pub(crate) struct Effects {
    /// The guest pulsed the CPU reset line.
    pub reset: bool,
}

/// The i8042 and where its keys and mouse movement come from. The host's tablet reports
/// absolute positions and a PS/2 mouse can only send movement, so the position the guest was
/// last told about is kept and each new one is sent as the difference, one mouse count per
/// screen pixel. The guest's own pointer acceleration then makes the two drift apart; the
/// tablet would need a USB or vendor absolute device to avoid that.
#[derive(Snapshot)]
pub(crate) struct Ps2 {
    pub controller: I8042,
    #[snapshot(skip)]
    input: Option<InputHandle>,
    /// Last pointer position in screen pixels, once one has been seen.
    pointer: Option<(i32, i32)>,
    buttons: u8,
}

impl Ps2 {
    pub fn new(input: Option<InputHandle>) -> Self {
        Ps2 {
            controller: I8042::new(),
            input,
            pointer: None,
            buttons: 0,
        }
    }

    /// Moves what the host typed and pointed into the controller's queues.
    pub fn poll_input(&mut self) {
        let Some(input) = self.input.clone() else {
            return;
        };
        while let Some(batch) = input.peek(InputDevice::Keyboard) {
            for event in &batch {
                if event.kind == EV_KEY && event.code <= KEY_CODE_MAX {
                    self.controller.key(event.code, event.value != 0);
                }
            }
            input.pop(InputDevice::Keyboard);
        }
        let (width, height) = input.pointer_area();
        let pixels = |value: u32, extent: u32| -> i32 {
            (value as u64 * extent.max(2).saturating_sub(1) as u64 / POINTER_AXIS_MAX as u64) as i32
        };
        while let Some(batch) = input.peek(InputDevice::Tablet) {
            let (mut x, mut y) = self.pointer.unwrap_or_default();
            let mut wheel = 0;
            for event in &batch {
                match (event.kind, event.code) {
                    (EV_ABS, ABS_X) => x = pixels(event.value, width),
                    (EV_ABS, ABS_Y) => y = pixels(event.value, height),
                    (EV_REL, REL_WHEEL) => wheel += event.value as i32,
                    (EV_KEY, code) => {
                        let bit = match code {
                            BTN_LEFT => MOUSE_BUTTON_LEFT,
                            BTN_RIGHT => MOUSE_BUTTON_RIGHT,
                            BTN_MIDDLE => MOUSE_BUTTON_MIDDLE,
                            _ => 0,
                        };
                        if event.value != 0 {
                            self.buttons |= bit;
                        } else {
                            self.buttons &= !bit;
                        }
                    }
                    _ => {}
                }
            }
            let (dx, dy) = match self.pointer {
                Some((last_x, last_y)) => (x - last_x, y - last_y),
                None => (0, 0),
            };
            self.pointer = Some((x, y));
            self.controller.mouse(dx, dy, self.buttons, wheel);
            input.pop(InputDevice::Tablet);
        }
    }
}

#[derive(Snapshot)]
pub(crate) struct I8042 {
    /// Controller RAM; byte 0 is the command byte.
    ram: [u8; 32],
    output: Option<(u8, Source)>,
    /// The byte last read from port 60h, which reads again while the buffer is empty.
    last_read: u8,
    controller_queue: VecDeque<u8>,
    keyboard_queue: VecDeque<u8>,
    mouse_queue: VecDeque<u8>,
    pending: Pending,
    /// A mouse command waiting for its argument, which comes through D4h like the command did,
    /// so it outlives the controller command in between.
    mouse_pending: Option<u8>,
    last_write_was_command: bool,
    keyboard_scanning: bool,
    mouse: Mouse,
    /// IRQs raised since the last `take_irqs`, and which line is high now.
    raised: Vec<u8>,
    keyboard_line: bool,
    mouse_line: bool,
    /// The machine's time as of the last access or `set_time`, in nanoseconds.
    now: u64,
    /// No keyboard or mouse byte enters the output buffer before this time (`DEVICE_BYTE_NS`).
    device_byte_at: u64,
}

#[derive(Snapshot)]
struct Mouse {
    reporting: bool,
    remote: bool,
    wrap: bool,
    scaling_2_to_1: bool,
    resolution: u8,
    sample_rate: u8,
    id: u8,
    /// The last three sample rates set, to spot the IntelliMouse knock.
    recent_rates: [u8; 3],
    buttons: u8,
    /// Movement not yet sent, in mouse counts (y up, as PS/2 has it).
    dx: i32,
    dy: i32,
    wheel: i32,
}

impl Mouse {
    fn new() -> Self {
        Mouse {
            reporting: false,
            remote: false,
            wrap: false,
            scaling_2_to_1: false,
            resolution: MOUSE_DEFAULT_RESOLUTION,
            sample_rate: MOUSE_DEFAULT_SAMPLE_RATE,
            id: MOUSE_ID_STANDARD,
            recent_rates: [0; 3],
            buttons: 0,
            dx: 0,
            dy: 0,
            wheel: 0,
        }
    }

    fn defaults(&mut self) {
        let id = self.id;
        *self = Mouse::new();
        self.id = id;
    }

    /// One movement packet with as much of the pending movement as fits, 3 bytes or 4 with the
    /// IntelliMouse wheel byte.
    fn packet(&mut self) -> Vec<u8> {
        let dx = self.dx.clamp(PACKET_DELTA_MIN, PACKET_DELTA_MAX);
        let dy = self.dy.clamp(PACKET_DELTA_MIN, PACKET_DELTA_MAX);
        self.dx -= dx;
        self.dy -= dy;
        let mut first = PACKET_ALWAYS_ONE | (self.buttons & 0x07);
        if dx < 0 {
            first |= PACKET_X_NEGATIVE;
        }
        if dy < 0 {
            first |= PACKET_Y_NEGATIVE;
        }
        let mut packet = vec![first, dx as u8, dy as u8];
        if self.id == MOUSE_ID_INTELLIMOUSE {
            let wheel = self.wheel.clamp(-8, 7);
            self.wheel -= wheel;
            packet.push(wheel as u8 & 0x0f);
        }
        packet
    }

    fn status(&self) -> [u8; 3] {
        let mut flags = self.buttons & 0x07;
        if self.scaling_2_to_1 {
            flags |= MOUSE_STATUS_SCALING_2_TO_1;
        }
        if self.reporting {
            flags |= MOUSE_STATUS_ENABLED;
        }
        if self.remote {
            flags |= MOUSE_STATUS_REMOTE;
        }
        [flags, self.resolution, self.sample_rate]
    }
}

impl I8042 {
    pub fn new() -> Self {
        let mut ram = [0u8; 32];
        ram[0] = COMMAND_BYTE_AFTER_POST;
        I8042 {
            ram,
            output: None,
            last_read: 0,
            controller_queue: VecDeque::new(),
            keyboard_queue: VecDeque::new(),
            mouse_queue: VecDeque::new(),
            pending: Pending::None,
            mouse_pending: None,
            last_write_was_command: false,
            keyboard_scanning: true,
            mouse: Mouse::new(),
            raised: Vec::new(),
            keyboard_line: false,
            mouse_line: false,
            now: 0,
            device_byte_at: 0,
        }
    }

    /// Advances the controller's clock and moves a keyboard or mouse byte whose transfer time
    /// has passed into the output buffer. The caller passes the IRQ it may raise on.
    pub fn set_time(&mut self, now: u64) {
        self.now = self.now.max(now);
        self.refill();
    }

    /// When a waiting keyboard or mouse byte can enter the empty output buffer.
    pub fn next_deadline(&self) -> Option<u64> {
        let waiting = !self.keyboard_queue.is_empty() || !self.mouse_queue.is_empty();
        (self.output.is_none() && waiting && self.device_byte_at > self.now)
            .then_some(self.device_byte_at)
    }

    /// The device is now busy sending: its next byte arrives `DEVICE_BYTE_NS` from now.
    fn device_busy(&mut self) {
        self.device_byte_at = self.now + DEVICE_BYTE_NS;
    }

    fn command_byte(&self) -> u8 {
        self.ram[0]
    }

    pub fn translating(&self) -> bool {
        self.command_byte() & COMMAND_TRANSLATE != 0
    }

    pub fn read(&mut self, port: u16) -> u8 {
        match port {
            DATA_PORT => {
                if let Some((byte, source)) = self.output.take() {
                    self.last_read = byte;
                    if source != Source::Controller {
                        self.device_busy();
                    }
                }
                self.update_lines();
                self.refill();
                self.last_read
            }
            _ => self.status(),
        }
    }

    fn status(&self) -> u8 {
        let mut status = STATUS_NOT_INHIBITED;
        if self.command_byte() & COMMAND_SYSTEM_FLAG != 0 {
            status |= STATUS_SYSTEM_FLAG;
        }
        if self.last_write_was_command {
            status |= STATUS_LAST_WRITE_WAS_COMMAND;
        }
        match self.output {
            Some((_, Source::Mouse)) => status |= STATUS_OUTPUT_FULL | STATUS_AUX_OUTPUT_FULL,
            Some(_) => status |= STATUS_OUTPUT_FULL,
            None => {}
        }
        status
    }

    pub fn write(&mut self, port: u16, byte: u8) -> Effects {
        let mut effects = Effects::default();
        if port == STATUS_COMMAND_PORT {
            self.last_write_was_command = true;
            self.pending = Pending::None;
            self.controller_command(byte, &mut effects);
        } else {
            self.last_write_was_command = false;
            match core::mem::replace(&mut self.pending, Pending::None) {
                Pending::WriteRam(index) => {
                    self.ram[index as usize] = byte;
                    self.update_lines();
                }
                Pending::WriteOutputPort => effects.reset = byte & OUTPUT_PORT_RESET_HIGH == 0,
                Pending::WriteKeyboardOutput => self.push(Source::Keyboard, &[byte]),
                Pending::WriteAuxOutput => self.push(Source::Mouse, &[byte]),
                Pending::WriteToAux => {
                    self.device_busy();
                    match self.mouse_pending.take() {
                        Some(command) => self.mouse_argument(command, byte),
                        None => self.mouse_command(byte),
                    }
                }
                Pending::KeyboardArgument(command) => {
                    self.device_busy();
                    self.keyboard_argument(command, byte)
                }
                Pending::None => {
                    self.device_busy();
                    self.keyboard_command(byte)
                }
            }
        }
        self.refill();
        effects
    }

    fn controller_command(&mut self, command: u8, effects: &mut Effects) {
        match command {
            CMD_READ_COMMAND_BYTE..=CMD_READ_RAM_LAST => {
                let byte = self.ram[(command - CMD_READ_COMMAND_BYTE) as usize];
                self.reply(byte);
            }
            CMD_WRITE_COMMAND_BYTE..=CMD_WRITE_RAM_LAST => {
                self.pending = Pending::WriteRam(command - CMD_WRITE_COMMAND_BYTE);
            }
            CMD_DISABLE_AUX => self.ram[0] |= COMMAND_AUX_DISABLED,
            CMD_ENABLE_AUX => self.ram[0] &= !COMMAND_AUX_DISABLED,
            CMD_TEST_AUX | CMD_TEST_KEYBOARD => self.reply(INTERFACE_TEST_PASSED),
            CMD_SELF_TEST => {
                self.ram[0] |= COMMAND_SYSTEM_FLAG;
                self.reply(SELF_TEST_PASSED);
            }
            CMD_DISABLE_KEYBOARD => self.ram[0] |= COMMAND_KEYBOARD_DISABLED,
            CMD_ENABLE_KEYBOARD => self.ram[0] &= !COMMAND_KEYBOARD_DISABLED,
            CMD_READ_INPUT_PORT => self.reply(INPUT_PORT),
            CMD_READ_OUTPUT_PORT => {
                let mut port = OUTPUT_PORT_RESET_HIGH | OUTPUT_PORT_A20;
                match self.output {
                    Some((_, Source::Mouse)) => port |= OUTPUT_PORT_AUX_FULL,
                    Some(_) => port |= OUTPUT_PORT_KEYBOARD_FULL,
                    None => {}
                }
                self.reply(port);
            }
            CMD_WRITE_OUTPUT_PORT => self.pending = Pending::WriteOutputPort,
            CMD_WRITE_KEYBOARD_OUTPUT => self.pending = Pending::WriteKeyboardOutput,
            CMD_WRITE_AUX_OUTPUT => self.pending = Pending::WriteAuxOutput,
            CMD_WRITE_TO_AUX => self.pending = Pending::WriteToAux,
            CMD_READ_TEST_INPUTS => self.reply(0),
            CMD_PULSE_FIRST..=u8::MAX => effects.reset = command & PULSE_RESET_LINE == 0,
            // Everything else (A20 gate commands DDh/DFh, vendor commands) does nothing here.
            _ => {}
        }
        self.update_lines();
    }

    fn keyboard_command(&mut self, command: u8) {
        // Talking to the keyboard enables its interface, as on real controllers.
        self.ram[0] &= !COMMAND_KEYBOARD_DISABLED;
        match command {
            KEYBOARD_SET_LEDS | KEYBOARD_SCAN_CODE_SET | KEYBOARD_TYPEMATIC => {
                self.pending = Pending::KeyboardArgument(command);
                self.push(Source::Keyboard, &[ACK]);
            }
            KEYBOARD_ECHO => self.push(Source::Keyboard, &[ECHO]),
            KEYBOARD_IDENTIFY => {
                let second = if self.translating() {
                    KEYBOARD_ID_SECOND_TRANSLATED
                } else {
                    KEYBOARD_ID_SECOND
                };
                self.push(Source::Keyboard, &[ACK, KEYBOARD_ID_FIRST, second]);
            }
            KEYBOARD_ENABLE => {
                self.keyboard_scanning = true;
                self.push(Source::Keyboard, &[ACK]);
            }
            KEYBOARD_DISABLE => {
                self.keyboard_scanning = false;
                self.keyboard_queue.clear();
                self.push(Source::Keyboard, &[ACK]);
            }
            KEYBOARD_DEFAULTS | KEYBOARD_SET3_FIRST..=KEYBOARD_SET3_LAST | KEYBOARD_RESEND => {
                self.push(Source::Keyboard, &[ACK]);
            }
            KEYBOARD_RESET => {
                self.keyboard_scanning = true;
                self.keyboard_queue.clear();
                self.push(Source::Keyboard, &[ACK, BASIC_ASSURANCE_PASSED]);
            }
            _ => self.push(Source::Keyboard, &[RESEND]),
        }
    }

    fn keyboard_argument(&mut self, command: u8, argument: u8) {
        if command == KEYBOARD_SCAN_CODE_SET && argument == 0 {
            self.push(Source::Keyboard, &[ACK, SCAN_CODE_SET]);
        } else {
            self.push(Source::Keyboard, &[ACK]);
        }
    }

    fn mouse_command(&mut self, command: u8) {
        let mouse = &mut self.mouse;
        if mouse.wrap && command != MOUSE_RESET_WRAP && command != MOUSE_RESET {
            self.push(Source::Mouse, &[command]);
            return;
        }
        let reply: Vec<u8> = match command {
            MOUSE_SCALING_1_TO_1 => {
                mouse.scaling_2_to_1 = false;
                vec![ACK]
            }
            MOUSE_SCALING_2_TO_1 => {
                mouse.scaling_2_to_1 = true;
                vec![ACK]
            }
            MOUSE_SET_RESOLUTION | MOUSE_SAMPLE_RATE => {
                self.mouse_pending = Some(command);
                vec![ACK]
            }
            MOUSE_STATUS => {
                let mut reply = vec![ACK];
                reply.extend_from_slice(&mouse.status());
                reply
            }
            MOUSE_STREAM_MODE => {
                mouse.remote = false;
                vec![ACK]
            }
            MOUSE_READ_DATA => {
                let mut reply = vec![ACK];
                reply.extend(mouse.packet());
                reply
            }
            MOUSE_RESET_WRAP => {
                mouse.wrap = false;
                vec![ACK]
            }
            MOUSE_WRAP => {
                mouse.wrap = true;
                vec![ACK]
            }
            MOUSE_REMOTE_MODE => {
                mouse.remote = true;
                vec![ACK]
            }
            MOUSE_IDENTIFY => vec![ACK, mouse.id],
            MOUSE_ENABLE => {
                mouse.reporting = true;
                vec![ACK]
            }
            MOUSE_DISABLE => {
                mouse.reporting = false;
                vec![ACK]
            }
            MOUSE_DEFAULTS => {
                mouse.defaults();
                vec![ACK]
            }
            MOUSE_RESEND => vec![ACK],
            MOUSE_RESET => {
                *mouse = Mouse::new();
                self.mouse_queue.clear();
                vec![ACK, BASIC_ASSURANCE_PASSED, MOUSE_ID_STANDARD]
            }
            _ => vec![RESEND],
        };
        self.push(Source::Mouse, &reply);
    }

    /// A mouse command, and its argument for the two that take one, from the BIOS's
    /// pointing-device service (`int 15h` C2h). The reply comes straight back instead of through
    /// the output buffer, where each byte takes `DEVICE_BYTE_NS` that a BIOS call does not wait
    /// for. Bytes the guest has not read yet stay queued, except across a reset, which drops
    /// them as it does for the guest's own.
    #[cfg(not(freestanding))]
    pub fn bios_mouse_command(&mut self, command: u8, argument: Option<u8>) -> Vec<u8> {
        let waiting = core::mem::take(&mut self.mouse_queue);
        self.mouse_command(command);
        if let (Some(argument), Some(pending)) = (argument, self.mouse_pending.take()) {
            self.mouse_argument(pending, argument);
        }
        let reply = core::mem::replace(&mut self.mouse_queue, waiting);
        if command == MOUSE_RESET {
            self.mouse_queue.clear();
        }
        reply.into()
    }

    fn mouse_argument(&mut self, command: u8, argument: u8) {
        let mouse = &mut self.mouse;
        if command == MOUSE_SAMPLE_RATE {
            mouse.sample_rate = argument;
            mouse.recent_rates = [mouse.recent_rates[1], mouse.recent_rates[2], argument];
            if mouse.recent_rates == INTELLIMOUSE_KNOCK {
                mouse.id = MOUSE_ID_INTELLIMOUSE;
            }
        } else {
            mouse.resolution = argument;
        }
        self.push(Source::Mouse, &[ACK]);
    }

    /// A key pressed or released on the host, by Linux key code. Dropped while the keyboard is
    /// not scanning, or when the guest has stopped reading and the queue is full.
    /// Keyboard bytes waiting behind the output buffer.
    pub fn keyboard_backlog(&self) -> usize {
        self.keyboard_queue.len()
    }

    pub fn key(&mut self, code: u16, pressed: bool) {
        if !self.keyboard_scanning {
            return;
        }
        let bytes = set1_bytes(code, pressed);
        if self.keyboard_queue.len() + bytes.len() > DEVICE_QUEUE_LIMIT {
            return;
        }
        self.keyboard_queue.extend(bytes);
        self.refill();
    }

    /// Mouse movement in counts (x right, y down, as the host sees the screen), buttons as
    /// `MOUSE_BUTTON_*` bits, wheel clicks (positive away from the user). Sent as packets while
    /// the guest has reporting on in stream mode; otherwise it waits for a read-data command.
    pub fn mouse(&mut self, dx: i32, dy: i32, buttons: u8, wheel: i32) {
        let mouse = &mut self.mouse;
        let changed = dx != 0 || dy != 0 || wheel != 0 || buttons != mouse.buttons;
        mouse.dx = mouse.dx.saturating_add(dx);
        // PS/2 counts y upwards.
        mouse.dy = mouse.dy.saturating_sub(dy);
        // The IntelliMouse counts a click away from the user as -1.
        mouse.wheel = mouse.wheel.saturating_sub(wheel);
        mouse.buttons = buttons;
        if !changed || !mouse.reporting || mouse.remote || mouse.wrap {
            return;
        }
        loop {
            let packet = self.mouse.packet();
            if self.mouse_queue.len() + packet.len() > DEVICE_QUEUE_LIMIT {
                break;
            }
            self.mouse_queue.extend(packet);
            let mouse = &self.mouse;
            if mouse.dx == 0 && mouse.dy == 0 && mouse.wheel == 0 {
                break;
            }
        }
        self.refill();
    }

    fn reply(&mut self, byte: u8) {
        self.push(Source::Controller, &[byte]);
    }

    fn push(&mut self, source: Source, bytes: &[u8]) {
        let queue = match source {
            Source::Controller => &mut self.controller_queue,
            Source::Keyboard => &mut self.keyboard_queue,
            Source::Mouse => &mut self.mouse_queue,
        };
        if queue.len() + bytes.len() <= REPLY_QUEUE_LIMIT {
            queue.extend(bytes);
        }
    }

    /// Moves the next waiting byte into an empty output buffer.
    fn refill(&mut self) {
        if self.output.is_none() {
            let command = self.command_byte();
            self.output = if let Some(byte) = self.controller_queue.pop_front() {
                Some((byte, Source::Controller))
            } else if self.now < self.device_byte_at {
                None
            } else if command & COMMAND_KEYBOARD_DISABLED == 0
                && let Some(byte) = self.keyboard_queue.pop_front()
            {
                Some((byte, Source::Keyboard))
            } else if command & COMMAND_AUX_DISABLED == 0
                && let Some(byte) = self.mouse_queue.pop_front()
            {
                Some((byte, Source::Mouse))
            } else {
                None
            };
        }
        self.update_lines();
    }

    /// IRQ 1 is high while a keyboard (or controller) byte waits and the command byte enables
    /// it, IRQ 12 likewise for a mouse byte. A rising line is an edge for the PIC.
    fn update_lines(&mut self) {
        let command = self.command_byte();
        let keyboard = matches!(
            self.output,
            Some((_, Source::Keyboard | Source::Controller))
        ) && command & COMMAND_KEYBOARD_INTERRUPT != 0;
        let mouse =
            matches!(self.output, Some((_, Source::Mouse))) && command & COMMAND_AUX_INTERRUPT != 0;
        if keyboard && !self.keyboard_line {
            self.raised.push(IRQ_KEYBOARD);
        }
        if mouse && !self.mouse_line {
            self.raised.push(IRQ_MOUSE);
        }
        self.keyboard_line = keyboard;
        self.mouse_line = mouse;
    }

    /// IRQs that rose since the last call, and the lines that are low now.
    pub fn take_irqs(&mut self) -> (Vec<u8>, [(u8, bool); 2]) {
        (
            core::mem::take(&mut self.raised),
            [
                (IRQ_KEYBOARD, self.keyboard_line),
                (IRQ_MOUSE, self.mouse_line),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lets one device byte's transfer time pass.
    fn wait_a_byte(controller: &mut I8042) {
        controller.set_time(controller.now + DEVICE_BYTE_NS);
    }

    fn read_all(controller: &mut I8042) -> Vec<u8> {
        let mut bytes = Vec::new();
        wait_a_byte(controller);
        while controller.read(STATUS_COMMAND_PORT) & STATUS_OUTPUT_FULL != 0 {
            bytes.push(controller.read(DATA_PORT));
            wait_a_byte(controller);
        }
        bytes
    }

    fn command(controller: &mut I8042, command: u8) -> Vec<u8> {
        controller.write(STATUS_COMMAND_PORT, command);
        read_all(controller)
    }

    fn keyboard(controller: &mut I8042, bytes: &[u8]) -> Vec<u8> {
        for byte in bytes {
            controller.write(DATA_PORT, *byte);
        }
        read_all(controller)
    }

    fn mouse(controller: &mut I8042, bytes: &[u8]) -> Vec<u8> {
        let mut replies = Vec::new();
        for byte in bytes {
            controller.write(STATUS_COMMAND_PORT, CMD_WRITE_TO_AUX);
            controller.write(DATA_PORT, *byte);
            replies.extend(read_all(controller));
        }
        replies
    }

    #[test]
    fn an_idle_controller_has_nothing_to_read_and_is_not_inhibited() {
        let mut controller = I8042::new();
        let status = controller.read(STATUS_COMMAND_PORT);
        assert_eq!(status & STATUS_OUTPUT_FULL, 0);
        assert_ne!(status & STATUS_NOT_INHIBITED, 0);
        assert_ne!(status & STATUS_SYSTEM_FLAG, 0, "POST passed");
        assert_eq!(status & 0x02, 0, "the input buffer is always free");
    }

    #[test]
    fn self_test_interface_tests_and_the_command_byte() {
        let mut controller = I8042::new();
        assert_eq!(command(&mut controller, CMD_SELF_TEST), [SELF_TEST_PASSED]);
        assert_eq!(command(&mut controller, CMD_TEST_KEYBOARD), [0]);
        assert_eq!(command(&mut controller, CMD_TEST_AUX), [0]);
        assert_eq!(
            command(&mut controller, CMD_READ_COMMAND_BYTE),
            [COMMAND_BYTE_AFTER_POST]
        );
        controller.write(STATUS_COMMAND_PORT, CMD_WRITE_COMMAND_BYTE);
        controller.write(DATA_PORT, 0x03);
        assert_eq!(command(&mut controller, CMD_READ_COMMAND_BYTE), [0x03]);
        assert!(!controller.translating());
    }

    #[test]
    fn keyboard_reset_and_identify_answer_like_an_mf2_keyboard() {
        let mut controller = I8042::new();
        assert_eq!(
            keyboard(&mut controller, &[KEYBOARD_RESET]),
            [ACK, BASIC_ASSURANCE_PASSED]
        );
        assert_eq!(
            keyboard(&mut controller, &[KEYBOARD_IDENTIFY]),
            [ACK, KEYBOARD_ID_FIRST, KEYBOARD_ID_SECOND_TRANSLATED]
        );
        assert_eq!(
            keyboard(&mut controller, &[KEYBOARD_SET_LEDS, 0x07]),
            [ACK, ACK]
        );
        assert_eq!(
            keyboard(&mut controller, &[KEYBOARD_SCAN_CODE_SET, 0]),
            [ACK, ACK, SCAN_CODE_SET]
        );
        assert_eq!(keyboard(&mut controller, &[0x42]), [RESEND]);
    }

    #[test]
    fn keys_become_set_1_make_and_break_codes() {
        let mut controller = I8042::new();
        const KEY_A: u16 = 30;
        const KEY_UP: u16 = 103;
        const KEY_F8: u16 = 66;
        controller.key(KEY_A, true);
        controller.key(KEY_A, false);
        controller.key(KEY_UP, true);
        controller.key(KEY_UP, false);
        controller.key(KEY_F8, true);
        controller.key(LINUX_KEY_PAUSE, true);
        controller.key(LINUX_KEY_PAUSE, false);
        let mut expected = vec![0x1e, 0x9e, 0xe0, 0x48, 0xe0, 0xc8, 0x42];
        expected.extend(PAUSE_SEQUENCE);
        assert_eq!(read_all(&mut controller), expected);
    }

    #[test]
    fn a_disabled_keyboard_interface_holds_keys_until_enabled() {
        let mut controller = I8042::new();
        command(&mut controller, CMD_DISABLE_KEYBOARD);
        controller.key(30, true);
        assert!(read_all(&mut controller).is_empty());
        assert_eq!(command(&mut controller, CMD_ENABLE_KEYBOARD), [0x1e]);
    }

    #[test]
    fn a_keyboard_that_is_not_scanning_drops_keys() {
        let mut controller = I8042::new();
        keyboard(&mut controller, &[KEYBOARD_DISABLE]);
        controller.key(30, true);
        assert!(read_all(&mut controller).is_empty());
        keyboard(&mut controller, &[KEYBOARD_ENABLE]);
        controller.key(30, true);
        assert_eq!(read_all(&mut controller), [0x1e]);
    }

    #[test]
    fn each_keyboard_byte_raises_irq_1_and_the_read_lowers_it() {
        let mut controller = I8042::new();
        controller.key(30, true);
        controller.key(30, false);
        let (raised, lines) = controller.take_irqs();
        assert_eq!(raised, [IRQ_KEYBOARD]);
        assert_eq!(lines[0], (IRQ_KEYBOARD, true));
        assert_eq!(controller.read(DATA_PORT), 0x1e);
        let (raised, lines) = controller.take_irqs();
        assert!(raised.is_empty());
        assert_eq!(lines[0], (IRQ_KEYBOARD, false), "the read lowered it");
        wait_a_byte(&mut controller);
        let (raised, lines) = controller.take_irqs();
        assert_eq!(raised, [IRQ_KEYBOARD], "the next byte raised it");
        assert_eq!(lines[0], (IRQ_KEYBOARD, true));
        assert_eq!(controller.read(DATA_PORT), 0x9e);
        let (raised, lines) = controller.take_irqs();
        assert!(raised.is_empty());
        assert_eq!(lines[0], (IRQ_KEYBOARD, false));
        assert_eq!(
            controller.read(DATA_PORT),
            0x9e,
            "an empty buffer reads the last byte"
        );
    }

    /// What NTDETECT relies on: after a command the reply is not there at once, so it is
    /// still in the buffer when the guest polls for it with interrupts off.
    #[test]
    fn a_keyboard_reply_arrives_a_byte_time_after_the_command_and_each_read() {
        let mut controller = I8042::new();
        controller.set_time(1_000);
        controller.write(DATA_PORT, KEYBOARD_IDENTIFY);
        assert_eq!(controller.read(STATUS_COMMAND_PORT) & STATUS_OUTPUT_FULL, 0);
        assert_eq!(controller.next_deadline(), Some(1_000 + DEVICE_BYTE_NS));
        controller.set_time(1_000 + DEVICE_BYTE_NS - 1);
        assert_eq!(controller.read(STATUS_COMMAND_PORT) & STATUS_OUTPUT_FULL, 0);
        controller.set_time(1_000 + DEVICE_BYTE_NS);
        assert_eq!(controller.take_irqs().0, [IRQ_KEYBOARD]);
        assert_eq!(controller.read(DATA_PORT), ACK);
        assert_eq!(
            controller.read(STATUS_COMMAND_PORT) & STATUS_OUTPUT_FULL,
            0,
            "the second byte is still on its way"
        );
        wait_a_byte(&mut controller);
        assert_eq!(controller.read(DATA_PORT), KEYBOARD_ID_FIRST);
        wait_a_byte(&mut controller);
        assert_eq!(controller.read(DATA_PORT), KEYBOARD_ID_SECOND_TRANSLATED);
        assert_eq!(controller.next_deadline(), None);
    }

    #[test]
    fn a_controller_reply_is_there_at_once() {
        let mut controller = I8042::new();
        controller.write(STATUS_COMMAND_PORT, CMD_SELF_TEST);
        assert_eq!(controller.read(DATA_PORT), SELF_TEST_PASSED);
    }

    #[test]
    fn with_the_keyboard_interrupt_off_nothing_is_raised() {
        let mut controller = I8042::new();
        controller.write(STATUS_COMMAND_PORT, CMD_WRITE_COMMAND_BYTE);
        controller.write(DATA_PORT, COMMAND_TRANSLATE);
        controller.take_irqs();
        controller.key(30, true);
        assert!(controller.take_irqs().0.is_empty());
        assert_ne!(controller.read(STATUS_COMMAND_PORT) & STATUS_OUTPUT_FULL, 0);
    }

    #[test]
    fn pulsing_the_reset_line_or_clearing_it_in_the_output_port_resets() {
        let mut controller = I8042::new();
        assert!(controller.write(STATUS_COMMAND_PORT, 0xfe).reset);
        assert!(!controller.write(STATUS_COMMAND_PORT, 0xff).reset);
        controller.write(STATUS_COMMAND_PORT, CMD_WRITE_OUTPUT_PORT);
        assert!(
            !controller
                .write(DATA_PORT, OUTPUT_PORT_RESET_HIGH | OUTPUT_PORT_A20)
                .reset
        );
        controller.write(STATUS_COMMAND_PORT, CMD_WRITE_OUTPUT_PORT);
        assert!(controller.write(DATA_PORT, OUTPUT_PORT_A20).reset);
    }

    #[test]
    fn the_mouse_resets_identifies_and_becomes_an_intellimouse() {
        let mut controller = I8042::new();
        command(&mut controller, CMD_ENABLE_AUX);
        assert_eq!(
            mouse(&mut controller, &[MOUSE_RESET]),
            [ACK, BASIC_ASSURANCE_PASSED, MOUSE_ID_STANDARD]
        );
        assert_eq!(
            mouse(&mut controller, &[MOUSE_IDENTIFY]),
            [ACK, MOUSE_ID_STANDARD]
        );
        for rate in INTELLIMOUSE_KNOCK {
            assert_eq!(
                mouse(&mut controller, &[MOUSE_SAMPLE_RATE, rate]),
                [ACK, ACK]
            );
        }
        assert_eq!(
            mouse(&mut controller, &[MOUSE_IDENTIFY]),
            [ACK, MOUSE_ID_INTELLIMOUSE]
        );
        assert_eq!(
            mouse(&mut controller, &[MOUSE_STATUS]),
            [ACK, 0, MOUSE_DEFAULT_RESOLUTION, 80]
        );
    }

    #[test]
    fn mouse_bytes_set_the_aux_status_bit_and_raise_irq_12() {
        let mut controller = I8042::new();
        controller.write(STATUS_COMMAND_PORT, CMD_WRITE_COMMAND_BYTE);
        controller.write(
            DATA_PORT,
            COMMAND_BYTE_AFTER_POST & !COMMAND_AUX_DISABLED | COMMAND_AUX_INTERRUPT,
        );
        controller.take_irqs();
        mouse(&mut controller, &[MOUSE_ENABLE]);
        controller.take_irqs();
        controller.mouse(5, 3, MOUSE_BUTTON_LEFT, 0);
        assert_eq!(controller.take_irqs().0, [IRQ_MOUSE]);
        let status = controller.read(STATUS_COMMAND_PORT);
        assert_ne!(status & STATUS_AUX_OUTPUT_FULL, 0);
        let packet = read_all(&mut controller);
        assert_eq!(
            packet,
            [
                PACKET_ALWAYS_ONE | PACKET_Y_NEGATIVE | MOUSE_BUTTON_LEFT,
                5,
                (-3i8) as u8
            ]
        );
    }

    #[test]
    fn a_large_mouse_move_is_split_into_packets_and_nothing_moves_while_disabled() {
        let mut controller = I8042::new();
        command(&mut controller, CMD_ENABLE_AUX);
        controller.mouse(100, 0, 0, 0);
        assert!(
            read_all(&mut controller).is_empty(),
            "reporting is off after reset"
        );
        mouse(&mut controller, &[MOUSE_RESET, MOUSE_ENABLE]);
        controller.mouse(300, 0, 0, 0);
        let bytes = read_all(&mut controller);
        assert_eq!(bytes.len(), 6);
        assert_eq!(bytes[1] as i8 as i32 + bytes[4] as i8 as i32 + 256, 300);
    }

    /// A guest that sends commands and never reads the replies must not grow host memory.
    #[test]
    fn replies_nobody_reads_are_bounded() {
        let mut controller = I8042::new();
        for _ in 0..10_000 {
            controller.write(STATUS_COMMAND_PORT, CMD_READ_COMMAND_BYTE);
            controller.write(DATA_PORT, KEYBOARD_IDENTIFY);
            controller.write(STATUS_COMMAND_PORT, CMD_WRITE_TO_AUX);
            controller.write(DATA_PORT, MOUSE_IDENTIFY);
        }
        for queue in [
            &controller.controller_queue,
            &controller.keyboard_queue,
            &controller.mouse_queue,
        ] {
            assert!(queue.len() <= 2 * DEVICE_QUEUE_LIMIT, "{}", queue.len());
        }
    }
}
