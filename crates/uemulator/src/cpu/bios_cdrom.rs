//! CD-ROM boot (El Torito, no emulation) and `int 13h` on a CD-ROM drive.
//!
//! An install CD (Windows' etfsboot, isolinux) carries a boot catalog the boot record volume
//! descriptor at sector 17 points at. Its default entry names a boot image the BIOS loads and
//! starts with the CD's drive number in DL; the image then reads the rest of the CD through the
//! EDD calls (`int 13h` AH=42h) in 2048-byte sectors. Only no-emulation images are booted:
//! floppy and hard-disk emulation (an image that pretends to be drive 00h or 80h) is what old
//! DOS CDs used, and nothing this targets needs it.

use super::*;

/// The drive number of the first CD-ROM: what SeaBIOS and most BIOSes give a no-emulation CD.
pub(super) const FIRST_CDROM_DRIVE: u8 = 0xe0;
pub(super) const CD_SECTOR_BYTES: usize = 2048;

/// ISO 9660 puts its volume descriptors from sector 16 on; El Torito's boot record is at 17.
const BOOT_RECORD_SECTOR: u64 = 17;
const BOOT_RECORD_ID: &[u8] = b"\0CD001\x01EL TORITO SPECIFICATION";
const BOOT_RECORD_CATALOG_OFFSET: usize = 0x47;

/// The catalog's first entry validates it: header id 1, 55 AA at its end, and its 16 words sum
/// to zero.
const CATALOG_ENTRY_BYTES: usize = 32;
const VALIDATION_HEADER_ID: u8 = 0x01;
const VALIDATION_KEY_OFFSET: usize = 0x1e;
const VALIDATION_KEY: [u8; 2] = [0x55, 0xaa];
/// The default entry follows: bootable indicator, media type, load segment, system type,
/// sector count (in 512-byte "virtual sectors"), the image's first CD sector.
const DEFAULT_ENTRY_BOOTABLE: u8 = 0x88;
const MEDIA_TYPE_MASK: u8 = 0x0f;
const MEDIA_NO_EMULATION: u8 = 0x00;
/// A load segment of zero means the traditional 07C0h.
const DEFAULT_LOAD_SEGMENT: u16 = 0x07c0;
const VIRTUAL_SECTOR_BYTES: usize = 512;

/// `int 13h` AH=4Bh: AL=00h terminates disk emulation, AL=01h only reports it. Both fill the
/// 13h-byte specification packet at DS:SI.
const EMULATION_STATUS_TERMINATE: u8 = 0x00;
const EMULATION_STATUS_GET: u8 = 0x01;
const SPECIFICATION_PACKET_BYTES: usize = 0x13;

/// An extended parameters block for a removable drive whose geometry means nothing.
const EDD_FLAGS_REMOVABLE: u16 = 0x0004;

/// The boot image `bios_boot` started, as `int 13h` AH=4Bh describes it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct BootImage {
    drive: u8,
    first_sector: u32,
    load_segment: u16,
    virtual_sectors: u16,
}

/// The no-emulation boot image a CD's El Torito catalog names, if it has a bootable one.
fn find_boot_image(cdrom: &mut dyn crate::disk::BlockBackend) -> Option<BootImage> {
    let mut sector = [0u8; CD_SECTOR_BYTES];
    let mut read = |lba: u64, sector: &mut [u8; CD_SECTOR_BYTES]| {
        cdrom
            .read_at(lba.checked_mul(CD_SECTOR_BYTES as u64)?, sector)
            .ok()
    };
    read(BOOT_RECORD_SECTOR, &mut sector)?;
    if !sector.starts_with(BOOT_RECORD_ID) {
        return None;
    }
    let catalog = u32::from_le_bytes(
        sector[BOOT_RECORD_CATALOG_OFFSET..BOOT_RECORD_CATALOG_OFFSET + 4]
            .try_into()
            .ok()?,
    );
    read(catalog as u64, &mut sector)?;
    let validation = &sector[..CATALOG_ENTRY_BYTES];
    let checksum = validation
        .as_chunks::<2>()
        .0
        .iter()
        .fold(0u16, |sum, word| {
            sum.wrapping_add(u16::from_le_bytes([word[0], word[1]]))
        });
    if validation[0] != VALIDATION_HEADER_ID
        || validation[VALIDATION_KEY_OFFSET..] != VALIDATION_KEY
        || checksum != 0
    {
        return None;
    }
    let entry = &sector[CATALOG_ENTRY_BYTES..2 * CATALOG_ENTRY_BYTES];
    if entry[0] != DEFAULT_ENTRY_BOOTABLE || entry[1] & MEDIA_TYPE_MASK != MEDIA_NO_EMULATION {
        return None;
    }
    let load_segment = match u16::from_le_bytes([entry[2], entry[3]]) {
        0 => DEFAULT_LOAD_SEGMENT,
        segment => segment,
    };
    Some(BootImage {
        drive: FIRST_CDROM_DRIVE,
        first_sector: u32::from_le_bytes(entry[8..12].try_into().ok()?),
        load_segment,
        virtual_sectors: u16::from_le_bytes([entry[6], entry[7]]),
    })
}

impl Cpu {
    /// Loads and starts the first CD-ROM's boot image at its load segment, offset 0 (as SeaBIOS
    /// does). False, with nothing changed, when there is no CD or it has no image to boot.
    pub(super) fn bios_boot_cdrom(&mut self) -> bool {
        let found = {
            let mut devices = self.dev.lock();
            devices.cdrom_backend(0).and_then(|cdrom| {
                let image = find_boot_image(cdrom)?;
                let mut bytes = vec![0u8; image.virtual_sectors as usize * VIRTUAL_SECTOR_BYTES];
                let start = image.first_sector as u64 * CD_SECTOR_BYTES as u64;
                cdrom.read_at(start, &mut bytes).ok()?;
                Some((image, bytes))
            })
        };
        let Some((image, bytes)) = found else {
            return false;
        };
        if !self.store((image.load_segment as u64) << 4, &bytes) {
            return false;
        }
        if let Some(bios) = self.bios.as_mut() {
            bios.cdrom_boot = Some(image);
        }
        self.bios_start_boot_code(image.load_segment, 0, image.drive);
        true
    }

    /// `int 13h` on CD-ROM `index`: the EDD calls in 2048-byte sectors and the El Torito status
    /// call. The CHS calls fail, as they do on a real BIOS's no-emulation drive.
    pub(super) fn bios_cdrom_disk(&mut self, function: u8, index: usize) {
        let drive = Drive::Cdrom(index);
        match function {
            // Status, verify, seek, ready, recalibrate: nothing to do.
            0x01 | 0x04 | 0x0c | 0x0d | 0x10 | 0x11 | 0x44 | 0x47 => self.succeed(),
            0x41 if self.reg16(RBX) == EDD_INSTALL_CHECK => {
                self.set_reg16(RBX, EDD_INSTALL_CHECK_REPLY);
                self.set_reg16(RCX, EDD_SUPPORT);
                self.succeed();
                self.set_ah(EDD_VERSION_3);
            }
            0x42 | 0x43 => self.bios_extended_transfer(drive, function == 0x43),
            0x48 => self.bios_cdrom_parameters(index),
            0x4b => self.bios_emulation_status(),
            _ => self.fail(STATUS_BAD_COMMAND),
        }
    }

    /// `int 13h` AH=48h on a CD: 2048-byte sectors, no geometry.
    fn bios_cdrom_parameters(&mut self, index: usize) {
        let buffer = self.real_address(SEG_DS, self.reg16(RSI));
        let size = self.peek_u16(buffer).unwrap_or(0) as usize;
        if size < EDD_PARAMETERS_BYTES {
            return self.fail(STATUS_BAD_COMMAND);
        }
        let sectors =
            self.dev.lock().cdrom_backend(index).map_or(0, |d| d.len()) / CD_SECTOR_BYTES as u64;
        let mut block = [0u8; EDD_PARAMETERS_BYTES];
        block[0..2].copy_from_slice(&(EDD_PARAMETERS_BYTES as u16).to_le_bytes());
        block[2..4].copy_from_slice(&EDD_FLAGS_REMOVABLE.to_le_bytes());
        block[16..24].copy_from_slice(&sectors.to_le_bytes());
        block[24..26].copy_from_slice(&(CD_SECTOR_BYTES as u16).to_le_bytes());
        self.store(buffer, &block);
        self.succeed();
    }

    /// `int 13h` AH=4Bh: the El Torito specification packet. Only the drive that was booted has
    /// one; a no-emulation boot has no emulation to terminate, so AL=00h only reports too.
    fn bios_emulation_status(&mut self) {
        let image = self.bios.as_ref().and_then(|bios| bios.cdrom_boot);
        let image = match (self.al(), image) {
            (EMULATION_STATUS_TERMINATE | EMULATION_STATUS_GET, Some(image))
                if image.drive == self.dl() =>
            {
                image
            }
            _ => return self.fail(STATUS_BAD_COMMAND),
        };
        let mut packet = [0u8; SPECIFICATION_PACKET_BYTES];
        packet[0] = SPECIFICATION_PACKET_BYTES as u8;
        packet[1] = MEDIA_NO_EMULATION;
        packet[2] = image.drive;
        packet[4..8].copy_from_slice(&image.first_sector.to_le_bytes());
        packet[0x0c..0x0e].copy_from_slice(&image.load_segment.to_le_bytes());
        packet[0x0e..0x10].copy_from_slice(&image.virtual_sectors.to_le_bytes());
        let buffer = self.real_address(SEG_DS, self.reg16(RSI));
        self.store(buffer, &packet);
        self.succeed();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dev::DevConfig;
    use crate::disk::Disk;
    use crate::testkit::{Harness, Stop};

    const CATALOG_SECTOR: u32 = 19;
    const IMAGE_SECTOR: u32 = 21;
    const CD_SECTORS: usize = 24;

    /// A CD of `CD_SECTORS` sectors, sector `n` filled with `n`, carrying an El Torito catalog
    /// whose default entry is `image` at `IMAGE_SECTOR` (load segment 0, one CD sector).
    fn cd_with_boot_image(image: &[u8], media: u8) -> Vec<u8> {
        let mut cd: Vec<u8> = (0..CD_SECTORS)
            .flat_map(|sector| vec![sector as u8; CD_SECTOR_BYTES])
            .collect();
        let sector = |n: u64| n as usize * CD_SECTOR_BYTES;
        let record = sector(BOOT_RECORD_SECTOR);
        cd[record..record + CD_SECTOR_BYTES].fill(0);
        cd[record..record + BOOT_RECORD_ID.len()].copy_from_slice(BOOT_RECORD_ID);
        cd[record + BOOT_RECORD_CATALOG_OFFSET..record + BOOT_RECORD_CATALOG_OFFSET + 4]
            .copy_from_slice(&CATALOG_SECTOR.to_le_bytes());
        let catalog = sector(CATALOG_SECTOR as u64);
        cd[catalog..catalog + CD_SECTOR_BYTES].fill(0);
        let mut validation = [0u8; CATALOG_ENTRY_BYTES];
        validation[0] = VALIDATION_HEADER_ID;
        validation[VALIDATION_KEY_OFFSET..].copy_from_slice(&VALIDATION_KEY);
        let sum = validation.as_chunks::<2>().0.iter().fold(0u16, |sum, w| {
            sum.wrapping_add(u16::from_le_bytes([w[0], w[1]]))
        });
        validation[0x1c..0x1e].copy_from_slice(&sum.wrapping_neg().to_le_bytes());
        cd[catalog..catalog + CATALOG_ENTRY_BYTES].copy_from_slice(&validation);
        let entry = catalog + CATALOG_ENTRY_BYTES;
        cd[entry] = DEFAULT_ENTRY_BOOTABLE;
        cd[entry + 1] = media;
        cd[entry + 6..entry + 8].copy_from_slice(&4u16.to_le_bytes());
        cd[entry + 8..entry + 12].copy_from_slice(&IMAGE_SECTOR.to_le_bytes());
        let image_at = sector(IMAGE_SECTOR as u64);
        cd[image_at..image_at + image.len()].copy_from_slice(image);
        cd
    }

    fn booted(cd: Vec<u8>, disks: Vec<Disk>) -> Harness {
        let mut harness = Harness::with_devices(
            &[0xf4],
            DevConfig {
                disks,
                cdroms: vec![Disk::memory(cd)],
                ..Default::default()
            },
        );
        harness.cpu.reset_to_real_mode();
        harness.cpu.bios_install(false);
        harness.cpu.bios_boot();
        harness
    }

    fn run_to_halt(harness: &mut Harness) {
        assert_eq!(
            harness.run_delivering(100_000),
            Stop::Halted,
            "{}",
            harness.cpu.dump_regs()
        );
    }

    /// mov ax,0x0e43; int 0x10; cli; hlt: prints "C" and powers off.
    const PRINTS_C: [u8; 7] = [0xb8, 0x43, 0x0e, 0xcd, 0x10, 0xfa, 0xf4];

    #[test]
    fn a_no_emulation_image_boots_at_its_load_segment_with_the_cd_drive_in_dl() {
        let cd = cd_with_boot_image(&PRINTS_C, MEDIA_NO_EMULATION);
        let mut boot_sector = vec![0u8; 4 * SECTOR_BYTES];
        boot_sector[510..512].copy_from_slice(&BOOT_SIGNATURE);
        let mut harness = booted(cd, vec![Disk::memory(boot_sector)]);
        assert_eq!(harness.cpu.seg[SEG_CS].sel, DEFAULT_LOAD_SEGMENT);
        assert_eq!(harness.cpu.seg[SEG_CS].base, 0x7c00);
        assert_eq!(harness.cpu.rip, 0);
        assert_eq!(harness.cpu.dl(), FIRST_CDROM_DRIVE);
        assert_eq!(
            harness.cpu.peek(0x7c00 + 2048, 1),
            Some(&[0][..]),
            "four virtual sectors are one CD sector: nothing past it is loaded"
        );
        run_to_halt(&mut harness);
        let mut output = [0u8; 16];
        let length = harness
            .console
            .read(&mut output, Some(std::time::Duration::from_millis(50)));
        assert_eq!(&output[..length], b"C");
        assert_eq!(
            harness.cpu.peek_u16(BDA_DISK_COUNT).map(|w| w as u8),
            Some(1),
            "the CD is not counted among the fixed disks"
        );
    }

    #[test]
    fn a_cd_without_a_no_emulation_image_falls_back_to_the_disk() {
        const FLOPPY_EMULATION: u8 = 0x02;
        let cd = cd_with_boot_image(&PRINTS_C, FLOPPY_EMULATION);
        let mut disk = vec![0u8; 4 * SECTOR_BYTES];
        disk[510..512].copy_from_slice(&BOOT_SIGNATURE);
        let harness = booted(cd, vec![Disk::memory(disk)]);
        assert_eq!(harness.cpu.rip, 0x7c00);
        assert_eq!(harness.cpu.seg[SEG_CS].sel, 0);
        assert_eq!(harness.cpu.dl(), FIRST_FIXED_DRIVE);
    }

    #[test]
    fn a_cd_with_a_bad_catalog_checksum_is_not_booted() {
        let mut cd = cd_with_boot_image(&PRINTS_C, MEDIA_NO_EMULATION);
        cd[CATALOG_SECTOR as usize * CD_SECTOR_BYTES + 4] ^= 1;
        let harness = booted(cd, Vec::new());
        assert!(
            harness.cpu.halted,
            "nothing else to boot: no bootable device"
        );
    }

    /// The boot image reads CD sector 5 through an EDD packet at 0000:0600 into 0000:0800,
    /// then the emulation status into 0000:0700, and halts with the carry flags in BL and BH
    /// (DS is 0: the BIOS hands over with every data segment zero):
    ///   mov word ptr [0x600],16; mov word ptr [0x602],1; mov word ptr [0x604],0x800
    ///   mov word ptr [0x606],0; mov dword ptr [0x608],5; mov dword ptr [0x60c],0
    ///   mov si,0x600; mov ah,0x42; int 0x13; setc bl
    ///   mov si,0x700; mov ax,0x4b01; int 0x13; setc bh; hlt
    const READ_AND_STATUS: [u8; 64] = [
        0xc7, 0x06, 0x00, 0x06, 0x10, 0x00, 0xc7, 0x06, 0x02, 0x06, 0x01, 0x00, 0xc7, 0x06, 0x04,
        0x06, 0x00, 0x08, 0xc7, 0x06, 0x06, 0x06, 0x00, 0x00, 0x66, 0xc7, 0x06, 0x08, 0x06, 0x05,
        0x00, 0x00, 0x00, 0x66, 0xc7, 0x06, 0x0c, 0x06, 0x00, 0x00, 0x00, 0x00, 0xbe, 0x00, 0x06,
        0xb4, 0x42, 0xcd, 0x13, 0x0f, 0x92, 0xc3, 0xbe, 0x00, 0x07, 0xb8, 0x01, 0x4b, 0xcd, 0x13,
        0x0f, 0x92, 0xc7, 0xf4,
    ];

    #[test]
    fn the_boot_image_reads_2048_byte_sectors_and_its_specification_packet() {
        let mut harness = booted(
            cd_with_boot_image(&READ_AND_STATUS, MEDIA_NO_EMULATION),
            vec![],
        );
        run_to_halt(&mut harness);
        assert_eq!(harness.cpu.gpr[RBX] as u16, 0, "both calls succeed");
        let read = harness.cpu.peek(0x800, CD_SECTOR_BYTES + 1).unwrap();
        assert!(
            read[..CD_SECTOR_BYTES].iter().all(|&b| b == 5),
            "one whole CD sector"
        );
        assert_eq!(read[CD_SECTOR_BYTES], 0, "and no more");
        let packet = harness.cpu.peek(0x700, SPECIFICATION_PACKET_BYTES).unwrap();
        assert_eq!(packet[0], SPECIFICATION_PACKET_BYTES as u8);
        assert_eq!(packet[1], MEDIA_NO_EMULATION);
        assert_eq!(packet[2], FIRST_CDROM_DRIVE);
        assert_eq!(packet[4..8], IMAGE_SECTOR.to_le_bytes());
        assert_eq!(packet[0x0c..0x0e], DEFAULT_LOAD_SEGMENT.to_le_bytes());
        assert_eq!(packet[0x0e..0x10], 4u16.to_le_bytes());
    }

    /// A CHS read and an EDD write on the CD drive (DL is still E0h), the carry and status of
    /// each kept in BX and CX:
    ///   mov ax,0x0201; mov cx,1; xor dh,dh; mov bx,0x800; int 0x13; setc bl; mov bh,ah
    ///   mov si,0x600; mov word ptr [si],16; mov word ptr [si+2],1; mov ah,0x43; int 0x13
    ///   setc cl; mov ch,ah; hlt
    const CHS_READ_AND_WRITE: [u8; 40] = [
        0xb8, 0x01, 0x02, 0xb9, 0x01, 0x00, 0x30, 0xf6, 0xbb, 0x00, 0x08, 0xcd, 0x13, 0x0f, 0x92,
        0xc3, 0x88, 0xe7, 0xbe, 0x00, 0x06, 0xc7, 0x04, 0x10, 0x00, 0xc7, 0x44, 0x02, 0x01, 0x00,
        0xb4, 0x43, 0xcd, 0x13, 0x0f, 0x92, 0xc1, 0x88, 0xe5, 0xf4,
    ];

    #[test]
    fn chs_reads_and_writes_on_the_cd_fail() {
        let mut harness = booted(
            cd_with_boot_image(&CHS_READ_AND_WRITE, MEDIA_NO_EMULATION),
            vec![],
        );
        run_to_halt(&mut harness);
        let (bx, cx) = (harness.cpu.gpr[RBX] as u16, harness.cpu.gpr[RCX] as u16);
        assert_eq!(bx, u16::from_le_bytes([1, STATUS_BAD_COMMAND]), "CHS read");
        assert_eq!(
            cx,
            u16::from_le_bytes([1, STATUS_WRITE_PROTECTED]),
            "EDD write"
        );
    }

    #[test]
    fn the_extensions_are_present_on_the_cd_and_report_2048_byte_sectors() {
        let mut cd = cd_with_boot_image(&[0xf4], MEDIA_NO_EMULATION);
        cd.truncate(CD_SECTORS * CD_SECTOR_BYTES);
        let mut harness = booted(cd, vec![]);
        harness.cpu.store_u16(0x600, EDD_PARAMETERS_BYTES as u16);
        harness.cpu.set_reg16(RSI, 0x600);
        harness.cpu.set_ah(0x48);
        harness.cpu.bios_cdrom_disk(0x48, 0);
        let block = harness.cpu.peek(0x600, EDD_PARAMETERS_BYTES).unwrap();
        assert_eq!(block[16..24], (CD_SECTORS as u64).to_le_bytes());
        assert_eq!(block[24..26], (CD_SECTOR_BYTES as u16).to_le_bytes());
    }
}
