/* The image the library loads at FIRMWARE_BASE (crates/uemulator/src/boot/uefi.rs): a flat
   binary whose first 24 bytes are the header the loader checks. The zero-initialised data is
   not in the file; the header's footprint tells the library to reserve it. */
ENTRY(_start)

SECTIONS
{
    . = 0x100000;
    __image_start = .;

    .header : {
        BYTE(0x55) BYTE(0x45) BYTE(0x4d) BYTE(0x55) BYTE(0x46) BYTE(0x57) BYTE(0x36) BYTE(0x34)
        LONG(1)
        LONG(_start - __image_start)
        QUAD(__image_end - __image_start)
    }
    .text : ALIGN(16) { *(.text._start) *(.text .text.*) }
    .rodata : ALIGN(16) { *(.rodata .rodata.*) }
    /* Every absolute address in the image, for SetVirtualAddressMap to move (relocate.rs). The
       dynamic linking sections are only here because a PIE link makes them. */
    .rela.dyn : ALIGN(8) { __rela_start = .; *(.rela.dyn .rela.*) __rela_end = .; }
    .dynamic : ALIGN(8) { *(.dynamic) }
    .dynsym : ALIGN(8) { *(.dynsym) }
    .dynstr : { *(.dynstr) }
    .hash : ALIGN(8) { *(.hash) }
    .gnu.hash : ALIGN(8) { *(.gnu.hash) }
    /* Rust's default relocation model reaches other symbols through the GOT; with a static link
       its entries are plain addresses, filled in by the linker. */
    /* Everything above is never written once the image is loaded, everything from here on may
       be: the memory attributes table (memory_attributes.rs) has the OS map the first part
       read-only and the rest non-executable, so the boundary must be a page boundary. */
    .data : ALIGN(4096) {
        __data_start = .;
        *(.data .data.*) *(.got .got.*)
    }
    .bss : ALIGN(4096) {
        __bss_start = .;
        *(.bss .bss.*) *(COMMON)
        . = ALIGN(4096);
    }
    __image_end = .;

    /DISCARD/ : { *(.comment) *(.eh_frame*) *(.note*) }
}
