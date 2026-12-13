//! EVEX encodings the SDM's opcode tables leave out, which once ran anyway: EVEX.b (embedded
//! broadcast) with a memory operand on instructions that have no m32bcst/m64bcst operand
//! (exception types E4.nb and E4NF.nb, "#UD if EVEX.b is set with a memory operand"), and EVEX.W1
//! on instructions defined only as W0 or W0 on those defined only as W1 (the SDM's EVEX.W0/W1
//! rows; WIG ones take either, and W is part of the opcode for the rest). Also the broadcast element of vpackssdw/vpackusdw, which is
//! their m32bcst source dword although the write mask counts words.

use super::*;

const UD: Stop = Stop::Fault {
    vector: 6,
    error_code: None,
    software: false,
};
/// EVEX.W is bit 7 of the second payload byte, EVEX.b bit 4 of the third (after 0x62).
const EVEX_W: (usize, u8) = (2, 0x80);
const EVEX_B: (usize, u8) = (3, 0x10);

fn with_bit(code: &[u8], (index, bit): (usize, u8)) -> Vec<u8> {
    assert_eq!(code[0], 0x62, "not EVEX: {code:02x?}");
    let mut code = code.to_vec();
    code[index] |= bit;
    code
}

fn without_bit(code: &[u8], (index, bit): (usize, u8)) -> Vec<u8> {
    assert_eq!(code[0], 0x62, "not EVEX: {code:02x?}");
    let mut code = code.to_vec();
    code[index] &= !bit;
    code
}

#[test]
fn a_broadcast_on_an_instruction_without_a_bcst_operand_is_ud() {
    for (name, code) in NO_BROADCAST {
        // The plain memory form runs; only EVEX.b makes it #UD.
        run(code, |_| {});
        assert_eq!(
            stop_of(&with_bit(code, EVEX_B), |_| {}),
            UD,
            "{name} with EVEX.b"
        );
    }
}

#[test]
fn the_dword_and_qword_broadcasts_still_run() {
    for (name, code) in BROADCASTS {
        assert_eq!(stop_of(code, |_| {}), Stop::Halted, "{name}");
    }
}

/// vpackssdw/vpackusdw zmm0, zmm1, m32bcst: the low four words of each 128-bit lane are zmm1's
/// dwords of that lane saturated, the high four the broadcast dword saturated.
#[test]
fn vpackssdw_and_vpackusdw_broadcast_a_dword() {
    const DWORD_AT_DATA_PLUS_8: usize = 2;
    let mut rng = Rng(0x9ac5);
    let (old, first) = (rng.vector(), rng.vector());
    let mut memory = rng.vector();
    // A dword that saturates differently signed and unsigned, and one that fits both.
    memory[0] = memory[0] & !0xffff_ffff_0000_0000_ffff_ffffu128 | 0x8000_1234 | 0x0000_7abc << 64;
    let source = bytes_of(&memory);
    const K1_MASK: u64 = 0b1011_0110_0101_1100;
    for (name, code) in PACKS {
        let signed_saturation = name.starts_with("vpackssdw");
        let (length, offset, masked) = match *name {
            n if n.starts_with("vpackssdw xmm0") => (16, DWORD_AT_DATA_PLUS_8, false),
            n if n.contains("{k1}") => (32, 0, true),
            _ => (64, 0, false),
        };
        let dword = u32::from_le_bytes(source[4 * offset..4 * offset + 4].try_into().unwrap());
        let saturate = |value: u32| -> u64 {
            let value = value as i32;
            if signed_saturation {
                value.clamp(i16::MIN as i32, i16::MAX as i32) as u16 as u64
            } else {
                value.clamp(0, u16::MAX as i32) as u64
            }
        };
        let h = run(code, |h| {
            h.cpu.set_zmm(0, old);
            h.cpu.set_zmm(1, first);
            h.cpu.opmask[1] = K1_MASK;
            h.write(DATA, &source);
        });
        let want = expected(length, 2, masked.then_some((K1_MASK, false)), &old, |k| {
            let (lane, word) = (k / 8, k % 8);
            if word < 4 {
                saturate(element(&first, 4, 4 * lane + word) as u32)
            } else {
                saturate(dword)
            }
        });
        assert_eq!(h.cpu.zmm(0), want, "{name}");
    }
}

#[test]
fn evex_w1_on_an_instruction_defined_only_as_w0_is_ud() {
    for (name, code) in W0_ONLY {
        run(code, |_| {});
        assert_eq!(
            stop_of(&with_bit(code, EVEX_W), |_| {}),
            UD,
            "{name} with EVEX.W1"
        );
    }
}

#[test]
fn evex_w0_on_an_instruction_defined_only_as_w1_is_ud() {
    for (name, code) in W1_ONLY {
        run(code, |_| {});
        assert_eq!(
            stop_of(&without_bit(code, EVEX_W), |_| {}),
            UD,
            "{name} with EVEX.W0"
        );
    }
}

const NO_BROADCAST: &[(&str, &[u8])] = &[
    (
        "vpunpcklwd zmm0, zmm1, zmmword ptr [rsi]",
        &[0x62, 0xf1, 0x75, 0x48, 0x61, 0x06, 0xf4],
    ),
    (
        "vpunpckhbw ymm16, ymm1, ymmword ptr [rsi]",
        &[0x62, 0xe1, 0x75, 0x28, 0x68, 0x06, 0xf4],
    ),
    (
        "vpaddw zmm0, zmm1, zmmword ptr [rsi]",
        &[0x62, 0xf1, 0x75, 0x48, 0xfd, 0x06, 0xf4],
    ),
    (
        "vpaddb xmm16, xmm1, xmmword ptr [rsi]",
        &[0x62, 0xe1, 0x75, 0x08, 0xfc, 0x06, 0xf4],
    ),
    (
        "vpshufb zmm0, zmm1, zmmword ptr [rsi]",
        &[0x62, 0xf2, 0x75, 0x48, 0x00, 0x06, 0xf4],
    ),
    (
        "vpmaddwd zmm0, zmm1, zmmword ptr [rsi]",
        &[0x62, 0xf1, 0x75, 0x48, 0xf5, 0x06, 0xf4],
    ),
    (
        "vpmullw zmm0, zmm1, zmmword ptr [rsi]",
        &[0x62, 0xf1, 0x75, 0x48, 0xd5, 0x06, 0xf4],
    ),
    (
        "vpacksswb zmm0, zmm1, zmmword ptr [rsi]",
        &[0x62, 0xf1, 0x75, 0x48, 0x63, 0x06, 0xf4],
    ),
    (
        "vpalignr zmm0, zmm1, zmmword ptr [rsi], 3",
        &[0x62, 0xf3, 0x75, 0x48, 0x0f, 0x06, 0x03, 0xf4],
    ),
    (
        "vpabsw zmm0, zmmword ptr [rsi]",
        &[0x62, 0xf2, 0x7d, 0x48, 0x1d, 0x06, 0xf4],
    ),
    (
        "vpshufhw zmm0, zmmword ptr [rsi], 0x1b",
        &[0x62, 0xf1, 0x7e, 0x48, 0x70, 0x06, 0x1b, 0xf4],
    ),
    (
        "vmovsldup zmm0, zmmword ptr [rsi]",
        &[0x62, 0xf1, 0x7e, 0x48, 0x12, 0x06, 0xf4],
    ),
    (
        "vmovshdup zmm0, zmmword ptr [rsi]",
        &[0x62, 0xf1, 0x7e, 0x48, 0x16, 0x06, 0xf4],
    ),
    (
        "vpsadbw zmm0, zmm1, zmmword ptr [rsi]",
        &[0x62, 0xf1, 0x75, 0x48, 0xf6, 0x06, 0xf4],
    ),
    (
        "vpsllvw zmm0, zmm1, zmmword ptr [rsi]",
        &[0x62, 0xf2, 0xf5, 0x48, 0x12, 0x06, 0xf4],
    ),
    (
        "vpsrlvw ymm0, ymm1, ymmword ptr [rsi]",
        &[0x62, 0xf2, 0xf5, 0x28, 0x10, 0x06, 0xf4],
    ),
    (
        "vpsravw xmm0, xmm1, xmmword ptr [rsi]",
        &[0x62, 0xf2, 0xf5, 0x08, 0x11, 0x06, 0xf4],
    ),
    (
        "vpopcntw zmm0, zmmword ptr [rsi]",
        &[0x62, 0xf2, 0xfd, 0x48, 0x54, 0x06, 0xf4],
    ),
    (
        "vpopcntb zmm0, zmmword ptr [rsi]",
        &[0x62, 0xf2, 0x7d, 0x48, 0x54, 0x06, 0xf4],
    ),
    (
        "vpcmpeqw k1, zmm1, zmmword ptr [rsi]",
        &[0x62, 0xf1, 0x75, 0x48, 0x75, 0x0e, 0xf4],
    ),
    (
        "vpcmpgtb k1, zmm1, zmmword ptr [rsi]",
        &[0x62, 0xf1, 0x75, 0x48, 0x64, 0x0e, 0xf4],
    ),
    (
        "vpcmpuw k1, zmm1, zmmword ptr [rsi], 2",
        &[0x62, 0xf3, 0xf5, 0x48, 0x3e, 0x0e, 0x02, 0xf4],
    ),
    (
        "vptestmb k1, zmm1, zmmword ptr [rsi]",
        &[0x62, 0xf2, 0x75, 0x48, 0x26, 0x0e, 0xf4],
    ),
];

const BROADCASTS: &[(&str, &[u8])] = &[
    (
        "vpunpckldq zmm0, zmm1, dword ptr [rsi]{1to16}",
        &[0x62, 0xf1, 0x75, 0x58, 0x62, 0x06, 0xf4],
    ),
    (
        "vpunpckhqdq zmm0, zmm1, qword ptr [rsi]{1to8}",
        &[0x62, 0xf1, 0xf5, 0x58, 0x6d, 0x06, 0xf4],
    ),
    (
        "vpaddd zmm0, zmm1, dword ptr [rsi]{1to16}",
        &[0x62, 0xf1, 0x75, 0x58, 0xfe, 0x06, 0xf4],
    ),
    (
        "vpsllvd zmm0, zmm1, dword ptr [rsi]{1to16}",
        &[0x62, 0xf2, 0x75, 0x58, 0x47, 0x06, 0xf4],
    ),
    (
        "vpcmpeqd k1, zmm1, dword ptr [rsi]{1to16}",
        &[0x62, 0xf1, 0x75, 0x58, 0x76, 0x0e, 0xf4],
    ),
    (
        "vpshufd zmm0, dword ptr [rsi]{1to16}, 0x1b",
        &[0x62, 0xf1, 0x7d, 0x58, 0x70, 0x06, 0x1b, 0xf4],
    ),
    (
        "vandps zmm0, zmm1, dword ptr [rsi]{1to16}",
        &[0x62, 0xf1, 0x74, 0x58, 0x54, 0x06, 0xf4],
    ),
];

const PACKS: &[(&str, &[u8])] = &[
    (
        "vpackssdw zmm0, zmm1, dword ptr [rsi]{1to16}",
        &[0x62, 0xf1, 0x75, 0x58, 0x6b, 0x06, 0xf4],
    ),
    (
        "vpackusdw zmm0, zmm1, dword ptr [rsi]{1to16}",
        &[0x62, 0xf2, 0x75, 0x58, 0x2b, 0x06, 0xf4],
    ),
    (
        "vpackssdw xmm0, xmm1, dword ptr [rsi+8]{1to4}",
        &[0x62, 0xf1, 0x75, 0x18, 0x6b, 0x46, 0x02, 0xf4],
    ),
    (
        "vpackusdw ymm0 {k1}, ymm1, dword ptr [rsi]{1to8}",
        &[0x62, 0xf2, 0x75, 0x39, 0x2b, 0x06, 0xf4],
    ),
];

const W0_ONLY: &[(&str, &[u8])] = &[
    (
        "vpcmpeqd k1, zmm1, zmm2",
        &[0x62, 0xf1, 0x75, 0x48, 0x76, 0xca, 0xf4],
    ),
    (
        "vpcmpgtd k1, ymm1, ymmword ptr [rsi]",
        &[0x62, 0xf1, 0x75, 0x28, 0x66, 0x0e, 0xf4],
    ),
    (
        "vpmovzxdq zmm0, ymm1",
        &[0x62, 0xf2, 0x7d, 0x48, 0x35, 0xc1, 0xf4],
    ),
    (
        "vpmovsxdq xmm16, qword ptr [rsi]",
        &[0x62, 0xe2, 0x7d, 0x08, 0x25, 0x06, 0xf4],
    ),
    (
        "vpackssdw zmm0, zmm1, zmm2",
        &[0x62, 0xf1, 0x75, 0x48, 0x6b, 0xc2, 0xf4],
    ),
    (
        "vpackusdw ymm16, ymm1, ymmword ptr [rsi]",
        &[0x62, 0xe2, 0x75, 0x28, 0x2b, 0x06, 0xf4],
    ),
    (
        "vpunpckldq zmm0, zmm1, zmm2",
        &[0x62, 0xf1, 0x75, 0x48, 0x62, 0xc2, 0xf4],
    ),
    (
        "vpunpckhdq ymm16, ymm1, ymmword ptr [rsi]",
        &[0x62, 0xe1, 0x75, 0x28, 0x6a, 0x06, 0xf4],
    ),
    (
        "vpaddd xmm16, xmm1, xmm2",
        &[0x62, 0xe1, 0x75, 0x08, 0xfe, 0xc2, 0xf4],
    ),
    (
        "vpsubd zmm0, zmm1, zmmword ptr [rsi]",
        &[0x62, 0xf1, 0x75, 0x48, 0xfa, 0x06, 0xf4],
    ),
    (
        "vpshufd zmm0, zmm1, 0x1b",
        &[0x62, 0xf1, 0x7d, 0x48, 0x70, 0xc1, 0x1b, 0xf4],
    ),
    (
        "vpshufd xmm0 {k1}, xmmword ptr [rsi], 0xb1",
        &[0x62, 0xf1, 0x7d, 0x09, 0x70, 0x06, 0xb1, 0xf4],
    ),
    (
        "vpabsd ymm16, ymm1",
        &[0x62, 0xe2, 0x7d, 0x28, 0x1e, 0xc1, 0xf4],
    ),
    (
        "vpsrld zmm0, zmm1, xmm2",
        &[0x62, 0xf1, 0x75, 0x48, 0xd2, 0xc2, 0xf4],
    ),
    (
        "vpslld xmm16, xmm1, xmmword ptr [rsi]",
        &[0x62, 0xe1, 0x75, 0x08, 0xf2, 0x06, 0xf4],
    ),
    (
        "vaddps zmm0, zmm1, zmm2",
        &[0x62, 0xf1, 0x74, 0x48, 0x58, 0xc2, 0xf4],
    ),
    (
        "vmulss xmm16, xmm1, dword ptr [rsi]",
        &[0x62, 0xe1, 0x76, 0x08, 0x59, 0x06, 0xf4],
    ),
    (
        "vsqrtps ymm16, ymmword ptr [rsi]",
        &[0x62, 0xe1, 0x7c, 0x28, 0x51, 0x06, 0xf4],
    ),
    (
        "vmaxss xmm16, xmm1, xmm2",
        &[0x62, 0xe1, 0x76, 0x08, 0x5f, 0xc2, 0xf4],
    ),
    (
        "vandps zmm0, zmm1, zmmword ptr [rsi]",
        &[0x62, 0xf1, 0x74, 0x48, 0x54, 0x06, 0xf4],
    ),
    (
        "vunpcklps ymm16, ymm1, ymm2",
        &[0x62, 0xe1, 0x74, 0x28, 0x14, 0xc2, 0xf4],
    ),
    (
        "vshufps zmm0, zmm1, zmm2, 0x4e",
        &[0x62, 0xf1, 0x74, 0x48, 0xc6, 0xc2, 0x4e, 0xf4],
    ),
    (
        "vmovsldup zmm0, zmmword ptr [rsi]",
        &[0x62, 0xf1, 0x7e, 0x48, 0x12, 0x06, 0xf4],
    ),
    (
        "vmovshdup xmm16, xmm1",
        &[0x62, 0xe1, 0x7e, 0x08, 0x16, 0xc1, 0xf4],
    ),
];

const W1_ONLY: &[(&str, &[u8])] = &[
    (
        "vpunpcklqdq zmm0, zmm1, zmm2",
        &[0x62, 0xf1, 0xf5, 0x48, 0x6c, 0xc2, 0xf4],
    ),
    (
        "vpunpckhqdq ymm16, ymm1, ymmword ptr [rsi]",
        &[0x62, 0xe1, 0xf5, 0x28, 0x6d, 0x06, 0xf4],
    ),
    (
        "vpaddq xmm16, xmm1, xmm2",
        &[0x62, 0xe1, 0xf5, 0x08, 0xd4, 0xc2, 0xf4],
    ),
    (
        "vpsubq zmm0, zmm1, zmmword ptr [rsi]",
        &[0x62, 0xf1, 0xf5, 0x48, 0xfb, 0x06, 0xf4],
    ),
    (
        "vpmuludq zmm0, zmm1, zmm2",
        &[0x62, 0xf1, 0xf5, 0x48, 0xf4, 0xc2, 0xf4],
    ),
    (
        "vpmuludq xmm0 {k1} {z}, xmm1, xmmword ptr [rsi]",
        &[0x62, 0xf1, 0xf5, 0x89, 0xf4, 0x06, 0xf4],
    ),
    (
        "vpmuldq ymm16, ymm1, ymmword ptr [rsi]",
        &[0x62, 0xe2, 0xf5, 0x28, 0x28, 0x06, 0xf4],
    ),
    (
        "vpsrlq zmm0, zmm1, xmm2",
        &[0x62, 0xf1, 0xf5, 0x48, 0xd3, 0xc2, 0xf4],
    ),
    (
        "vpsllq xmm16, xmm1, xmmword ptr [rsi]",
        &[0x62, 0xe1, 0xf5, 0x08, 0xf3, 0x06, 0xf4],
    ),
    (
        "vsubpd zmm0, zmm1, zmmword ptr [rsi]",
        &[0x62, 0xf1, 0xf5, 0x48, 0x5c, 0x06, 0xf4],
    ),
    (
        "vdivsd xmm16, xmm1, xmm2",
        &[0x62, 0xe1, 0xf7, 0x08, 0x5e, 0xc2, 0xf4],
    ),
    (
        "vsqrtsd xmm16, xmm1, qword ptr [rsi]",
        &[0x62, 0xe1, 0xf7, 0x08, 0x51, 0x06, 0xf4],
    ),
    (
        "vminpd ymm16, ymm1, ymm2",
        &[0x62, 0xe1, 0xf5, 0x28, 0x5d, 0xc2, 0xf4],
    ),
    (
        "vxorpd zmm0, zmm1, zmm2",
        &[0x62, 0xf1, 0xf5, 0x48, 0x57, 0xc2, 0xf4],
    ),
    (
        "vunpckhpd ymm16, ymm1, ymmword ptr [rsi]",
        &[0x62, 0xe1, 0xf5, 0x28, 0x15, 0x06, 0xf4],
    ),
    (
        "vshufpd zmm0, zmm1, zmmword ptr [rsi], 0x55",
        &[0x62, 0xf1, 0xf5, 0x48, 0xc6, 0x06, 0x55, 0xf4],
    ),
    (
        "vmovddup zmm0, zmm1",
        &[0x62, 0xf1, 0xff, 0x48, 0x12, 0xc1, 0xf4],
    ),
];
