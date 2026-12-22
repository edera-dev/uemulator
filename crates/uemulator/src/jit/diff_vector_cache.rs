//! The backends' vector register caches (`VectorCache` in `emit.rs` and `emit_x64.rs`, and the
//! wasm one) across whole sequences of instructions, which the one-instruction tables cannot
//! see: random runs of lane-engine and floating-point forms mixed with the moves, shifts,
//! shuffles and scalar forms that write a lane with general registers or zero upper lanes
//! (movd, movq, the partial moves, pinsrw, cvtsi2sd, vzeroupper, VEX scalar forms), the forms
//! with classifiers of their own (movmskps, pinsr/pextr in every encoding, insertps,
//! extractps, pmovzx/sx, variable shifts, vpternlog, compares into an opmask, broadcasts), loads
//! and stores of the vector registers through memory, general-register instructions, interpreted
//! ones whose call clobbers the cache, and operands that send some instructions to the
//! interpreter mid-block (a slow path, which must reload the cache). Every sequence must leave
//! the JIT's state equal to the interpreter's.
use super::diff_evex::warmed;
use super::diff_float::{Operands, fill};
use super::diff_tests::{HOT_RAM, Rng, difference_in, run_serialized};

const SEQUENCES: u64 = 400;
const LONGEST: u64 = 40;
const MXCSR_RESET: u32 = 0x1f80;
const MXCSR_PRECISION_STICKY: u32 = 0x1fa0;
const HLT: u8 = 0xf4;
/// ModRM: a register operand, and [rbx + disp8].
const MODRM_REGISTER: u8 = 0xc0;
const MODRM_RBX_DISP8: u8 = 0x43;
const REX: u8 = 0x40;
const REX_R: u8 = 1 << 2;
const REX_B: u8 = 1;
const VEX_TWO_BYTE: u8 = 0xc5;

/// A legacy SSE instruction `prefix 0F opcode /r [imm8]` between vector registers (or a
/// general register as `rm` for the conversions and inserts) or with [rbx + disp].
fn legacy(prefix: Option<u8>, opcode: &[u8], reg: u8, rm: Rm, imm: Option<u8>) -> Vec<u8> {
    let mut bytes: Vec<u8> = prefix.into_iter().collect();
    let rm_number = match rm {
        Rm::Register(number) => number,
        Rm::Memory(_) => 0,
    };
    if reg >= 8 || rm_number >= 8 {
        bytes.push(REX | ((reg >> 3) * REX_R) | ((rm_number >> 3) * REX_B));
    }
    bytes.push(0x0f);
    bytes.extend_from_slice(opcode);
    match rm {
        Rm::Register(number) => bytes.push(MODRM_REGISTER | (reg & 7) << 3 | number & 7),
        Rm::Memory(displacement) => {
            bytes.push(MODRM_RBX_DISP8 | (reg & 7) << 3);
            bytes.push(displacement);
        }
    }
    bytes.extend(imm);
    bytes
}

/// A two-byte VEX instruction between registers (`rm` below 8): `pp` 0 none, 1 66, 2 F3, 3 F2.
fn vex(pp: u8, long: bool, opcode: u8, reg: u8, vvvv: u8, rm: u8) -> Vec<u8> {
    let inverted_r = u8::from(reg < 8) << 7;
    let byte = inverted_r | (!vvvv & 0xf) << 3 | u8::from(long) << 2 | pp;
    vec![
        VEX_TWO_BYTE,
        byte,
        opcode,
        MODRM_REGISTER | (reg & 7) << 3 | rm & 7,
    ]
}

/// The parts of an EVEX instruction `evex` encodes: registers 0-15 only, so EVEX.R', X and V'
/// stay clear (their inverted bits set).
#[derive(Clone, Copy)]
struct Evex {
    /// 1, 2, 3: the 0F, 0F38 and 0F3A maps.
    map: u8,
    /// 0 none, 1 66, 2 F3, 3 F2.
    pp: u8,
    wide: bool,
    /// 0, 1, 2: 128, 256 or 512 bits.
    length: u8,
    opcode: u8,
    reg: u8,
    vvvv: u8,
    /// A memory operand's disp8 is the compressed one, scaled by the instruction's N.
    rm: Rm,
    mask: u8,
    zeroing: bool,
    broadcast: bool,
    imm: Option<u8>,
}

fn evex(e: Evex) -> Vec<u8> {
    const EVEX: u8 = 0x62;
    const INVERTED_X: u8 = 1 << 6;
    const INVERTED_R_PRIME: u8 = 1 << 4;
    const PAYLOAD_1_FIXED: u8 = 1 << 2;
    const INVERTED_V_PRIME: u8 = 1 << 3;
    let rm_number = match e.rm {
        Rm::Register(number) => number,
        Rm::Memory(_) => 0,
    };
    let payload_0 = u8::from(e.reg < 8) << 7
        | INVERTED_X
        | u8::from(rm_number < 8) << 5
        | INVERTED_R_PRIME
        | e.map;
    let payload_1 = u8::from(e.wide) << 7 | (!e.vvvv & 0xf) << 3 | PAYLOAD_1_FIXED | e.pp;
    let payload_2 = u8::from(e.zeroing) << 7
        | e.length << 5
        | u8::from(e.broadcast) << 4
        | INVERTED_V_PRIME
        | e.mask;
    let mut bytes = vec![EVEX, payload_0, payload_1, payload_2, e.opcode];
    match e.rm {
        Rm::Register(number) => bytes.push(MODRM_REGISTER | (e.reg & 7) << 3 | number & 7),
        Rm::Memory(displacement) => {
            bytes.push(MODRM_RBX_DISP8 | (e.reg & 7) << 3);
            bytes.push(displacement);
        }
    }
    bytes.extend(e.imm);
    bytes
}

/// A random EVEX instruction's operands: registers below 16, a write mask (with zeroing now
/// and then) or none, and a register or a memory operand whose compressed disp8 stays inside
/// the operand memory for an N of up to 64.
fn evex_operands(rng: &mut Rng, map: u8, wide: bool, length: u8, opcode: u8) -> Evex {
    let mask = if rng.below(2) == 0 {
        0
    } else {
        1 + rng.below(7) as u8
    };
    Evex {
        map,
        pp: 1,
        wide,
        length,
        opcode,
        reg: rng.below(16) as u8,
        vvvv: rng.below(16) as u8,
        rm: if rng.below(3) == 0 {
            Rm::Memory(rng.below(5) as u8)
        } else {
            Rm::Register(rng.below(16) as u8)
        },
        mask,
        zeroing: mask != 0 && rng.below(2) == 0,
        broadcast: false,
        imm: None,
    }
}

#[derive(Clone, Copy)]
enum Rm {
    Register(u8),
    Memory(u8),
}

fn instruction(rng: &mut Rng) -> Vec<u8> {
    let reg = rng.below(16) as u8;
    let other = rng.below(16) as u8;
    let low = rng.below(8) as u8;
    let register = Rm::Register(other);
    // 16-byte aligned operands inside the memory `fill` writes.
    let memory = Rm::Memory(16 * rng.below(15) as u8);
    let either = if rng.below(4) == 0 { memory } else { register };
    if rng.below(4) == 0 {
        return lane_form(rng);
    }
    match rng.below(75) {
        // the lane engine
        0 => legacy(Some(0x66), &[0xfe], reg, either, None), // paddd
        1 => legacy(Some(0x66), &[0xef], reg, either, None), // pxor
        2 => legacy(Some(0x66), &[0x70], reg, register, Some(rng.next() as u8)), // pshufd
        3 => legacy(Some(0x66), &[0x60], reg, either, None), // punpcklbw
        4 => legacy(Some(0x66), &[0xee], reg, register, None), // pmaxsw
        5 => legacy(Some(0x66), &[0x6f], reg, either, None), // movdqa load
        6 => legacy(None, &[0x28], reg, register, None),     // movaps
        7 => legacy(Some(0x66), &[0x72], 2, Rm::Register(reg), Some(3)), // psrld reg, 3
        8 => legacy(Some(0x66), &[0xd7], low, Rm::Register(reg), None), // pmovmskb
        // floating point
        9 => legacy(None, &[0x58], reg, either, None), // addps
        10 => legacy(Some(0x66), &[0x59], reg, register, None), // mulpd
        11 => legacy(Some(0xf3), &[0x5c], reg, register, None), // subss
        12 => legacy(Some(0xf2), &[0x5f], reg, register, None), // maxsd
        13 => legacy(None, &[0x51], reg, register, None), // sqrtps
        14 => legacy(None, &[0xc2], reg, register, Some(rng.below(8) as u8)), // cmpps
        15 => legacy(None, &[0x5b], reg, register, None), // cvtdq2ps
        16 => legacy(None, &[0x5a], reg, register, None), // cvtps2pd
        17 => legacy(Some(0xf3), &[0x5b], reg, register, None), // cvttps2dq
        // vector forms compiled without the cache
        18 => legacy(Some(0x66), &[0x6e], reg, Rm::Register(low), None), // movd xmm, r32
        19 => legacy(
            Some(0x66),
            &[0xc4],
            reg,
            Rm::Register(low),
            Some(rng.below(8) as u8),
        ), // pinsrw
        20 => legacy(Some(0xf2), &[0x2a], reg, Rm::Register(low), None), // cvtsi2sd
        21 => vec![VEX_TWO_BYTE, 0xf8, 0x77],                            // vzeroupper
        // AVX
        22 => vex(1, true, 0xfe, low, rng.below(16) as u8, rng.below(8) as u8), // vpaddd ymm
        23 => vex(0, true, 0x58, low, rng.below(16) as u8, rng.below(8) as u8), // vaddps ymm
        24 => vex(1, false, 0xef, low, rng.below(16) as u8, rng.below(8) as u8), // vpxor xmm
        // stores of vector registers, and general registers
        25 => legacy(Some(0x66), &[0x7f], reg, memory, None), // movdqa [rbx+d], xmm
        26 => vec![0x01, 0xc8],                               // add eax, ecx
        27 => vec![0x0f, 0xaf, 0xc1],                         // imul eax, ecx
        28 => vec![0x89, 0x43, 16 * rng.below(15) as u8],     // mov [rbx+d], eax
        30 => legacy(
            Some(0x66),
            &[0x73],
            3,
            Rm::Register(reg),
            Some(rng.below(20) as u8),
        ), // psrldq
        31 => legacy(Some(0x66), &[0x38, 0x00], reg, either, None), // pshufb
        32 => legacy(
            Some(0x66),
            &[0x3a, 0x0f],
            reg,
            register,
            Some(rng.below(40) as u8),
        ), // palignr
        33 => legacy(
            Some(0x66),
            &[0x73],
            6,
            Rm::Register(reg),
            Some(rng.below(70) as u8),
        ), // psllq
        34 => legacy(Some(0xf3), &[0x5a], reg, register, None), // cvtss2sd
        35 => legacy(Some(0x66), &[0x2e], reg, register, None), // ucomisd
        36 => legacy(Some(0xf2), &[0x2c], low, register, None), // cvttsd2si
        37 => legacy(Some(0x66), &[0x7e], low, Rm::Register(reg), None), // movd r32, xmm
        38 => legacy(Some(0x66), &[0xd6], reg, register, None), // movq xmm, xmm
        39 => legacy(
            Some(0x66),
            &[0x13],
            reg,
            Rm::Memory(16 * rng.below(15) as u8),
            None,
        ), // movlpd store
        40 => legacy(
            Some(0x66),
            &[0x16],
            reg,
            Rm::Memory(16 * rng.below(15) as u8),
            None,
        ), // movhpd load
        41 => legacy(Some(0xf3), &[0x7e], reg, either, None), // movq xmm, xmm/m64
        42 => vec![VEX_TWO_BYTE, 0xfc, 0x77],                 // vzeroall
        43 => legacy(Some(0xf3), &[0x10], reg, register, None), // movss xmm, xmm
        44 => legacy(Some(0xf2), &[0x10], reg, memory, None), // movsd xmm, m64
        45 => legacy(Some(0x66), &[0xd6], reg, memory, None), // movq m64, xmm
        46 => legacy(Some(0x66), &[0x7e], reg, memory, None), // movd m32, xmm
        47 => legacy(Some(0x66), &[0x6e], reg, memory, None), // movd xmm, m32
        48 => legacy(Some(0xf2), &[0x5a], reg, register, None), // cvtsd2ss
        49 => legacy(Some(0xf3), &[0x2a], reg, Rm::Register(low), None), // cvtsi2ss xmm, r32
        50 => legacy(Some(0x66), &[0x70], reg, memory, Some(rng.next() as u8)), // pshufd m128
        51 => legacy(
            Some(0x66),
            &[0x71],
            2,
            Rm::Register(reg),
            Some(rng.below(20) as u8),
        ), // psrlw
        52 => vex(2, false, 0x5a, low, rng.below(16) as u8, rng.below(8) as u8), // vcvtss2sd
        54 => legacy(Some(0xf3), &[0x11], reg, register, None), // movss xmm, xmm (store form)
        53 => legacy(None, &[0x2f], reg, register, None),     // comiss
        // forms with classifiers of their own (`vector::float_move_mask_form` and the rest)
        56 => legacy(None, &[0x50], low, Rm::Register(reg), None), // movmskps r32, xmm
        57 => {
            let target = if rng.below(2) == 0 {
                Rm::Register(low)
            } else {
                memory
            };
            legacy(
                Some(0x66),
                &[0x3a, 0x16],
                reg,
                target,
                Some(rng.below(8) as u8),
            )
        } // pextrd r/m32, xmm
        58 => legacy(
            Some(0x66),
            &[0x3a, 0x20],
            reg,
            if rng.below(2) == 0 {
                Rm::Register(low)
            } else {
                memory
            },
            Some(rng.below(32) as u8),
        ), // pinsrb xmm, r32/m8
        59 => legacy(Some(0x66), &[0xc5], low, register, Some(rng.below(8) as u8)), // pextrw
        60 => legacy(Some(0x66), &[0x38, 0x30], reg, either, None), // pmovzxbw
        61 => legacy(Some(0x66), &[0x38, 0x23], reg, either, None), // pmovsxwd
        62 => evex(evex_operands(rng, 2, false, 2, 0x47)),         // vpsllvd zmm
        63 => evex(evex_operands(rng, 2, true, 1, 0x46)),          // vpsravq ymm
        64 => {
            let length = rng.below(3) as u8;
            let wide = rng.below(2) == 0;
            evex(Evex {
                imm: Some(rng.next() as u8),
                ..evex_operands(rng, 3, wide, length, 0x25)
            })
        } // vpternlogd/q
        65 => evex(Evex {
            reg: low,
            zeroing: false,
            imm: Some(rng.below(8) as u8),
            ..evex_operands(rng, 3, false, 2, 0x1e)
        }), // vpcmpud k, zmm, zmm/m512
        66 => evex(Evex {
            pp: 0,
            reg: low,
            zeroing: false,
            imm: Some(rng.below(32) as u8),
            ..evex_operands(rng, 1, false, 2, 0xc2)
        }), // vcmpps k, zmm, zmm/m512
        67 => evex(Evex {
            rm: Rm::Memory(rng.below(64) as u8),
            broadcast: true,
            ..evex_operands(rng, 1, false, 2, 0xfe)
        }), // vpaddd zmm, zmm, m32bcst
        68 => evex(Evex {
            vvvv: 0,
            ..evex_operands(rng, 2, false, 2, 0x21)
        }), // vpmovsxbd zmm, xmm/m128
        69 => legacy(
            Some(0x66),
            &[0x3a, 0x14],
            reg,
            memory,
            Some(rng.below(16) as u8),
        ), // pextrb m8
        70 => legacy(
            Some(0x66),
            &[0x3a, 0x21],
            reg,
            either,
            Some(rng.next() as u8),
        ), // insertps xmm, xmm/m32
        71 => legacy(
            Some(0x66),
            &[0x3a, 0x17],
            reg,
            if rng.below(2) == 0 {
                Rm::Register(low)
            } else {
                memory
            },
            Some(rng.below(8) as u8),
        ), // extractps r/m32, xmm
        72 => {
            let wide = rng.below(2) == 0;
            evex(Evex {
                rm: if rng.below(2) == 0 {
                    Rm::Register(low)
                } else {
                    Rm::Memory(rng.below(16) as u8)
                },
                mask: 0,
                zeroing: false,
                imm: Some(rng.below(4) as u8),
                ..evex_operands(rng, 3, wide, 0, 0x22)
            })
        } // vpinsrd/q xmm, xmm, r/m32/64
        73 => evex(Evex {
            rm: if rng.below(3) == 0 {
                Rm::Memory(rng.below(32) as u8)
            } else {
                Rm::Register(rng.below(16) as u8)
            },
            mask: 0,
            zeroing: false,
            imm: Some(rng.next() as u8),
            ..evex_operands(rng, 3, false, 0, 0x21)
        }), // vinsertps xmm, xmm, xmm/m32
        74 => {
            let wide = rng.below(2) == 0;
            evex(Evex {
                vvvv: 0,
                rm: if rng.below(2) == 0 {
                    Rm::Register(low)
                } else {
                    Rm::Memory(rng.below(16) as u8)
                },
                mask: 0,
                zeroing: false,
                imm: Some(rng.below(4) as u8),
                ..evex_operands(rng, 3, wide, 0, 0x16)
            })
        } // vpextrd/q r/m32/64, xmm
        // general-register instructions the interpreter runs, whose call clobbers the cache
        29 if rng.below(2) == 0 => vec![0x0f, 0xa2], // cpuid
        29 => vec![0xd9, 0xe8],                      // fld1
        _ => legacy(
            Some(0xf3),
            &[0x6f],
            reg,
            Rm::Memory(1 + 16 * rng.below(14) as u8),
            None,
        ), // movdqu, unaligned
    }
}

/// A random integer, shuffle or move instruction of the lane engine, with any registers equal:
/// the destination is computed in place, so the order operands are read in matters.
fn lane_form(rng: &mut Rng) -> Vec<u8> {
    /// 66 0F opcodes with two vector operands and no immediate: unpacks, packs and arithmetic.
    const TWO_OPERANDS: &[u8] = &[
        0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x6b, 0x6c, 0x6d, 0x74,
        0x75, 0x76, 0xd4, 0xd5, 0xd8, 0xd9, 0xda, 0xdb, 0xdc, 0xdd, 0xde, 0xdf, 0xe0, 0xe3, 0xe4,
        0xe5, 0xe8, 0xe9, 0xea, 0xeb, 0xec, 0xed, 0xee, 0xef, 0xf4, 0xf5, 0xf8, 0xf9, 0xfa, 0xfb,
        0xfc, 0xfd, 0xfe, 0x14, 0x15, 0x54, 0x55, 0x56, 0x57,
    ];
    /// The same in map 0F38: pshufb, pmuldq, the minima, maxima, pmulld, packusdw, AES rounds.
    const TWO_OPERANDS_0F38: &[u8] = &[
        0x00, 0x28, 0x29, 0x2b, 0x38, 0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0x3e, 0x3f, 0x40, 0xdc, 0xdd,
        0xde, 0xdf,
    ];
    let reg = rng.below(16) as u8;
    let register = Rm::Register(rng.below(16) as u8);
    let either = if rng.below(4) == 0 {
        Rm::Memory(16 * rng.below(15) as u8)
    } else {
        register
    };
    let general = rng.below(3) as u8;
    let length = rng.below(3) as u8;
    let imm = Some(rng.next() as u8);
    let vvvv = rng.below(16) as u8;
    let low = rng.below(8) as u8;
    match rng.below(18) {
        0 | 1 => legacy(Some(0x66), &[*rng.pick(TWO_OPERANDS)], reg, either, None),
        2 => legacy(
            Some(0x66),
            &[0x38, *rng.pick(TWO_OPERANDS_0F38)],
            reg,
            either,
            None,
        ),
        3 => legacy(None, &[0xc6], reg, either, imm), // shufps
        4 => legacy(Some(0x66), &[0xc6], reg, either, imm), // shufpd
        5 => {
            let prefix = *rng.pick(&[0xf2, 0xf3, 0x66]);
            legacy(Some(prefix), &[0x70], reg, either, imm) // pshuflw, pshufhw, pshufd
        }
        6 => legacy(None, &[*rng.pick(&[0x12, 0x16])], reg, register, None), // movhlps, movlhps
        7 => legacy(
            Some(0x66),
            &[0x3a, 0x44],
            reg,
            either,
            Some(0x11 & rng.next() as u8),
        ),
        8 | 9 => vex(
            1,
            rng.below(2) == 0,
            *rng.pick(TWO_OPERANDS),
            reg,
            vvvv,
            low,
        ),
        10 => vex(1, true, 0xd7, general, 0, low), // vpmovmskb r32, ymm
        11 => vex(rng.below(2) as u8, true, 0x50, general, 0, low), // vmovmskps/pd r32, ymm
        12 => {
            let opcode = *rng.pick(&[0xfc, 0xfd, 0xf8, 0xd5, 0x60, 0x69, 0x63, 0x00]);
            let map = if opcode == 0 { 2 } else { 1 };
            evex(evex_operands(rng, map, false, length, opcode)) // bytes and words, masked
        }
        13 => evex(Evex {
            vvvv: 0,
            imm,
            ..evex_operands(rng, 1, false, length, 0x70)
        }), // vpshufd
        14 => evex(Evex {
            vvvv: 0,
            imm,
            ..evex_operands(rng, 3, true, 1 + length % 2, 0x00)
        }), // vpermq by an immediate
        15 => {
            let wide = rng.below(2) == 0;
            evex(Evex {
                imm,
                ..evex_operands(rng, 3, wide, 1 + length % 2, 0x43)
            }) // vshufi32x4, vshufi64x2
        }
        16 => {
            let wide = rng.below(2) == 0;
            evex(Evex {
                vvvv: 0,
                pp: *rng.pick(&[1, 2, 3]),
                ..evex_operands(rng, 1, wide, length, 0x6f)
            }) // vmovdqa32/64, vmovdqu8/16/32/64 loads
        }
        _ => evex(Evex {
            reg: 1 + rng.below(7) as u8,
            zeroing: false,
            imm: Some(rng.below(8) as u8),
            ..evex_operands(rng, 3, false, length, 0x3e + low % 2)
        }), // vpcmpub, vpcmpb
    }
}

/// Random instruction sequences agree with the interpreter on every register and the operand
/// memory, under MXCSR values that keep the float forms inline and ones that send them to the
/// interpreter.
#[test]
fn vector_sequences_match_the_interpreter() {
    for sequence in 0..SEQUENCES {
        let mut rng = Rng(0xcac4_e000_0000_0001 ^ sequence.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let length = 1 + rng.below(LONGEST);
        let mut code = Vec::new();
        let mut text = Vec::new();
        for _ in 0..length {
            let bytes = instruction(&mut rng);
            text.push(format!("{bytes:02x?}"));
            code.extend(bytes);
        }
        code.push(HLT);
        let operands = *rng.pick(&[Operands::Positive, Operands::Ordinary, Operands::Edges]);
        let mxcsr = *rng.pick(&[MXCSR_PRECISION_STICKY, MXCSR_PRECISION_STICKY, MXCSR_RESET]);
        let double = rng.below(2) == 1;
        let result = run_serialized(&warmed(&code), |harness| {
            fill(harness, operands, double, sequence, mxcsr)
        });
        if let Some(difference) = difference_in(&result, HOT_RAM) {
            panic!(
                "sequence {sequence} ({operands:?}, mxcsr {mxcsr:#x}): {}\n{difference}",
                text.join("\n")
            );
        }
    }
}

/// A ymm lane in the cache, then a VEX.128 write that zeroes that register's upper lanes,
/// then a read of the zeroed lane: the zeroing must drop the slot (`zero_vector_lanes`). The
/// random sequences rarely line these up with nothing in between that empties the cache.
#[test]
fn a_zeroed_upper_lane_is_not_read_from_the_cache() {
    assert_short_sequence(&[
        vex(1, true, 0xfe, 1, 2, 3),  // vpaddd ymm1, ymm2, ymm3
        vex(1, false, 0xef, 1, 2, 3), // vpxor xmm1, xmm2, xmm3
        vex(1, true, 0xfe, 4, 1, 1),  // vpaddd ymm4, ymm1, ymm1
    ]);
}

/// psrldq by 16 or more clears the register (`vector_shift`), which must drop the slot a
/// cached paddd left.
#[test]
fn a_clearing_byte_shift_is_not_read_from_the_cache() {
    assert_short_sequence(&[
        legacy(Some(0x66), &[0xfe], 1, Rm::Register(2), None), // paddd xmm1, xmm2
        legacy(Some(0x66), &[0x73], 3, Rm::Register(1), Some(16)), // psrldq xmm1, 16
        legacy(Some(0x66), &[0xfe], 3, Rm::Register(1), None), // paddd xmm3, xmm1
    ]);
}

fn assert_short_sequence(instructions: &[Vec<u8>]) {
    let code = [instructions.concat(), vec![HLT]].concat();
    for seed in 0..4 {
        let result = run_serialized(&warmed(&code), |harness| {
            fill(harness, Operands::Ordinary, false, seed, MXCSR_RESET)
        });
        if let Some(difference) = difference_in(&result, HOT_RAM) {
            panic!("seed {seed}: {difference}");
        }
    }
}

/// Every shift and shuffle of the lane engine with a broadcast element, which fills the lane: a
/// zero the instruction asks for must not be taken from there, as it may be from a load of fewer
/// than 16 bytes, which clears the rest.
#[test]
fn broadcast_shifts_and_shuffles_match_the_interpreter() {
    const COUNTS: [u8; 8] = [0, 1, 31, 32, 63, 64, 141, 255];
    /// (pp, opcode, wide, the group's row in place of a register, takes an immediate)
    const FORMS: &[(u8, u8, bool, Option<u8>, bool)] = &[
        (1, 0x72, false, Some(2), true), // vpsrld
        (1, 0x72, false, Some(4), true), // vpsrad
        (1, 0x72, false, Some(6), true), // vpslld
        (1, 0x73, true, Some(2), true),  // vpsrlq
        (1, 0x73, true, Some(6), true),  // vpsllq
        (1, 0x70, false, None, true),    // vpshufd
        (0, 0xc6, false, None, true),    // vshufps
        (1, 0xc6, true, None, true),     // vshufpd
        (1, 0x62, false, None, false),   // vpunpckldq
        (1, 0x6a, false, None, false),   // vpunpckhdq
        (1, 0x6c, true, None, false),    // vpunpcklqdq
        (1, 0x6d, true, None, false),    // vpunpckhqdq
        (0, 0x14, false, None, false),   // vunpcklps
        (1, 0x15, true, None, false),    // vunpckhpd
    ];
    for &(pp, opcode, wide, row, immediate) in FORMS {
        for (length, mask, zeroing) in [(0, 0, false), (1, 0, false), (2, 1, false), (2, 1, true)] {
            let counts = if immediate { &COUNTS[..] } else { &COUNTS[..1] };
            for &count in counts {
                let form = Evex {
                    map: 1,
                    pp,
                    wide,
                    opcode,
                    reg: row.unwrap_or(4),
                    // vpshufd has no first operand.
                    vvvv: if opcode == 0x70 { 0 } else { 3 },
                    rm: Rm::Memory(2),
                    length,
                    mask,
                    zeroing,
                    broadcast: true,
                    imm: immediate.then_some(count),
                };
                assert_short_sequence(&[evex(form)]);
            }
        }
    }
}
