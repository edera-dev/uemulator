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
use super::diff_float::{Operands, fill, host_compares_flag_denormals_beside_nans};
use super::diff_tests::{HOT_RAM, Rng, difference_in, run_serialized};
use crate::cpu::flags::{HOST_COMPARE_LESS_BIT, LazyFlagsOp};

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

/// A compare's predicate below `predicates`, without the ordered and unordered ones (3 and 7, and
/// 0x13 and 0x17) on a host that sets the wrong flags for them: a whole sequence's flags are
/// compared, so no allowance for one instruction can be made afterwards.
fn compare_predicate(rng: &mut Rng, predicates: u64) -> u8 {
    const ORDERED_OR_NOT: u8 = 3;
    let predicate = rng.below(predicates) as u8;
    if predicate & ORDERED_OR_NOT == ORDERED_OR_NOT && host_compares_flag_denormals_beside_nans() {
        predicate & !ORDERED_OR_NOT
    } else {
        predicate
    }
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
        14 => legacy(
            None,
            &[0xc2],
            reg,
            register,
            Some(compare_predicate(rng, 8)),
        ), // cmpps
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
            imm: Some(compare_predicate(rng, 32)),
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

/// Random loops per test: enough to have caught each part of `Gen::vector_loop` left out.
const LOOPS: u64 = 2000;

/// A loop of random vector instructions, one block where nothing in it ends one, whose registers
/// stay in their slots from one round to the next (`emit::Gen::vector_loop`). Some bodies have
/// branches taken in some rounds only: out of the block, back to its start, or over the next
/// instruction.
fn random_loop(rng: &mut Rng) -> Vec<u8> {
    const LONGEST_LOOP: u64 = 16;
    const MOST_ROUNDS: u64 = 7;
    /// mov dword [ROUNDS], imm32; dec dword [ROUNDS]; test byte [ROUNDS], imm8;
    /// cmp dword [ROUNDS], 0. In memory at an absolute address, as `instruction` writes most
    /// general registers.
    const SET_ROUNDS: [u8; 7] = [0xc7, 0x04, 0x25, 0x00, 0x00, 0x70, 0x00];
    const DEC_ROUNDS: [u8; 7] = [0xff, 0x0c, 0x25, 0x00, 0x00, 0x70, 0x00];
    const TEST_ROUNDS: [u8; 7] = [0xf6, 0x04, 0x25, 0x00, 0x00, 0x70, 0x00];
    const ROUNDS_LEFT: [u8; 8] = [0x83, 0x3c, 0x25, 0x00, 0x00, 0x70, 0x00, 0x00];
    const JZ_NEAR: [u8; 2] = [0x0f, 0x84];
    const JNZ_NEAR: [u8; 2] = [0x0f, 0x85];
    const JZ_SHORT: u8 = 0x74;
    const JMP_SHORT: u8 = 0xeb;
    let branch = |code: &mut Vec<u8>, opcode: [u8; 2], target: usize| {
        code.extend(opcode);
        let after = code.len() as i32 + 4;
        code.extend((target as i32 - after).to_le_bytes());
    };
    let mut code = Vec::new();
    for _ in 0..rng.below(4) {
        code.extend(instruction(rng));
    }
    code.extend(SET_ROUNDS);
    code.extend((1 + rng.below(MOST_ROUNDS) as u32).to_le_bytes());
    // Before the loop, as a branch forward would stay in its block.
    let left_early = instruction(rng);
    code.extend([JMP_SHORT, left_early.len() as u8 + 1]);
    let exit = code.len();
    code.extend(left_early);
    code.push(HLT);
    let start = code.len();
    code.extend(DEC_ROUNDS);
    for _ in 0..1 + rng.below(LONGEST_LOOP) {
        let round_bit = 1 << rng.below(3);
        match rng.below(16) {
            0 => {
                code.extend(TEST_ROUNDS);
                code.push(round_bit);
                branch(&mut code, JZ_NEAR, exit);
            }
            1 | 2 => {
                code.extend(TEST_ROUNDS);
                code.push(round_bit);
                branch(&mut code, JNZ_NEAR, start);
            }
            3 => {
                let skipped = instruction(rng);
                code.extend(TEST_ROUNDS);
                code.push(round_bit);
                code.extend([JZ_SHORT, skipped.len() as u8]);
                code.extend(skipped);
            }
            _ => code.extend(instruction(rng)),
        }
    }
    code.extend(ROUNDS_LEFT);
    branch(&mut code, JNZ_NEAR, start);
    for _ in 0..rng.below(4) {
        code.extend(instruction(rng));
    }
    code.push(HLT);
    code
}

fn loop_setup(harness: &mut crate::testkit::Harness, seed: u64) {
    let mxcsr = if seed.is_multiple_of(3) {
        MXCSR_RESET
    } else {
        MXCSR_PRECISION_STICKY
    };
    let operands = match seed % 4 {
        0 | 1 => Operands::Ordinary,
        2 => Operands::Edges,
        _ => Operands::Extreme,
    };
    fill(harness, operands, seed.is_multiple_of(2), seed, mxcsr);
}

#[test]
fn vector_loops_match_the_interpreter() {
    const SALT: u64 = 0x100b_5eed;
    for seed in 0..LOOPS {
        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ SALT);
        let code = warmed(&random_loop(&mut rng));
        let result = run_serialized(&code, |harness| loop_setup(harness, seed));
        if let Some(difference) = difference_in(&result, HOT_RAM) {
            panic!("seed {seed}: {code:02x?}: {difference}");
        }
    }
}

/// The run loop may stop a loop between any two rounds, for an event or a request to leave:
/// `Cpu` must then hold what the interpreter has after as many instructions, and going on from
/// there must work too.
#[test]
fn a_vector_loop_stopped_between_rounds_has_its_registers_in_cpu() {
    use crate::testkit::{Harness, Stop};
    const SALT: u64 = 0x5709_5eed;
    for seed in 0..LOOPS {
        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ SALT);
        let code = warmed(&random_loop(&mut rng));
        let mut interpreter = Harness::new(&code);
        loop_setup(&mut interpreter, seed);
        let mut jitted = Harness::new(&code);
        loop_setup(&mut jitted, seed);
        if !jitted.enable_jit() {
            return;
        }
        loop {
            let before = jitted.cpu.icount;
            let stop = jitted.run(1 + rng.below(60));
            let ran = jitted.cpu.icount - before;
            let expected = interpreter.run(ran);
            assert_eq!(
                jitted.snapshot(),
                interpreter.snapshot(),
                "seed {seed}, after {} instructions: {code:02x?}",
                jitted.cpu.icount
            );
            if stop != Stop::Limit {
                assert_eq!(stop, expected, "seed {seed}: {code:02x?}");
                break;
            }
        }
    }
}

/// A fault some rounds in finds what the rounds before left in the slots in `Cpu`.
#[test]
fn a_fault_in_a_vector_loop_has_its_registers_in_cpu() {
    const RSI: usize = 6;
    // 1: paddd xmm1, xmm2; movdqu xmm3, [rsi]; pxor xmm1, xmm3; shl rsi, 1; jnz 1b; hlt
    let code = [
        0x66, 0x0f, 0xfe, 0xca, 0xf3, 0x0f, 0x6f, 0x1e, 0x66, 0x0f, 0xef, 0xcb, 0x48, 0xd1, 0xe6,
        0x75, 0xef, HLT,
    ];
    let result = run_serialized(&code, |harness| {
        fill(harness, Operands::Ordinary, false, 1, MXCSR_RESET);
        harness.cpu.gpr[RSI] = 0x1000;
    });
    assert!(matches!(
        result.interpreter_stop,
        crate::testkit::Stop::Fault { .. }
    ));
    if let Some(difference) = difference_in(&result, HOT_RAM) {
        panic!("{difference}");
    }
}

/// A page translation outlives the `add` to its base register, for addresses that much lower. The
/// loop's later rounds make one more each and must not take a slot of the frame for the one it
/// held a round before, which from the third round on it does not.
#[test]
fn a_vector_loop_counts_on_no_translation_of_the_round_before() {
    const RBX: usize = 3;
    // mov ecx, 6; 1: paddd xmm1, xmm2; add rax, [rbx - 16]; xor rdx, [rbx - 8]; add rax, [rbx];
    // xor rdx, [rbx + 8]; add rbx, 16; sub ecx, 1; jnz 1b; hlt
    let code = [
        0xb9, 0x06, 0x00, 0x00, 0x00, 0x66, 0x0f, 0xfe, 0xca, 0x48, 0x03, 0x43, 0xf0, 0x48, 0x33,
        0x53, 0xf8, 0x48, 0x03, 0x03, 0x48, 0x33, 0x53, 0x08, 0x48, 0x83, 0xc3, 0x10, 0x83, 0xe9,
        0x01, 0x75, 0xe4, HLT,
    ];
    let result = run_serialized(&warmed(&code), |harness| {
        fill(harness, Operands::Ordinary, false, 1, MXCSR_RESET);
        harness.cpu.gpr[RBX] += 16;
    });
    assert_eq!(result.interpreter_stop, crate::testkit::Stop::Halted);
    if let Some(difference) = difference_in(&result, HOT_RAM) {
        panic!("{difference}");
    }
}

/// Two branches back to the start leave different flag records for the first instruction of the
/// next round, which reads the flags. The first branch is on parity, so that both are taken in
/// turns: `dec edx` stays a known record up to there, and its carry is the low bit of what a
/// `cmp` keeps its operand in.
#[test]
fn a_vector_loop_counts_on_no_flag_record_of_the_round_before() {
    const RCX: usize = 1;
    const RSI: usize = 6;
    const RDI: usize = 7;
    const ROUNDS: u64 = 12;
    /// Added again and again, these carry and overflow in some rounds and not in others.
    const ADDENDS: [(usize, u64); 2] = [(RSI, 0x6d2b_79f5), (RDI, 0x9e37_79b9)];
    const READERS: [(&str, &[u8]); 5] = [
        ("adc eax, eax", &[0x11, 0xc0]),
        ("inc eax; adc eax, eax", &[0xff, 0xc0, 0x11, 0xc0]),
        ("setb al; shl eax, 1", &[0x0f, 0x92, 0xc0, 0xd1, 0xe0]),
        ("cmovb eax, ecx", &[0x0f, 0x42, 0xc1]),
        ("lahf; add eax, eax", &[0x9f, 0x01, 0xc0]),
    ];
    const RECORDS: [(&str, &[u8]); 7] = [
        ("test cl, 1", &[0xf6, 0xc1, 0x01]),
        ("cmp ecx, 7", &[0x83, 0xf9, 0x07]),
        ("cmp cl, 50", &[0x80, 0xf9, 0x32]),
        ("sub dl, cl", &[0x28, 0xca]),
        ("dec edx", &[0xff, 0xca]),
        // The chain's carries are in the frame, not in `Cpu`, until something stores them.
        (
            "adcx edx, edi; adox edx, esi",
            &[0x66, 0x0f, 0x38, 0xf6, 0xd7, 0xf3, 0x0f, 0x38, 0xf6, 0xd6],
        ),
        (
            "add edx, edi; adox edx, esi",
            &[0x01, 0xfa, 0xf3, 0x0f, 0x38, 0xf6, 0xd6],
        ),
    ];
    const PADDD_XMM1_XMM2: [u8; 4] = [0x66, 0x0f, 0xfe, 0xca];
    const SUB_ECX_1: [u8; 3] = [0x83, 0xe9, 0x01];
    const JZ: u8 = 0x74;
    const JNZ: u8 = 0x75;
    const JP: u8 = 0x7a;
    for (reader, reader_code) in READERS {
        for (first, first_code) in RECORDS {
            for (second, second_code) in RECORDS {
                // 1: reader; paddd xmm1, xmm2; sub ecx, 1; jz 2f; first; jp 1b; second; jnz 1b
                // 2: hlt
                let mut code = [reader_code, &PADDD_XMM1_XMM2, &SUB_ECX_1].concat();
                let branches = first_code.len() + second_code.len() + 4;
                code.extend([JZ, branches as u8]);
                for (record, branch) in [(first_code, JP), (second_code, JNZ)] {
                    code.extend(record);
                    code.extend([branch, (code.len() as u8 + 2).wrapping_neg()]);
                }
                code.push(HLT);
                let result = run_serialized(&code, |harness| {
                    fill(harness, Operands::Ordinary, false, 1, MXCSR_RESET);
                    harness.cpu.gpr[RCX] = ROUNDS;
                    for (register, value) in ADDENDS {
                        harness.cpu.gpr[register] = value;
                    }
                });
                assert_eq!(result.interpreter_stop, crate::testkit::Stop::Halted);
                if let Some(difference) = difference_in(&result, HOT_RAM) {
                    panic!("{reader} after {first} or {second}: {difference}");
                }
            }
        }
    }
}

/// An `inc` that keeps the carry of a record only Rust reads (`SlowKind::KeepCarry`), here one a
/// snapshot brought from an aarch64 host, asks for it with the lanes in their slots.
#[test]
fn an_inc_that_asks_for_the_carry_keeps_the_lanes() {
    // paddd xmm1, xmm2; pxor xmm3, xmm3; inc eax; paddd xmm1, xmm3; paddd xmm2, xmm1
    // adc edx, edx; hlt
    let code = [
        0x66, 0x0f, 0xfe, 0xca, 0x66, 0x0f, 0xef, 0xdb, 0xff, 0xc0, 0x66, 0x0f, 0xfe, 0xcb, 0x66,
        0x0f, 0xfe, 0xd1, 0x11, 0xd2, HLT,
    ];
    for less in [0, 1] {
        let result = run_serialized(&code, |harness| {
            fill(harness, Operands::Ordinary, false, 1, MXCSR_RESET);
            let compared = less << HOST_COMPARE_LESS_BIT;
            harness
                .cpu
                .set_lazy_flags(LazyFlagsOp::HostCompare, 8, compared, 0, 0);
        });
        assert_eq!(result.interpreter_stop, crate::testkit::Stop::Halted);
        if let Some(difference) = difference_in(&result, HOT_RAM) {
            panic!("less {less}: {difference}");
        }
    }
}

/// A store in a loop that patches the loop's own body, behind it or just ahead of it, while the
/// slots hold what the rounds so far left in them.
#[test]
fn a_vector_loop_that_rewrites_itself_keeps_its_registers() {
    const RAX: usize = 0;
    const RDI: usize = 7;
    const PADDD: u64 = 0xfe;
    // rdi = the opcode of the second paddd, which al makes psubd (0xfa) and paddd by turns.
    // mov ecx, 5; 1: paddd xmm3, xmm1; paddd xmm1, xmm2; mov [rdi], al; xor al, 4; sub ecx, 1
    // jnz 1b; hlt
    const PATCHES_BEHIND: &[u8] = &[
        0xb9, 0x05, 0x00, 0x00, 0x00, 0x66, 0x0f, 0xfe, 0xd9, 0x66, 0x0f, 0xfe, 0xca, 0x88, 0x07,
        0x34, 0x04, 0x83, 0xe9, 0x01, 0x75, 0xef, HLT,
    ];
    // The same with mov [rdi], al between the two paddd.
    const PATCHES_AHEAD: &[u8] = &[
        0xb9, 0x05, 0x00, 0x00, 0x00, 0x66, 0x0f, 0xfe, 0xd9, 0x88, 0x07, 0x66, 0x0f, 0xfe, 0xca,
        0x34, 0x04, 0x83, 0xe9, 0x01, 0x75, 0xef, HLT,
    ];
    for (code, opcode) in [(PATCHES_BEHIND, 11), (PATCHES_AHEAD, 13)] {
        let result = run_serialized(code, |harness| {
            fill(harness, Operands::Ordinary, false, 1, MXCSR_RESET);
            harness.cpu.gpr[RDI] = crate::testkit::CODE_BASE + opcode;
            harness.cpu.gpr[RAX] = PADDD;
        });
        assert_eq!(result.interpreter_stop, crate::testkit::Stop::Halted);
        if let Some(difference) = difference_in(&result, HOT_RAM) {
            panic!("{difference}");
        }
    }
}
