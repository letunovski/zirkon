use crate::bw::fp16_to_f32;
use crate::tables::*;

const QK: usize = 256;

#[inline]
fn fp16(b: &[u8]) -> f32 {
    fp16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

pub fn dequant_q8_0(raw: &[u8], out: &mut [f32]) {

    let nb = out.len() / 32;
    for i in 0..nb {
        let b = &raw[i * 34..];
        let d = fp16(b);
        for j in 0..32 {
            out[i * 32 + j] = d * (b[2 + j] as i8) as f32;
        }
    }
}

pub fn dequant_q6k(raw: &[u8], out: &mut [f32]) {

    let nb = out.len() / 256;
    for i in 0..nb {
        let x = &raw[i * 210..];
        let d = fp16(&x[208..210]);
        let mut ql = &x[0..128];
        let mut qh = &x[128..192];
        let mut sc: &[u8] = &x[192..208];
        let mut yoff = i * 256;
        for _half in 0..2 {
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) as i8 as i32 - 32;
                let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 as i32 - 32;
                out[yoff + l] = d * (sc[is] as i8) as f32 * q1 as f32;
                out[yoff + l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                out[yoff + l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                out[yoff + l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
            }
            yoff += 128;
            ql = &ql[64..];
            qh = &qh[32..];
            sc = &sc[8..];
        }
    }
}

pub fn dequant_iq4xs(raw: &[u8], out: &mut [f32]) {

    let nb = out.len() / 256;
    for i in 0..nb {
        let x = &raw[i * 136..];
        let d = fp16(x);
        let scales_h = u16::from_le_bytes([x[2], x[3]]) as u32;
        let scales_l = &x[4..8];
        let mut qs = &x[8..8 + 128];
        let mut yoff = i * 256;
        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) as u32 | (((scales_h >> (2 * ib)) & 3) << 4);
            let dl = d * (ls as i32 - 32) as f32;
            for j in 0..16 {
                out[yoff + j] = dl * KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as f32;
                out[yoff + j + 16] = dl * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
            }
            yoff += 32;
            qs = &qs[16..];
        }
    }
}

pub fn dequant_q2k(raw: &[u8], out: &mut [f32]) {
    let nb = out.len() / 256;
    for i in 0..nb {
        let x = &raw[i * 84..];
        let d = fp16(&x[80..82]);
        let min = fp16(&x[82..84]);
        let scales = &x[0..16];
        let mut qoff = 16usize;
        let mut yoff = i * 256;
        let mut is = 0usize;
        for _n in 0..2 {
            let mut shift = 0u32;
            for _j in 0..4 {
                let sc = scales[is]; is += 1;
                let dl = d * (sc & 0xF) as f32; let ml = min * (sc >> 4) as f32;
                for l in 0..16 {
                    out[yoff] = dl * ((x[qoff + l] >> shift) & 3) as f32 - ml;
                    yoff += 1;
                }
                let sc = scales[is]; is += 1;
                let dl = d * (sc & 0xF) as f32; let ml = min * (sc >> 4) as f32;
                for l in 0..16 {
                    out[yoff] = dl * ((x[qoff + 16 + l] >> shift) & 3) as f32 - ml;
                    yoff += 1;
                }
                shift += 2;
            }
            qoff += 32;
        }
    }
}

pub fn dequant_q3k(raw: &[u8], out: &mut [f32]) {
    const KM1: u32 = 0x03030303;
    const KM2: u32 = 0x0f0f0f0f;
    let nb = out.len() / 256;
    for i in 0..nb {
        let x = &raw[i * 110..];
        let d_all = fp16(&x[108..110]);
        let hm = &x[0..32];
        let qs = &x[32..96];

        let sc12 = &x[96..108];
        let mut aux = [0u32; 4];
        aux[0] = u32::from_le_bytes([sc12[0], sc12[1], sc12[2], sc12[3]]);
        aux[1] = u32::from_le_bytes([sc12[4], sc12[5], sc12[6], sc12[7]]);
        aux[2] = u32::from_le_bytes([sc12[8], sc12[9], sc12[10], sc12[11]]);
        aux[3] = 0;
        let tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & KM2) | (((tmp >> 4) & KM1) << 4);
        aux[3] = ((aux[1] >> 4) & KM2) | (((tmp >> 6) & KM1) << 4);
        aux[0] = (aux[0] & KM2) | (((tmp) & KM1) << 4);
        aux[1] = (aux[1] & KM2) | (((tmp >> 2) & KM1) << 4);
        let mut scales = [0i8; 16];
        for k in 0..16 {
            scales[k] = aux[k / 4].to_le_bytes()[k % 4] as i8;
        }
        let mut yoff = i * 256;
        let mut is = 0usize;
        let mut m = 1u8;
        let mut qoff = 0usize;
        for _n in 0..2 {
            let mut shift = 0u32;
            for _j in 0..4 {
                let dl = d_all * (scales[is] as i32 - 32) as f32; is += 1;
                for l in 0..16 {
                    let lo = ((qs[qoff + l] >> shift) & 3) as i32;
                    let hi = if hm[l] & m != 0 { 0 } else { 4 };
                    out[yoff] = dl * (lo - hi) as f32;
                    yoff += 1;
                }
                let dl = d_all * (scales[is] as i32 - 32) as f32; is += 1;
                for l in 0..16 {
                    let lo = ((qs[qoff + 16 + l] >> shift) & 3) as i32;
                    let hi = if hm[16 + l] & m != 0 { 0 } else { 4 };
                    out[yoff] = dl * (lo - hi) as f32;
                    yoff += 1;
                }
                shift += 2;
                m = m.wrapping_shl(1);
            }
            qoff += 32;
        }
    }
}

pub fn dequant_iq2xxs(raw: &[u8], out: &mut [f32]) {
    use crate::tables::{IQ2XXS_GRID, KSIGNS_IQ2XS};
    let nb = out.len() / 256;
    for i in 0..nb {
        let x = &raw[i * 66..(i + 1) * 66];
        let d = fp16(x);
        let mut yoff = i * 256;
        for ib32 in 0..8 {
            let q = &x[2 + ib32 * 8..];
            let a0 = u32::from_le_bytes([q[0], q[1], q[2], q[3]]);
            let a1 = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
            let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[((a0 >> (8 * l)) & 0xff) as usize];
                let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    let g = ((grid >> (8 * j)) & 0xff) as u8 as i8 as f32;
                    let s = if (signs >> j) & 1 != 0 { -1f32 } else { 1f32 };
                    out[yoff] = db * g * s;
                    yoff += 1;
                }
            }
        }
    }
}

pub fn dequant_row(ty: zirkon_gguf::GgmlType, raw: &[u8], out: &mut [f32]) {
    use zirkon_gguf::GgmlType::*;
    match ty {
        Iq3Xxs => dequant_iq3xxs(raw, out),
        Iq2Xxs => dequant_iq2xxs(raw, out),
        Iq2S => dequant_iq2s(raw, out),
        Iq3S => dequant_iq3s(raw, out),
        Iq4Nl => dequant_iq4nl(raw, out),
        Q5K => dequant_q5k(raw, out),
        Q4K => dequant_q4k(raw, out),
        Q8_0 => dequant_q8_0(raw, out),
        Q6K => dequant_q6k(raw, out),
        Q2K => dequant_q2k(raw, out),
        Q3K => dequant_q3k(raw, out),
        Iq4Xs => dequant_iq4xs(raw, out),
        F32 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        Bf16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f32::from_bits(u32::from_le_bytes(raw[i * 2..i * 2 + 2].try_into().unwrap()) << 16);
            }
        }
        F16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = fp16(&raw[i * 2..]);
            }
        }
        other => panic!("dequant not implemented for {other:?}"),
    }
}

pub fn dequant_iq3xxs(raw: &[u8], out: &mut [f32]) {
    let nb = out.len() / QK;
    let blk = 98usize;
    let mut yi = 0usize;
    for i in 0..nb {
        let x = &raw[i * blk..];
        let d = fp16(x);
        let qs = &x[2..2 + 64];
        let sas = &x[2 + 64..2 + 96];
        for ib32 in 0..8 {
            let aux32 = u32::from_le_bytes(sas[ib32 * 4..ib32 * 4 + 4].try_into().unwrap());
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + 1] as usize].to_le_bytes();
                for j in 0..4 {
                    let s1 = if signs & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                    let s2 = if signs & KMASK_IQ2XS[j + 4] != 0 { -1.0 } else { 1.0 };
                    out[yi + j] = db * (g1[j] as i8) as f32 * s1;
                    out[yi + j + 4] = db * (g2[j] as i8) as f32 * s2;
                }
                yi += 8;
            }
        }
    }
}

pub fn dequant_iq2s(raw: &[u8], out: &mut [f32]) {
    let nb = out.len() / QK;
    let blk = 82usize;
    let mut yi = 0usize;
    for i in 0..nb {
        let x = &raw[i * blk..];
        let d = fp16(x);
        let qs = &x[2..2 + 64];
        let qh = &x[2 + 64..2 + 72];
        let scales = &x[2 + 72..2 + 80];
        let signs_base = 32;
        for ib32 in 0..8 {
            let db0 = d * (0.5 + (scales[ib32] & 0xf) as f32) * 0.25;
            let db1 = d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25;
            for l in 0..4 {
                let dl = if l / 2 == 0 { db0 } else { db1 };
                let idx = qs[ib32 * 4 + l] as usize
                    | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                let grid = IQ2S_GRID[idx].to_le_bytes();
                let sign_byte = qs[signs_base + ib32 * 4 + l];
                for j in 0..8 {
                    let s = if sign_byte & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                    out[yi + j] = dl * (grid[j] as i8) as f32 * s;
                }
                yi += 8;
            }
        }
    }
}

pub fn dequant_iq3s(raw: &[u8], out: &mut [f32]) {
    let nb = out.len() / QK;
    let blk = 110usize;
    let mut yi = 0usize;
    for i in 0..nb {
        let x = &raw[i * blk..];
        let d = fp16(x);
        let qs = &x[2..2 + 64];
        let qh = &x[2 + 64..2 + 72];
        let signs = &x[2 + 72..2 + 104];
        let scales = &x[2 + 104..2 + 108];
        let mut qs_i = 0usize;
        let mut sgn_i = 0usize;
        let mut qh_i = 0usize;
        let mut ib32 = 0usize;
        while ib32 < 8 {
            let db1 = d * (1 + 2 * (scales[ib32 / 2] & 0xf) as usize) as f32;
            let db2 = d * (1 + 2 * (scales[ib32 / 2] >> 4) as usize) as f32;
            for (db, qh_byte) in [(db1, qh[qh_i]), (db2, qh[qh_i + 1])] {
                for l in 0..4 {
                    let idx1 = qs[qs_i + 2 * l] as usize | (((qh_byte as usize) << (8 - 2 * l)) & 256);
                    let idx2 = qs[qs_i + 2 * l + 1] as usize | (((qh_byte as usize) << (7 - 2 * l)) & 256);
                    let g1 = IQ3S_GRID[idx1].to_le_bytes();
                    let g2 = IQ3S_GRID[idx2].to_le_bytes();
                    let sb = signs[sgn_i + l];
                    for j in 0..4 {
                        let s1 = if sb & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                        let s2 = if sb & KMASK_IQ2XS[j + 4] != 0 { -1.0 } else { 1.0 };
                        out[yi + j] = db * (g1[j] as i8) as f32 * s1;
                        out[yi + j + 4] = db * (g2[j] as i8) as f32 * s2;
                    }
                    yi += 8;
                }
                qs_i += 8;
                sgn_i += 4;
            }
            qh_i += 2;
            ib32 += 2;
        }
    }
}

pub fn dequant_iq4nl(raw: &[u8], out: &mut [f32]) {
    let nb = out.len() / 32;
    let blk = 18usize;
    for i in 0..nb {
        let x = &raw[i * blk..];
        let d = fp16(x);
        let qs = &x[2..2 + 16];
        let base = i * 32;
        for j in 0..16 {
            out[base + j] = d * KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as f32;
            out[base + j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
        }
    }
}

pub fn dequant_q5k(raw: &[u8], out: &mut [f32]) {
    let nb = out.len() / QK;
    let blk = 176usize;
    for i in 0..nb {
        let x = &raw[i * blk..];
        let d = fp16(x);
        let min = fp16(&x[2..]);
        let scales = &x[4..4 + 12];
        let qh = &x[16..16 + 32];
        let ql = &x[48..48 + 128];
        let base = i * QK;
        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        let mut qlo = 0usize;
        for j in (0..QK).step_by(64) {
            let (sc, m) = get_scale_min_k4(is, scales);
            let d1 = d * sc as f32;
            let m1 = min * m as f32;
            let (sc2, m2v) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let m2 = min * m2v as f32;
            for l in 0..32 {
                let hib = if qh[l] & u1 != 0 { 16.0 } else { 0.0 };
                out[base + j + l] = d1 * ((ql[qlo + l] & 0xf) as f32 + hib) - m1;
            }
            for l in 0..32 {
                let hib = if qh[l] & u2 != 0 { 16.0 } else { 0.0 };
                out[base + j + 32 + l] = d2 * ((ql[qlo + l] >> 4) as f32 + hib) - m2;
            }
            qlo += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

pub fn dequant_q4k(raw: &[u8], out: &mut [f32]) {
    let nb = out.len() / QK;
    let blk = 144usize;
    for i in 0..nb {
        let x = &raw[i * blk..];
        let d = fp16(x);
        let min = fp16(&x[2..]);
        let scales = &x[4..4 + 12];
        let qs = &x[16..16 + 128];
        let base = i * QK;
        let mut is = 0usize;
        let mut qlo = 0usize;
        for j in (0..QK).step_by(64) {
            let (sc, m) = get_scale_min_k4(is, scales);
            let d1 = d * sc as f32;
            let m1 = min * m as f32;
            let (sc2, m2v) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let m2 = min * m2v as f32;
            for l in 0..32 {
                out[base + j + l] = d1 * (qs[qlo + l] & 0xf) as f32 - m1;
            }
            for l in 0..32 {
                out[base + j + 32 + l] = d2 * (qs[qlo + l] >> 4) as f32 - m2;
            }
            qlo += 32;
            is += 2;
        }
    }
}
