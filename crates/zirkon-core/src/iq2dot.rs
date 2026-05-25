
#![allow(clippy::missing_safety_doc)]

pub fn exact_fp() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

    *V.get_or_init(|| std::env::var("ZK_FP_REORDER").is_err())
}

use crate::tables::{IQ2XXS_GRID, KSIGNS64, KSIGNS_IQ2XS};

pub static KEVEN_SIGNS_I8: [i8; 1024] = {
    let mut t = [1i8; 1024];
    let mut p = 0;
    while p < 128 {
        let mut j = 0;
        while j < 8 {
            if KSIGNS_IQ2XS[p] & (1 << j) != 0 {
                t[p * 8 + j] = -1;
            }
            j += 1;
        }
        p += 1;
    }
    t
};

pub const IQ2XXS_BLK: usize = 66;
pub const Q8K_BLK: usize = 292;

#[inline]
fn fp16_to_f32(bits: u16) -> f32 {

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("f16c") {
            return unsafe {
                use std::arch::x86_64::*;
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
            };
        }
    }
    crate::bw::fp16_to_f32(bits)
}

pub fn vec_dot_iq2xxs_q8k_scalar(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    let nb = n / 256;
    let mut sumf = 0f32;
    for i in 0..nb {
        let xb = i * IQ2XXS_BLK;
        let dx = fp16_to_f32(u16::from_le_bytes([raw[xb], raw[xb + 1]]));
        let yb = i * Q8K_BLK;
        let dy = f32::from_le_bytes(y8[yb..yb + 4].try_into().unwrap());
        let d = dx * dy;
        let mut bsum = 0i32;
        for ib32 in 0..8usize {
            let base = xb + 2 + ib32 * 8;
            let a0 = u32::from_le_bytes(raw[base..base + 4].try_into().unwrap());
            let a1 = u32::from_le_bytes(raw[base + 4..base + 8].try_into().unwrap());
            let ls = 2 * (a1 >> 28) as i32 + 1;
            let mut sumi = 0i32;
            for l in 0..4u32 {
                let grid = IQ2XXS_GRID[((a0 >> (8 * l)) & 0xff) as usize].to_le_bytes();
                let signs = KSIGNS64[((a1 >> (7 * l)) & 127) as usize].to_le_bytes();
                for j in 0..8usize {
                    let q = y8[yb + 4 + ib32 * 32 + l as usize * 8 + j] as i8 as i32;
                    let s = if signs[j] != 0 { -1i32 } else { 1i32 };
                    sumi += (grid[j] as i32) * q * s;
                }
            }
            bsum += sumi * ls;
        }
        sumf += d * bsum as f32;
    }
    0.125 * sumf
}

pub fn vec_dot_iq2xxs_q8k_arith_scalar(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use crate::tables::IQ2XXS_GRID16;
    let nb = n / 256;
    let mut sumf = 0f32;
    for i in 0..nb {
        let xb = i * IQ2XXS_BLK;
        let dx = fp16_to_f32(u16::from_le_bytes([raw[xb], raw[xb + 1]]));
        let yb = i * Q8K_BLK;
        let dy = f32::from_le_bytes(y8[yb..yb + 4].try_into().unwrap());
        let d = dx * dy;
        let mut bsum = 0i32;
        for ib32 in 0..8usize {
            let base = xb + 2 + ib32 * 8;
            let a0 = u32::from_le_bytes(raw[base..base + 4].try_into().unwrap());
            let a1 = u32::from_le_bytes(raw[base + 4..base + 8].try_into().unwrap());
            let ls = 2 * (a1 >> 28) as i32 + 1;
            let mut sumi = 0i32;
            for l in 0..4u32 {

                let e = IQ2XXS_GRID16[((a0 >> (8 * l)) & 0xff) as usize];

                let lane = (a1 >> (7 * l)) & 127;
                let par = (lane.count_ones() & 1) << 7;
                let signbits = lane | par;
                for j in 0..8usize {
                    let c = (e >> (2 * j)) & 3;
                    let mag = 8 + 17 * (c & 1) as i32 + 35 * ((c >> 1) & 1) as i32;
                    let q = y8[yb + 4 + ib32 * 32 + l as usize * 8 + j] as i8 as i32;
                    let s = if signbits & (1 << j) != 0 { -1i32 } else { 1i32 };
                    sumi += mag * q * s;
                }
            }
            bsum += sumi * ls;
        }
        sumf += d * bsum as f32;
    }
    0.125 * sumf
}

pub fn dot_iq2xxs_dequant_f32(raw_row: &[u8], x: &[f32], scratch: &mut [f32]) -> f32 {
    crate::dequant::dequant_iq2xxs(raw_row, scratch);
    let mut acc = 0f32;
    for (w, a) in scratch.iter().zip(x.iter()) {
        acc += w * a;
    }
    acc
}

pub fn q8k_effective_activation(y8: &[u8], n: usize, out: &mut [f32]) {
    let nb = n / 256;
    for i in 0..nb {
        let yb = i * Q8K_BLK;
        let dy = f32::from_le_bytes(y8[yb..yb + 4].try_into().unwrap());
        for j in 0..256 {
            out[i * 256 + j] = dy * (y8[yb + 4 + j] as i8) as f32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_iq2xxs_q8k_avx2(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = n / 256;
    let signs64 = KEVEN_SIGNS_I8.as_ptr() as *const u64;
    let mut accumf = _mm256_setzero_ps();
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * IQ2XXS_BLK);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let yb = y8.as_ptr().add(i * Q8K_BLK);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let d = dx * dy;
        let mut q2 = xb.add(2);
        let mut q8 = yb.add(4);
        let mut sumi1 = _mm256_setzero_si256();
        let mut sumi2 = _mm256_setzero_si256();
        for _ib32 in (0..8).step_by(2) {
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let a0 = u32::from_le_bytes([*q2, *q2.add(1), *q2.add(2), *q2.add(3)]);
            let a1 = u32::from_le_bytes([*q2.add(4), *q2.add(5), *q2.add(6), *q2.add(7)]);
            let a2 = u32::from_le_bytes([*q2.add(8), *q2.add(9), *q2.add(10), *q2.add(11)]);
            let a3 = u32::from_le_bytes([*q2.add(12), *q2.add(13), *q2.add(14), *q2.add(15)]);
            q2 = q2.add(16);
            let gb = |w: u32, k: u32| IQ2XXS_GRID[((w >> (8 * k)) & 0xff) as usize] as i64;
            let q2_1 = _mm256_set_epi64x(gb(a0, 3), gb(a0, 2), gb(a0, 1), gb(a0, 0));
            let q2_2 = _mm256_set_epi64x(gb(a2, 3), gb(a2, 2), gb(a2, 1), gb(a2, 0));
            let sg = |a: u32, sh: u32| *signs64.add(((a >> sh) & 127) as usize) as i64;
            let s2_1 = _mm256_set_epi64x(sg(a1, 21), sg(a1, 14), sg(a1, 7), sg(a1, 0));
            let s2_2 = _mm256_set_epi64x(sg(a3, 21), sg(a3, 14), sg(a3, 7), sg(a3, 0));
            let q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            let q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            let dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            let dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            let ls1 = (a1 >> 28) as i16;
            let ls2 = (a3 >> 28) as i16;
            let p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2 * ls1 + 1));
            let p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2 * ls2 + 1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }
        accumf = _mm256_fmadd_ps(
            _mm256_set1_ps(d),
            _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)),
            accumf,
        );
    }
    0.125 * hsum8(accumf)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn vec_dot_iq2xxs_q8k_dpwssd(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = n / 256;
    let signs64 = KEVEN_SIGNS_I8.as_ptr() as *const u64;
    let mut accumf = _mm256_setzero_ps();
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * IQ2XXS_BLK);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let yb = y8.as_ptr().add(i * Q8K_BLK);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let d = dx * dy;
        let mut q2 = xb.add(2);
        let mut q8 = yb.add(4);
        let mut sumi1 = _mm256_setzero_si256();
        let mut sumi2 = _mm256_setzero_si256();
        for _ib32 in (0..8).step_by(2) {
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let a0 = u32::from_le_bytes([*q2, *q2.add(1), *q2.add(2), *q2.add(3)]);
            let a1 = u32::from_le_bytes([*q2.add(4), *q2.add(5), *q2.add(6), *q2.add(7)]);
            let a2 = u32::from_le_bytes([*q2.add(8), *q2.add(9), *q2.add(10), *q2.add(11)]);
            let a3 = u32::from_le_bytes([*q2.add(12), *q2.add(13), *q2.add(14), *q2.add(15)]);
            q2 = q2.add(16);
            let gb = |w: u32, k: u32| IQ2XXS_GRID[((w >> (8 * k)) & 0xff) as usize] as i64;
            let q2_1 = _mm256_set_epi64x(gb(a0, 3), gb(a0, 2), gb(a0, 1), gb(a0, 0));
            let q2_2 = _mm256_set_epi64x(gb(a2, 3), gb(a2, 2), gb(a2, 1), gb(a2, 0));
            let sg = |a: u32, sh: u32| *signs64.add(((a >> sh) & 127) as usize) as i64;
            let s2_1 = _mm256_set_epi64x(sg(a1, 21), sg(a1, 14), sg(a1, 7), sg(a1, 0));
            let s2_2 = _mm256_set_epi64x(sg(a3, 21), sg(a3, 14), sg(a3, 7), sg(a3, 0));
            let q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            let q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            let dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            let dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            let ls1 = (a1 >> 28) as i16;
            let ls2 = (a3 >> 28) as i16;
            sumi1 = _mm256_dpwssd_avx_epi32(sumi1, dot1, _mm256_set1_epi16(2 * ls1 + 1));
            sumi2 = _mm256_dpwssd_avx_epi32(sumi2, dot2, _mm256_set1_epi16(2 * ls2 + 1));
        }
        accumf = _mm256_fmadd_ps(
            _mm256_set1_ps(d),
            _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)),
            accumf,
        );
    }
    0.125 * hsum8(accumf)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_iq2xxs_q8k_gather(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = n / 256;
    let signs64 = KEVEN_SIGNS_I8.as_ptr() as *const i64;
    let grid64 = IQ2XXS_GRID.as_ptr() as *const i64;
    let shifts = _mm_setr_epi32(0, 7, 14, 21);
    let m127 = _mm_set1_epi32(127);
    let mut accumf = _mm256_setzero_ps();
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * IQ2XXS_BLK);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let yb = y8.as_ptr().add(i * Q8K_BLK);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let d = dx * dy;
        let mut q2 = xb.add(2);
        let mut q8 = yb.add(4);
        let mut sumi1 = _mm256_setzero_si256();
        let mut sumi2 = _mm256_setzero_si256();
        for _ib32 in (0..8).step_by(2) {
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let a0 = i32::from_le_bytes([*q2, *q2.add(1), *q2.add(2), *q2.add(3)]);
            let a1 = i32::from_le_bytes([*q2.add(4), *q2.add(5), *q2.add(6), *q2.add(7)]);
            let a2 = i32::from_le_bytes([*q2.add(8), *q2.add(9), *q2.add(10), *q2.add(11)]);
            let a3 = i32::from_le_bytes([*q2.add(12), *q2.add(13), *q2.add(14), *q2.add(15)]);
            q2 = q2.add(16);

            let gidx1 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(a0));
            let gidx2 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(a2));
            let q2_1 = _mm256_i32gather_epi64(grid64, gidx1, 8);
            let q2_2 = _mm256_i32gather_epi64(grid64, gidx2, 8);

            let sidx1 = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(a1), shifts), m127);
            let sidx2 = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(a3), shifts), m127);
            let s2_1 = _mm256_i32gather_epi64(signs64, sidx1, 8);
            let s2_2 = _mm256_i32gather_epi64(signs64, sidx2, 8);
            let q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            let q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            let dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            let dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            let ls1 = ((a1 as u32) >> 28) as i16;
            let ls2 = ((a3 as u32) >> 28) as i16;
            let p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2 * ls1 + 1));
            let p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2 * ls2 + 1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }
        accumf = _mm256_fmadd_ps(
            _mm256_set1_ps(d),
            _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)),
            accumf,
        );
    }
    0.125 * hsum8(accumf)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn vec_dot_iq2xxs_q8k_gather_dpwssd(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = n / 256;
    let signs64 = KEVEN_SIGNS_I8.as_ptr() as *const i64;
    let grid64 = IQ2XXS_GRID.as_ptr() as *const i64;
    let shifts = _mm_setr_epi32(0, 7, 14, 21);
    let m127 = _mm_set1_epi32(127);
    let mut accumf = _mm256_setzero_ps();
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * IQ2XXS_BLK);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let yb = y8.as_ptr().add(i * Q8K_BLK);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let d = dx * dy;
        let mut q2 = xb.add(2);
        let mut q8 = yb.add(4);
        let mut sumi1 = _mm256_setzero_si256();
        let mut sumi2 = _mm256_setzero_si256();
        for _ib32 in (0..8).step_by(2) {
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let a0 = i32::from_le_bytes([*q2, *q2.add(1), *q2.add(2), *q2.add(3)]);
            let a1 = i32::from_le_bytes([*q2.add(4), *q2.add(5), *q2.add(6), *q2.add(7)]);
            let a2 = i32::from_le_bytes([*q2.add(8), *q2.add(9), *q2.add(10), *q2.add(11)]);
            let a3 = i32::from_le_bytes([*q2.add(12), *q2.add(13), *q2.add(14), *q2.add(15)]);
            q2 = q2.add(16);
            let gidx1 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(a0));
            let gidx2 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(a2));
            let q2_1 = _mm256_i32gather_epi64(grid64, gidx1, 8);
            let q2_2 = _mm256_i32gather_epi64(grid64, gidx2, 8);
            let sidx1 = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(a1), shifts), m127);
            let sidx2 = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(a3), shifts), m127);
            let s2_1 = _mm256_i32gather_epi64(signs64, sidx1, 8);
            let s2_2 = _mm256_i32gather_epi64(signs64, sidx2, 8);
            let q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            let q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            let dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            let dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            let ls1 = ((a1 as u32) >> 28) as i16;
            let ls2 = ((a3 as u32) >> 28) as i16;
            sumi1 = _mm256_dpwssd_avx_epi32(sumi1, dot1, _mm256_set1_epi16(2 * ls1 + 1));
            sumi2 = _mm256_dpwssd_avx_epi32(sumi2, dot2, _mm256_set1_epi16(2 * ls2 + 1));
        }
        accumf = _mm256_fmadd_ps(
            _mm256_set1_ps(d),
            _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)),
            accumf,
        );
    }
    0.125 * hsum8(accumf)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn vec_dot_iq2xxs_q8k_hybrid(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = n / 256;
    let signs64 = KEVEN_SIGNS_I8.as_ptr() as *const u64;
    let grid64 = IQ2XXS_GRID.as_ptr() as *const i64;
    let mut accumf = _mm256_setzero_ps();
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * IQ2XXS_BLK);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let yb = y8.as_ptr().add(i * Q8K_BLK);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let d = dx * dy;
        let mut q2 = xb.add(2);
        let mut q8 = yb.add(4);
        let mut sumi1 = _mm256_setzero_si256();
        let mut sumi2 = _mm256_setzero_si256();
        for _ib32 in (0..8).step_by(2) {
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let a0 = i32::from_le_bytes([*q2, *q2.add(1), *q2.add(2), *q2.add(3)]);
            let a1 = u32::from_le_bytes([*q2.add(4), *q2.add(5), *q2.add(6), *q2.add(7)]);
            let a2 = i32::from_le_bytes([*q2.add(8), *q2.add(9), *q2.add(10), *q2.add(11)]);
            let a3 = u32::from_le_bytes([*q2.add(12), *q2.add(13), *q2.add(14), *q2.add(15)]);
            q2 = q2.add(16);
            let gidx1 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(a0));
            let gidx2 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(a2));
            let q2_1 = _mm256_i32gather_epi64(grid64, gidx1, 8);
            let q2_2 = _mm256_i32gather_epi64(grid64, gidx2, 8);
            let sg = |a: u32, sh: u32| *signs64.add(((a >> sh) & 127) as usize) as i64;
            let s2_1 = _mm256_set_epi64x(sg(a1, 21), sg(a1, 14), sg(a1, 7), sg(a1, 0));
            let s2_2 = _mm256_set_epi64x(sg(a3, 21), sg(a3, 14), sg(a3, 7), sg(a3, 0));
            let q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            let q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            let dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            let dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            let ls1 = (a1 >> 28) as i16;
            let ls2 = (a3 >> 28) as i16;
            sumi1 = _mm256_dpwssd_avx_epi32(sumi1, dot1, _mm256_set1_epi16(2 * ls1 + 1));
            sumi2 = _mm256_dpwssd_avx_epi32(sumi2, dot2, _mm256_set1_epi16(2 * ls2 + 1));
        }
        accumf = _mm256_fmadd_ps(
            _mm256_set1_ps(d),
            _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)),
            accumf,
        );
    }
    0.125 * hsum8(accumf)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn vec_dot_iq2xxs_q8k_x2_gather_dpwssd(
    raw0: &[u8],
    raw1: &[u8],
    y8: &[u8],
    n: usize,
    out: &mut [f32; 2],
) {
    use std::arch::x86_64::*;
    let nb = n / 256;
    let signs64 = KEVEN_SIGNS_I8.as_ptr() as *const i64;
    let grid64 = IQ2XXS_GRID.as_ptr() as *const i64;
    let shifts = _mm_setr_epi32(0, 7, 14, 21);
    let m127 = _mm_set1_epi32(127);
    let mut accumf0 = _mm256_setzero_ps();
    let mut accumf1 = _mm256_setzero_ps();
    for i in 0..nb {
        let yb = y8.as_ptr().add(i * Q8K_BLK);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let mut q8 = yb.add(4);
        let xb0 = raw0.as_ptr().add(i * IQ2XXS_BLK);
        let xb1 = raw1.as_ptr().add(i * IQ2XXS_BLK);
        let dx0 = fp16_to_f32(u16::from_le_bytes([*xb0, *xb0.add(1)]));
        let dx1 = fp16_to_f32(u16::from_le_bytes([*xb1, *xb1.add(1)]));
        let mut q2a = xb0.add(2);
        let mut q2b = xb1.add(2);
        let mut sumi0a = _mm256_setzero_si256();
        let mut sumi0b = _mm256_setzero_si256();
        let mut sumi1a = _mm256_setzero_si256();
        let mut sumi1b = _mm256_setzero_si256();
        for _ib32 in (0..8).step_by(2) {
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            macro_rules! grp {
                ($q2:ident, $sumi1:ident, $sumi2:ident) => {{
                    let a0 = i32::from_le_bytes([*$q2, *$q2.add(1), *$q2.add(2), *$q2.add(3)]);
                    let a1 = i32::from_le_bytes([*$q2.add(4), *$q2.add(5), *$q2.add(6), *$q2.add(7)]);
                    let a2 = i32::from_le_bytes([*$q2.add(8), *$q2.add(9), *$q2.add(10), *$q2.add(11)]);
                    let a3 = i32::from_le_bytes([*$q2.add(12), *$q2.add(13), *$q2.add(14), *$q2.add(15)]);
                    $q2 = $q2.add(16);
                    let gidx1 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(a0));
                    let gidx2 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(a2));
                    let q2_1 = _mm256_i32gather_epi64(grid64, gidx1, 8);
                    let q2_2 = _mm256_i32gather_epi64(grid64, gidx2, 8);
                    let sidx1 = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(a1), shifts), m127);
                    let sidx2 = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(a3), shifts), m127);
                    let s2_1 = _mm256_i32gather_epi64(signs64, sidx1, 8);
                    let s2_2 = _mm256_i32gather_epi64(signs64, sidx2, 8);
                    let q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
                    let q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
                    let dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
                    let dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
                    let ls1 = ((a1 as u32) >> 28) as i16;
                    let ls2 = ((a3 as u32) >> 28) as i16;
                    $sumi1 = _mm256_dpwssd_avx_epi32($sumi1, dot1, _mm256_set1_epi16(2 * ls1 + 1));
                    $sumi2 = _mm256_dpwssd_avx_epi32($sumi2, dot2, _mm256_set1_epi16(2 * ls2 + 1));
                }};
            }
            grp!(q2a, sumi0a, sumi0b);
            grp!(q2b, sumi1a, sumi1b);
        }
        let isum0 = _mm256_cvtepi32_ps(_mm256_add_epi32(sumi0a, sumi0b));
        let isum1 = _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1a, sumi1b));
        accumf0 = _mm256_fmadd_ps(_mm256_set1_ps(dx0 * dy), isum0, accumf0);
        accumf1 = _mm256_fmadd_ps(_mm256_set1_ps(dx1 * dy), isum1, accumf1);
    }
    out[0] = 0.125 * hsum8(accumf0);
    out[1] = 0.125 * hsum8(accumf1);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn vec_dot_iq2xxs_q8k_avx512(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = n / 256;
    let signs64 = KEVEN_SIGNS_I8.as_ptr() as *const u64;
    let mut accumf = _mm512_setzero_ps();
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * IQ2XXS_BLK);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let yb = y8.as_ptr().add(i * Q8K_BLK);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let d = dx * dy;
        let mut q2 = xb.add(2);
        let mut q8 = yb.add(4);
        let mut sumi = _mm512_setzero_si512();

        for _g64 in 0..4 {
            let q8v = _mm512_loadu_si512(q8 as *const __m512i);
            q8 = q8.add(64);
            let a0 = u32::from_le_bytes([*q2, *q2.add(1), *q2.add(2), *q2.add(3)]);
            let a1 = u32::from_le_bytes([*q2.add(4), *q2.add(5), *q2.add(6), *q2.add(7)]);
            let a2 = u32::from_le_bytes([*q2.add(8), *q2.add(9), *q2.add(10), *q2.add(11)]);
            let a3 = u32::from_le_bytes([*q2.add(12), *q2.add(13), *q2.add(14), *q2.add(15)]);
            q2 = q2.add(16);
            let gb = |w: u32, k: u32| IQ2XXS_GRID[((w >> (8 * k)) & 0xff) as usize] as i64;

            let q2v = _mm512_set_epi64(
                gb(a2, 3), gb(a2, 2), gb(a2, 1), gb(a2, 0),
                gb(a0, 3), gb(a0, 2), gb(a0, 1), gb(a0, 0),
            );
            let sg = |a: u32, sh: u32| *signs64.add(((a >> sh) & 127) as usize) as i64;
            let s2v = _mm512_set_epi64(
                sg(a3, 21), sg(a3, 14), sg(a3, 7), sg(a3, 0),
                sg(a1, 21), sg(a1, 14), sg(a1, 7), sg(a1, 0),
            );

            let neg = _mm512_movepi8_mask(s2v);
            let q8s = _mm512_mask_sub_epi8(q8v, neg, _mm512_setzero_si512(), q8v);
            let dot = _mm512_maddubs_epi16(q2v, q8s);
            let ls1 = (a1 >> 28) as i16;
            let ls2 = (a3 >> 28) as i16;
            let sc = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi16(2 * ls1 + 1)),
                _mm256_set1_epi16(2 * ls2 + 1),
                1,
            );
            sumi = _mm512_dpwssd_epi32(sumi, dot, sc);
        }
        accumf = _mm512_fmadd_ps(
            _mm512_set1_ps(d),
            _mm512_cvtepi32_ps(sumi),
            accumf,
        );
    }
    0.125 * _mm512_reduce_add_ps(accumf)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum8(x: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(x);
    let hi = _mm256_extractf128_ps(x, 1);
    let s = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s);
    let s2 = _mm_add_ps(s, shuf);
    let shuf2 = _mm_movehl_ps(shuf, s2);
    let s3 = _mm_add_ss(s2, shuf2);
    _mm_cvtss_f32(s3)
}

#[cfg(target_arch = "x86_64")]
pub fn has_avx512_iq2() -> bool {
    static mut CACHE: i8 = -1;
    unsafe {
        let c = CACHE;
        if c >= 0 {
            return c == 1;
        }
        let v = std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni");
        CACHE = v as i8;
        v
    }
}

#[cfg(target_arch = "x86_64")]
pub fn has_vbmi_iq2() -> bool {
    static mut CACHE: i8 = -1;
    unsafe {
        let c = CACHE;
        if c >= 0 {
            return c == 1;
        }
        let v = std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vbmi")
            && std::arch::is_x86_feature_detected!("avx512vnni");
        CACHE = v as i8;
        v
    }
}

#[cfg(target_arch = "x86_64")]
pub fn has_avx_vnni() -> bool {
    static mut CACHE: i8 = -1;
    unsafe {
        let c = CACHE;
        if c >= 0 {
            return c == 1;
        }
        let v = std::arch::is_x86_feature_detected!("avxvnni");
        CACHE = v as i8;
        v
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
pub unsafe fn vec_dot_iq2xxs_q8k_vbmi_batchn<const B: usize>(raw: &[u8], y8s: &[&[u8]; B], n: usize, out: &mut [f32; B]) {
    use std::arch::x86_64::*;
    use crate::tables::IQ2XXS_GRID16;
    let nb = n / 256;

    let t: [__m512i; 8] = [
        _mm512_loadu_si512(IQ2XXS_GRID16.as_ptr() as *const __m512i),
        _mm512_loadu_si512(IQ2XXS_GRID16.as_ptr().add(32) as *const __m512i),
        _mm512_loadu_si512(IQ2XXS_GRID16.as_ptr().add(64) as *const __m512i),
        _mm512_loadu_si512(IQ2XXS_GRID16.as_ptr().add(96) as *const __m512i),
        _mm512_loadu_si512(IQ2XXS_GRID16.as_ptr().add(128) as *const __m512i),
        _mm512_loadu_si512(IQ2XXS_GRID16.as_ptr().add(160) as *const __m512i),
        _mm512_loadu_si512(IQ2XXS_GRID16.as_ptr().add(192) as *const __m512i),
        _mm512_loadu_si512(IQ2XXS_GRID16.as_ptr().add(224) as *const __m512i),
    ];
    let mut gb = [0u8; 64];
    for g in 0..8 { for b in 0..4 { gb[g * 4 + b] = (g * 8 + b) as u8; } }
    let grid_gather = _mm512_loadu_si512(gb.as_ptr() as *const __m512i);
    let mut sw = [0u8; 64];
    for g in 0..8 { for b in 0..4 { sw[g * 4 + b] = (g * 8 + 4 + b) as u8; } }
    let sign_gather = _mm512_loadu_si512(sw.as_ptr() as *const __m512i);
    let mut mc = [0u8; 64];
    for q in 0..8 { for j in 0..8 { mc[q * 8 + j] = (2 * j) as u8; } }
    let msctrl = _mm512_loadu_si512(mc.as_ptr() as *const __m512i);
    let mut lutb = [0u8; 64];
    lutb[0] = 8; lutb[1] = 25; lutb[2] = 43; lutb[3] = 60;
    let maglut = _mm512_loadu_si512(lutb.as_ptr() as *const __m512i);
    let mut spread = [[0u8; 64]; 4];
    for z in 0..4 { for q in 0..8 {
        let e = 8 * z + q;
        for r in 0..8 { spread[z][q * 8 + r] = (2 * e + (r & 1)) as u8; }
    } }
    let mut sc = [0u8; 64];
    for e in 0..32 { sc[e] = (32 * ((e / 4) % 2) + 7 * (e % 4)) as u8; }
    let sctrl = _mm512_loadu_si512(sc.as_ptr() as *const __m512i);
    let mut sspread = [[0u8; 64]; 4];
    for z in 0..4 { for q in 0..8 {
        let e = 8 * z + q;
        for r in 0..8 { sspread[z][q * 8 + r] = e as u8; }
    } }
    let mut bc = [0u8; 64];
    for q in 0..8 { for j in 0..8 { bc[q * 8 + j] = j as u8; } }
    let bitctrl = _mm512_loadu_si512(bc.as_ptr() as *const __m512i);
    let c3 = _mm512_set1_epi8(3);
    let c1 = _mm512_set1_epi8(1);
    let c7f = _mm512_set1_epi8(0x7f);
    let zero = _mm512_setzero_si512();

    let mut accf = [_mm512_setzero_ps(); B];
    let mut sumf = [0f32; B];
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * IQ2XXS_BLK);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let q8base = i * Q8K_BLK + 4;

        let payload = _mm512_loadu_si512(xb.add(2) as *const __m512i);
        let gbytes = _mm512_permutexvar_epi8(grid_gather, payload);
        let gidx = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(gbytes));
        let p01 = _mm512_permutex2var_epi16(t[0], gidx, t[1]);
        let p23 = _mm512_permutex2var_epi16(t[2], gidx, t[3]);
        let p45 = _mm512_permutex2var_epi16(t[4], gidx, t[5]);
        let p67 = _mm512_permutex2var_epi16(t[6], gidx, t[7]);
        let hi = _mm512_srli_epi16(gidx, 6);
        let m1 = _mm512_cmpeq_epi16_mask(hi, _mm512_set1_epi16(1));
        let m2 = _mm512_cmpeq_epi16_mask(hi, _mm512_set1_epi16(2));
        let m3 = _mm512_cmpeq_epi16_mask(hi, _mm512_set1_epi16(3));
        let mut entries = p01;
        entries = _mm512_mask_blend_epi16(m1, entries, p23);
        entries = _mm512_mask_blend_epi16(m2, entries, p45);
        entries = _mm512_mask_blend_epi16(m3, entries, p67);

        let swords = _mm512_permutexvar_epi8(sign_gather, payload);
        let lanes7 = _mm512_and_si512(_mm512_multishift_epi64_epi8(sctrl, swords), c7f);
        let x1 = _mm512_xor_si512(lanes7, _mm512_and_si512(_mm512_srli_epi16(lanes7, 4), _mm512_set1_epi8(0x0f)));
        let x2 = _mm512_xor_si512(x1, _mm512_and_si512(_mm512_srli_epi16(x1, 2), _mm512_set1_epi8(0x03)));
        let x3 = _mm512_xor_si512(x2, _mm512_and_si512(_mm512_srli_epi16(x2, 1), _mm512_set1_epi8(0x01)));
        let parity = _mm512_and_si512(x3, c1);
        let signb = _mm512_or_si512(lanes7, _mm512_slli_epi16(parity, 7));

        let mut mags = [zero; 4];
        let mut kmasks = [0u64; 4];
        let mut scalev = [zero; 4];
        for z in 0..4 {
            let sp = _mm512_loadu_si512(spread[z].as_ptr() as *const __m512i);
            let ebytes = _mm512_permutexvar_epi8(sp, entries);
            let codes = _mm512_and_si512(_mm512_multishift_epi64_epi8(msctrl, ebytes), c3);
            mags[z] = _mm512_permutexvar_epi8(codes, maglut);
            let ssp = _mm512_loadu_si512(sspread[z].as_ptr() as *const __m512i);
            let sb = _mm512_permutexvar_epi8(ssp, signb);
            let sbits = _mm512_and_si512(_mm512_multishift_epi64_epi8(bitctrl, sb), c1);
            kmasks[z] = _mm512_cmpneq_epi8_mask(sbits, zero);
            let sa = 2 * ((*(xb.add(2 + 16 * z + 7)) >> 4) as i32) + 1;
            let sb2 = 2 * ((*(xb.add(2 + 16 * z + 15)) >> 4) as i32) + 1;
            scalev[z] = _mm512_mask_mov_epi32(_mm512_set1_epi32(sa), 0xFF00, _mm512_set1_epi32(sb2));
        }

        for b in 0..B {
            let yb = y8s[b].as_ptr().add(q8base);
            let dy = f32::from_le_bytes([
                *yb.sub(4), *yb.sub(3), *yb.sub(2), *yb.sub(1),
            ]);
            let mut acc = zero;
            for z in 0..4 {
                let q8v = _mm512_loadu_si512(yb.add(64 * z) as *const __m512i);
                let q8s = _mm512_mask_sub_epi8(q8v, kmasks[z], zero, q8v);
                let dp = _mm512_dpbusd_epi32(zero, mags[z], q8s);
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp, scalev[z]));
            }
            sumf[b] += dx * dy * _mm512_reduce_add_epi32(acc) as f32;
        }
    }
    for b in 0..B {
        out[b] = 0.125 * sumf[b];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn vec_dot_iq2s_q8k_avx512(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    use crate::tables::IQ2S_GRID;
    let nb = n / 256;
    let grid = IQ2S_GRID.as_ptr() as *const i64;
    let shifts32 = _mm256_setr_epi32(8, 6, 4, 2, 8, 6, 4, 2);
    let m300 = _mm256_set1_epi32(0x300);
    let zero = _mm512_setzero_si512();
    let mut sumf = 0f32;
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * 82);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let yb = y8.as_ptr().add(i * 292);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let d = dx * dy;
        let qs = xb.add(2);
        let qh = xb.add(2 + 64);
        let scales_p = xb.add(2 + 72);
        let mut acc = zero;

        for it in 0..4 {

            let idxlo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qs.add(8 * it) as *const __m128i));
            let g0 = *qh.add(2 * it) as u32;
            let g1 = *qh.add(2 * it + 1) as u32;
            let qhv = _mm256_setr_epi32(g0 as i32, g0 as i32, g0 as i32, g0 as i32, g1 as i32, g1 as i32, g1 as i32, g1 as i32);
            let hi = _mm256_and_si256(_mm256_sllv_epi32(qhv, shifts32), m300);
            let idx = _mm256_or_si256(idxlo, hi);
            let lat = _mm512_i32gather_epi64::<8>(idx, grid);

            let smask = std::ptr::read_unaligned(qs.add(32 + 8 * it) as *const u64);
            let q8v = _mm512_loadu_si512(yb.add(4 + 64 * it) as *const __m512i);
            let q8s = _mm512_mask_sub_epi8(q8v, smask, zero, q8v);
            let dp = _mm512_dpbusd_epi32(zero, lat, q8s);

            let s0 = *scales_p.add(2 * it) as u32;
            let s1 = *scales_p.add(2 * it + 1) as u32;
            let sa = 2 * (s0 & 0xf) as i32 + 1;
            let sb = 2 * ((s0 >> 4) & 0xf) as i32 + 1;
            let sc = 2 * (s1 & 0xf) as i32 + 1;
            let sd = 2 * ((s1 >> 4) & 0xf) as i32 + 1;
            let mut scv = [0i32; 16];
            scv[0..4].fill(sa);
            scv[4..8].fill(sb);
            scv[8..12].fill(sc);
            scv[12..16].fill(sd);
            let scalev = _mm512_loadu_si512(scv.as_ptr() as *const __m512i);
            acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp, scalev));
        }
        sumf += d * _mm512_reduce_add_epi32(acc) as f32;
    }
    0.125 * sumf
}

pub fn vec_dot_iq2xxs_q8k_best(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let lvl = *LEVEL.get_or_init(|| {
            let no512 = std::env::var("ZK_IQ2DOT_NO_512").is_ok();
            let novbmi = std::env::var("ZK_IQ2DOT_NO_VBMI").is_ok();
            if !novbmi && has_vbmi_iq2() {
                4
            } else if !no512 && has_avx512_iq2() {
                3
            } else if has_avx_vnni() {
                2
            } else if is_x86_feature_detected!("avx2") {
                1
            } else {
                0
            }
        });
        return unsafe {
            match lvl {
                4 => vec_dot_iq2xxs_q8k_vbmi(raw, y8, n),
                3 => vec_dot_iq2xxs_q8k_avx512(raw, y8, n),
                2 => vec_dot_iq2xxs_q8k_gather_dpwssd(raw, y8, n),
                1 => vec_dot_iq2xxs_q8k_avx2(raw, y8, n),
                _ => vec_dot_iq2xxs_q8k_scalar(raw, y8, n),
            }
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    vec_dot_iq2xxs_q8k_scalar(raw, y8, n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
pub unsafe fn vec_dot_iq2xxs_q8k_vbmi(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    use crate::tables::IQ2XXS_GRID16;
    let nb = n / 256;

    let t: [__m512i; 8] = [
        _mm512_loadu_si512(IQ2XXS_GRID16.as_ptr() as *const __m512i),
        _mm512_loadu_si512(IQ2XXS_GRID16.as_ptr().add(32) as *const __m512i),
        _mm512_loadu_si512(IQ2XXS_GRID16.as_ptr().add(64) as *const __m512i),
        _mm512_loadu_si512(IQ2XXS_GRID16.as_ptr().add(96) as *const __m512i),
        _mm512_loadu_si512(IQ2XXS_GRID16.as_ptr().add(128) as *const __m512i),
        _mm512_loadu_si512(IQ2XXS_GRID16.as_ptr().add(160) as *const __m512i),
        _mm512_loadu_si512(IQ2XXS_GRID16.as_ptr().add(192) as *const __m512i),
        _mm512_loadu_si512(IQ2XXS_GRID16.as_ptr().add(224) as *const __m512i),
    ];

    let mut gb = [0u8; 64];
    for g in 0..8 { for b in 0..4 { gb[g * 4 + b] = (g * 8 + b) as u8; } }
    let grid_gather = _mm512_loadu_si512(gb.as_ptr() as *const __m512i);

    let mut sw = [0u8; 64];
    for g in 0..8 { for b in 0..4 { sw[g * 4 + b] = (g * 8 + 4 + b) as u8; } }
    let sign_gather = _mm512_loadu_si512(sw.as_ptr() as *const __m512i);

    let mut mc = [0u8; 64];
    for q in 0..8 { for j in 0..8 { mc[q * 8 + j] = (2 * j) as u8; } }
    let msctrl = _mm512_loadu_si512(mc.as_ptr() as *const __m512i);

    let mut lutb = [0u8; 64];
    lutb[0] = 8; lutb[1] = 25; lutb[2] = 43; lutb[3] = 60;
    let maglut = _mm512_loadu_si512(lutb.as_ptr() as *const __m512i);

    let mut spread = [[0u8; 64]; 4];
    for z in 0..4 { for q in 0..8 {
        let e = 8 * z + q;
        for r in 0..8 { spread[z][q * 8 + r] = (2 * e + (r & 1)) as u8; }
    } }

    let mut sc = [0u8; 64];
    for e in 0..32 { sc[e] = (32 * ((e / 4) % 2) + 7 * (e % 4)) as u8; }
    let sctrl = _mm512_loadu_si512(sc.as_ptr() as *const __m512i);

    let mut sspread = [[0u8; 64]; 4];
    for z in 0..4 { for q in 0..8 {
        let e = 8 * z + q;
        for r in 0..8 { sspread[z][q * 8 + r] = e as u8; }
    } }

    let mut bc = [0u8; 64];
    for q in 0..8 { for j in 0..8 { bc[q * 8 + j] = j as u8; } }
    let bitctrl = _mm512_loadu_si512(bc.as_ptr() as *const __m512i);

    let c3 = _mm512_set1_epi8(3);
    let c1 = _mm512_set1_epi8(1);
    let c7f = _mm512_set1_epi8(0x7f);
    let zero = _mm512_setzero_si512();
    let mut accf = _mm512_setzero_ps();
    let mut sumf = 0f32;

    for i in 0..nb {
        let xb = raw.as_ptr().add(i * IQ2XXS_BLK);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let yb = y8.as_ptr().add(i * Q8K_BLK);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let d = dx * dy;
        let q8base = yb.add(4);

        let payload = _mm512_loadu_si512(xb.add(2) as *const __m512i);

        let gbytes = _mm512_permutexvar_epi8(grid_gather, payload);
        let gidx = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(gbytes));
        let p01 = _mm512_permutex2var_epi16(t[0], gidx, t[1]);
        let p23 = _mm512_permutex2var_epi16(t[2], gidx, t[3]);
        let p45 = _mm512_permutex2var_epi16(t[4], gidx, t[5]);
        let p67 = _mm512_permutex2var_epi16(t[6], gidx, t[7]);
        let hi = _mm512_srli_epi16(gidx, 6);
        let m1 = _mm512_cmpeq_epi16_mask(hi, _mm512_set1_epi16(1));
        let m2 = _mm512_cmpeq_epi16_mask(hi, _mm512_set1_epi16(2));
        let m3 = _mm512_cmpeq_epi16_mask(hi, _mm512_set1_epi16(3));
        let mut entries = p01;
        entries = _mm512_mask_blend_epi16(m1, entries, p23);
        entries = _mm512_mask_blend_epi16(m2, entries, p45);
        entries = _mm512_mask_blend_epi16(m3, entries, p67);

        let swords = _mm512_permutexvar_epi8(sign_gather, payload);
        let lanes7 = _mm512_and_si512(_mm512_multishift_epi64_epi8(sctrl, swords), c7f);

        let x1 = _mm512_xor_si512(lanes7, _mm512_and_si512(_mm512_srli_epi16(lanes7, 4), _mm512_set1_epi8(0x0f)));
        let x2 = _mm512_xor_si512(x1, _mm512_and_si512(_mm512_srli_epi16(x1, 2), _mm512_set1_epi8(0x03)));
        let x3 = _mm512_xor_si512(x2, _mm512_and_si512(_mm512_srli_epi16(x2, 1), _mm512_set1_epi8(0x01)));
        let parity = _mm512_and_si512(x3, c1);
        let signb = _mm512_or_si512(lanes7, _mm512_slli_epi16(parity, 7));

        let mut vacc = zero;
        for z in 0..4 {

            let sp = _mm512_loadu_si512(spread[z].as_ptr() as *const __m512i);
            let ebytes = _mm512_permutexvar_epi8(sp, entries);
            let codes = _mm512_and_si512(_mm512_multishift_epi64_epi8(msctrl, ebytes), c3);
            let mag = _mm512_permutexvar_epi8(codes, maglut);

            let ssp = _mm512_loadu_si512(sspread[z].as_ptr() as *const __m512i);
            let sb = _mm512_permutexvar_epi8(ssp, signb);
            let sbits = _mm512_and_si512(_mm512_multishift_epi64_epi8(bitctrl, sb), c1);
            let kmask = _mm512_cmpneq_epi8_mask(sbits, zero);

            let q8v = _mm512_loadu_si512(q8base.add(64 * z) as *const __m512i);
            let q8s = _mm512_mask_sub_epi8(q8v, kmask, zero, q8v);

            let dp = _mm512_dpbusd_epi32(zero, mag, q8s);

            let sa = 2 * ((*(xb.add(2 + 16 * z + 7)) >> 4) as i32) + 1;
            let sb2 = 2 * ((*(xb.add(2 + 16 * z + 15)) >> 4) as i32) + 1;
            let scalev = _mm512_mask_mov_epi32(_mm512_set1_epi32(sa), 0xFF00, _mm512_set1_epi32(sb2));
            let scaled = _mm512_mullo_epi32(dp, scalev);
            vacc = _mm512_add_epi32(vacc, scaled);
        }
        sumf += d * _mm512_reduce_add_epi32(vacc) as f32;
    }
    0.125 * sumf
}

pub const IQ2ST_BLK: usize = 106;

pub fn transcode_iq2s_row(src: &[u8], dst: &mut [u8], n: usize) {
    use crate::tables::IQ2S_GRID;
    let nb = n / 256;
    for i in 0..nb {
        let x = &src[i * 82..];
        let o = &mut dst[i * IQ2ST_BLK..];
        o[0] = x[0];
        o[1] = x[1];
        let qs = &x[2..2 + 64];
        let qh = &x[2 + 64..2 + 72];

        for e in 0..32 {
            let ib32 = e / 4;
            let l = e % 4;
            let idx = qs[ib32 * 4 + l] as usize | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
            let grid = IQ2S_GRID[idx].to_le_bytes();
            let mut u16v = 0u16;
            for j in 0..8 {
                let code = match grid[j] {
                    8 => 0u16,
                    25 => 1,
                    43 => 2,
                    _ => unreachable!("iq2s lattice byte"),
                };
                u16v |= code << (2 * j);
            }
            o[2 + 2 * e] = (u16v & 0xff) as u8;
            o[2 + 2 * e + 1] = (u16v >> 8) as u8;
        }

        o[66..98].copy_from_slice(&qs[32..64]);
        o[98..106].copy_from_slice(&x[2 + 72..2 + 80]);
    }
}

pub fn transcode_iq2xxs_row(src: &[u8], dst: &mut [u8], n: usize) {
    use crate::tables::{IQ2XXS_GRID, KSIGNS_IQ2XS};
    let nb = n / 256;
    for i in 0..nb {
        let x = &src[i * 66..];
        let o = &mut dst[i * IQ2ST_BLK..];
        o[0] = x[0];
        o[1] = x[1];
        let mut scales = [0u8; 8];
        for ib32 in 0..8 {
            let q = &x[2 + ib32 * 8..];
            let a0 = u32::from_le_bytes([q[0], q[1], q[2], q[3]]);
            let a1 = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
            let ls = (a1 >> 28) as u8;
            scales[ib32] = ls | (ls << 4);
            for l in 0..4 {
                let e = ib32 * 4 + l;
                let grid = IQ2XXS_GRID[((a0 >> (8 * l)) & 0xff) as usize].to_le_bytes();
                let mut u16v = 0u16;
                for j in 0..8 {
                    let code = match grid[j] {
                        8 => 0u16,
                        25 => 1,
                        43 => 2,
                        _ => unreachable!("iq2xxs lattice byte"),
                    };
                    u16v |= code << (2 * j);
                }
                o[2 + 2 * e] = (u16v & 0xff) as u8;
                o[2 + 2 * e + 1] = (u16v >> 8) as u8;
                o[66 + e] = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
            }
        }
        o[98..106].copy_from_slice(&scales);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
pub unsafe fn vec_dot_iq2st_q8k_vbmi(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = n / 256;

    let mut spread = [[0u8; 64]; 4];
    for z in 0..4 { for q in 0..8 {
        let e = 8 * z + q;
        for r in 0..8 { spread[z][q * 8 + r] = (2 * e + (r & 1)) as u8; }
    } }
    let sp: [__m512i; 4] = [
        _mm512_loadu_si512(spread[0].as_ptr() as *const __m512i),
        _mm512_loadu_si512(spread[1].as_ptr() as *const __m512i),
        _mm512_loadu_si512(spread[2].as_ptr() as *const __m512i),
        _mm512_loadu_si512(spread[3].as_ptr() as *const __m512i),
    ];

    let mut mc = [0u8; 64];
    for q in 0..8 { for j in 0..8 { mc[q * 8 + j] = (2 * j) as u8; } }
    let msctrl = _mm512_loadu_si512(mc.as_ptr() as *const __m512i);

    let mut lutb = [0u8; 64];
    lutb[0] = 8; lutb[1] = 25; lutb[2] = 43;
    let maglut = _mm512_loadu_si512(lutb.as_ptr() as *const __m512i);
    let c3 = _mm512_set1_epi8(3);
    let zero = _mm512_setzero_si512();
    let mut accf = _mm512_setzero_ps();
    let mut sumf = 0f32;

    for i in 0..nb {
        let xb = raw.as_ptr().add(i * IQ2ST_BLK);

        let pf = xb.add(4 * IQ2ST_BLK);
        _mm_prefetch(pf as *const i8, _MM_HINT_T0);
        _mm_prefetch(pf.add(64) as *const i8, _MM_HINT_T0);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let yb = y8.as_ptr().add(i * Q8K_BLK);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let d = dx * dy;
        let codes = _mm512_loadu_si512(xb.add(2) as *const __m512i);
        let scales_p = xb.add(98);
        let mut acc = zero;
        let shv = _mm512_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12);
        let nibmask = _mm512_set1_epi32(0xf);
        let one32 = _mm512_set1_epi32(1);
        for z in 0..4 {

            let ent = _mm512_permutexvar_epi8(sp[z], codes);
            let shifted = _mm512_multishift_epi64_epi8(msctrl, ent);
            let sel = _mm512_and_si512(shifted, c3);
            let mags = _mm512_permutexvar_epi8(sel, maglut);

            let smask = std::ptr::read_unaligned(xb.add(66 + 8 * z) as *const u64);
            let q8v = _mm512_loadu_si512(yb.add(4 + 64 * z) as *const __m512i);
            let q8s = _mm512_mask_sub_epi8(q8v, smask, zero, q8v);
            let dp = _mm512_dpbusd_epi32(zero, mags, q8s);

            let s01 = *scales_p.add(2 * z) as u32 | ((*scales_p.add(2 * z + 1) as u32) << 8);
            let bc = _mm512_set1_epi32(s01 as i32);
            let nib = _mm512_and_si512(_mm512_srlv_epi32(bc, shv), nibmask);
            let scalev = _mm512_add_epi32(_mm512_add_epi32(nib, nib), one32);
            acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp, scalev));
        }
        sumf += d * _mm512_reduce_add_epi32(acc) as f32;
    }
    0.125 * sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
pub unsafe fn vec_dot_iq2st_q8k_vbmi_batchn(raw: &[u8], y8s: &[*const u8], n: usize, outs: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = n / 256;
    let lanes = y8s.len();
    let mut spread = [[0u8; 64]; 4];
    for z in 0..4 { for q in 0..8 {
        let e = 8 * z + q;
        for r in 0..8 { spread[z][q * 8 + r] = (2 * e + (r & 1)) as u8; }
    } }
    let sp: [__m512i; 4] = [
        _mm512_loadu_si512(spread[0].as_ptr() as *const __m512i),
        _mm512_loadu_si512(spread[1].as_ptr() as *const __m512i),
        _mm512_loadu_si512(spread[2].as_ptr() as *const __m512i),
        _mm512_loadu_si512(spread[3].as_ptr() as *const __m512i),
    ];
    let mut mc = [0u8; 64];
    for q in 0..8 { for j in 0..8 { mc[q * 8 + j] = (2 * j) as u8; } }
    let msctrl = _mm512_loadu_si512(mc.as_ptr() as *const __m512i);
    let mut lutb = [0u8; 64];
    lutb[0] = 8; lutb[1] = 25; lutb[2] = 43;
    let maglut = _mm512_loadu_si512(lutb.as_ptr() as *const __m512i);
    let c3 = _mm512_set1_epi8(3);
    let zero = _mm512_setzero_si512();
    let mut accf = [_mm512_setzero_ps(); 8];
    let mut sumf = [0f32; 8];

    for i in 0..nb {
        let xb = raw.as_ptr().add(i * IQ2ST_BLK);
        let pf = xb.add(4 * IQ2ST_BLK);
        _mm_prefetch(pf as *const i8, _MM_HINT_T0);
        _mm_prefetch(pf.add(64) as *const i8, _MM_HINT_T0);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let codes = _mm512_loadu_si512(xb.add(2) as *const __m512i);
        let scales_p = xb.add(98);

        let mut scalevs = [zero; 4];
        let mut dys = [0f32; 8];
        for l in 0..lanes {
            let yb = y8s[l].add(i * Q8K_BLK);
            dys[l] = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        }

        let shv = _mm512_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12);
        let nibmask = _mm512_set1_epi32(0xf);
        let one32 = _mm512_set1_epi32(1);
        for z in 0..4 {
            let s01 = *scales_p.add(2 * z) as u32 | ((*scales_p.add(2 * z + 1) as u32) << 8);
            let bc = _mm512_set1_epi32(s01 as i32);
            let nib = _mm512_and_si512(_mm512_srlv_epi32(bc, shv), nibmask);
            scalevs[z] = _mm512_add_epi32(_mm512_add_epi32(nib, nib), one32);
        }
        let mut accs = [zero; 8];
        for z in 0..4 {
            let ent = _mm512_permutexvar_epi8(sp[z], codes);
            let shifted = _mm512_multishift_epi64_epi8(msctrl, ent);
            let sel = _mm512_and_si512(shifted, c3);
            let mags = _mm512_permutexvar_epi8(sel, maglut);
            let smask = std::ptr::read_unaligned(xb.add(66 + 8 * z) as *const u64);
            let scalev = scalevs[z];
            for l in 0..lanes {
                let yb = y8s[l].add(i * Q8K_BLK);
                let q8v = _mm512_loadu_si512(yb.add(4 + 64 * z) as *const __m512i);
                let q8s = _mm512_mask_sub_epi8(q8v, smask, zero, q8v);
                let dp = _mm512_dpbusd_epi32(zero, mags, q8s);
                accs[l] = _mm512_add_epi32(accs[l], _mm512_mullo_epi32(dp, scalev));
            }
        }
        for l in 0..lanes {
            sumf[l] += dx * dys[l] * _mm512_reduce_add_epi32(accs[l]) as f32;
        }
    }
    for l in 0..lanes {
        outs[l] = 0.125 * sumf[l];
    }
}
