
#![allow(clippy::missing_safety_doc)]

use zirkon_gguf::GgmlType;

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
    fp16_to_f32_scalar(bits)
}

fn fp16_to_f32_scalar(bits: u16) -> f32 {
    let sign = (bits >> 15) & 1;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = bits & 0x3ff;
    let v = if exp == 0 {
        mant as f32 * (2f32).powi(-24)
    } else if exp == 31 {
        if mant == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        (1.0 + mant as f32 / 1024.0) * (2f32).powi(exp - 15)
    };
    if sign == 1 { -v } else { v }
}

fn f32_to_fp16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    if exp == 0 { return sign; }
    if exp == 0xff { return sign | 0x7c00; }
    let e = exp - 127 + 15;
    if e >= 31 { return sign | 0x7c00; }
    if e <= 0 {
        if e < -10 { return sign; }
        let m = mant | 0x800000;
        let shift = (14 - e) as u32;
        let mut m16 = (m >> shift) as u16;
        if (m >> (shift - 1)) & 1 == 1 { m16 = m16.wrapping_add(1); }
        return sign | (m16 & 0x3ff);
    }
    let mut m16 = (mant >> 13) as u16;
    if (mant >> 12) & 1 == 1 {
        m16 = m16.wrapping_add(1);
        if m16 == 0x400 {
            m16 = 0;
            return sign | (((e + 1) as u16) << 10);
        }
    }
    sign | ((e as u16) << 10) | (m16 & 0x3ff)
}

pub fn quantize_q8_0_scalar(x: &[f32], out: &mut [u8]) {
    let nb = x.len() / 32;
    for ib in 0..nb {
        let blk = &x[ib * 32..ib * 32 + 32];
        let mut amax = 0f32;
        let mut vmax = 0f32;
        for &v in blk {
            if v.abs() > amax {
                amax = v.abs();
                vmax = v;
            }
        }
        let d = vmax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let base = ib * 34;
        out[base..base + 2].copy_from_slice(&f32_to_fp16(d).to_le_bytes());
        for j in 0..32 {
            let q = (blk[j] * id).round() as i32;
            out[base + 2 + j] = q.clamp(-127, 127) as i8 as u8;
        }
    }
}

pub fn quantize_q8_0(x: &[f32], out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::env::var("ZK_NO_AVX2QUANT").is_err() && is_x86_feature_detected!("avx2") {
            unsafe { quantize_q8_0_avx2(x, out) };
            return;
        }
    }
    quantize_q8_0_scalar(x, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_q8_0_avx2(x: &[f32], out: &mut [u8]) {
    use std::arch::x86_64::*;
    let nb = x.len() / 32;
    let sign_mask = _mm256_set1_ps(-0.0);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    let half = _mm256_set1_ps(0.5);
    let c127 = _mm256_set1_epi32(127);
    let cm127 = _mm256_set1_epi32(-127);
    for ib in 0..nb {
        let blk = x.as_ptr().add(ib * 32);
        let base = ib * 34;

        let v0 = _mm256_loadu_ps(blk);
        let v1 = _mm256_loadu_ps(blk.add(8));
        let v2 = _mm256_loadu_ps(blk.add(16));
        let v3 = _mm256_loadu_ps(blk.add(24));
        let mut vmaxv = _mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3));
        let mut vminv = _mm256_min_ps(_mm256_min_ps(v0, v1), _mm256_min_ps(v2, v3));
        let hmax = {
            let hi = _mm256_extractf128_ps(vmaxv, 1);
            let lo = _mm256_castps256_ps128(vmaxv);
            let m = _mm_max_ps(lo, hi);
            let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
            let m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
            _mm_cvtss_f32(m)
        };
        let hmin = {
            let hi = _mm256_extractf128_ps(vminv, 1);
            let lo = _mm256_castps256_ps128(vminv);
            let m = _mm_min_ps(lo, hi);
            let m = _mm_min_ps(m, _mm_movehl_ps(m, m));
            let m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 1));
            _mm_cvtss_f32(m)
        };
        let _ = &mut vmaxv;
        let _ = &mut vminv;
        let _ = abs_mask;

        let vmax = if hmax == -hmin && hmax != 0.0 {

            let xs = &x[ib * 32..ib * 32 + 32];
            let mut am = 0f32;
            let mut vm = 0f32;
            for &v in xs {
                if v.abs() > am {
                    am = v.abs();
                    vm = v;
                }
            }
            vm
        } else if hmax >= -hmin {
            hmax
        } else {
            hmin
        };
        let d = vmax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out[base..base + 2].copy_from_slice(&f32_to_fp16(d).to_le_bytes());
        let idv = _mm256_set1_ps(id);
        let mut q32 = [_mm256_setzero_si256(); 4];
        for (k, vv) in [v0, v1, v2, v3].iter().enumerate() {
            let xx = _mm256_mul_ps(*vv, idv);

            let h = _mm256_or_ps(_mm256_and_ps(xx, sign_mask), half);
            let t = _mm256_add_ps(xx, h);
            let ii = _mm256_cvttps_epi32(t);
            let ii = _mm256_min_epi32(_mm256_max_epi32(ii, cm127), c127);
            q32[k] = ii;
        }

        let p16a = _mm256_packs_epi32(q32[0], q32[1]);
        let p16b = _mm256_packs_epi32(q32[2], q32[3]);
        let p8 = _mm256_packs_epi16(p16a, p16b);
        let lo128 = _mm256_castsi256_si128(p8);
        let hi128 = _mm256_extracti128_si256(p8, 1);
        let first = _mm_unpacklo_epi32(lo128, hi128);
        let second = _mm_unpackhi_epi32(lo128, hi128);
        _mm_storeu_si128(out.as_mut_ptr().add(base + 2) as *mut __m128i, first);
        _mm_storeu_si128(out.as_mut_ptr().add(base + 18) as *mut __m128i, second);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mul_add_epi8(x: std::arch::x86_64::__m256i, y: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let ax = _mm256_sign_epi8(x, x);
    let sy = _mm256_sign_epi8(y, x);
    _mm256_maddubs_epi16(ax, sy)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_float_8(x: std::arch::x86_64::__m256) -> f32 {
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
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_iq4nl_q8_0(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    const KVALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
    let nb = n / 32;
    let values128 = _mm_loadu_si128(KVALUES.as_ptr() as *const __m128i);
    let m4b = _mm_set1_epi8(0x0f);
    let mone = _mm256_set1_epi16(1);
    let mut accum1 = _mm256_setzero_ps();
    let mut accum2 = _mm256_setzero_ps();
    let mut ib = 0usize;
    while ib + 1 < nb {
        let xb0 = raw.as_ptr().add(ib * 18);
        let xb1 = raw.as_ptr().add((ib + 1) * 18);
        let q4bits_1 = _mm_loadu_si128(xb0.add(2) as *const __m128i);
        let q4bits_2 = _mm_loadu_si128(xb1.add(2) as *const __m128i);
        let yb0 = y8.as_ptr().add(ib * 34);
        let yb1 = y8.as_ptr().add((ib + 1) * 34);
        let q8b_1 = _mm256_loadu_si256(yb0.add(2) as *const __m256i);
        let q8b_2 = _mm256_loadu_si256(yb1.add(2) as *const __m256i);
        let lo1 = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b));
        let hi1 = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b));
        let q4b_1 = _mm256_insertf128_si256(_mm256_castsi128_si256(lo1), hi1, 1);
        let lo2 = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b));
        let hi2 = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b));
        let q4b_2 = _mm256_insertf128_si256(_mm256_castsi128_si256(lo2), hi2, 1);
        let p16_1 = mul_add_epi8(q4b_1, q8b_1);
        let p16_2 = mul_add_epi8(q4b_2, q8b_2);
        let p_1 = _mm256_madd_epi16(p16_1, mone);
        let p_2 = _mm256_madd_epi16(p16_2, mone);
        let dx0 = fp16_to_fp32_pair(xb0);
        let dx1 = fp16_to_fp32_pair(xb1);
        let dy0 = fp16_to_fp32_pair(yb0);
        let dy1 = fp16_to_fp32_pair(yb1);
        accum1 = _mm256_fmadd_ps(_mm256_set1_ps(dy0 * dx0), _mm256_cvtepi32_ps(p_1), accum1);
        accum2 = _mm256_fmadd_ps(_mm256_set1_ps(dy1 * dx1), _mm256_cvtepi32_ps(p_2), accum2);
        ib += 2;
    }
    let mut sumf = hsum_float_8(_mm256_add_ps(accum1, accum2));
    while ib < nb {
        let xb = &raw[ib * 18..ib * 18 + 18];
        let yb = &y8[ib * 34..ib * 34 + 34];
        let dx = fp16_to_f32(u16::from_le_bytes([xb[0], xb[1]]));
        let dy = fp16_to_f32(u16::from_le_bytes([yb[0], yb[1]]));
        let d = dx * dy;
        let mut sumi = 0i32;
        for j in 0..16 {
            sumi += (yb[2 + j] as i8 as i32) * (KVALUES[(xb[2 + j] & 0xf) as usize] as i32);
            sumi += (yb[2 + 16 + j] as i8 as i32) * (KVALUES[(xb[2 + j] >> 4) as usize] as i32);
        }
        sumf += d * sumi as f32;
        ib += 1;
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn vec_dot_iq4nl_q8_0_vnni(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    const KVALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
    let nb = n / 32;
    let values128 = _mm_loadu_si128(KVALUES.as_ptr() as *const __m128i);
    let m4b = _mm_set1_epi8(0x0f);
    let mut accum1 = _mm256_setzero_ps();
    let mut accum2 = _mm256_setzero_ps();
    let mut ib = 0usize;
    while ib + 1 < nb {
        let xb0 = raw.as_ptr().add(ib * 18);
        let xb1 = raw.as_ptr().add((ib + 1) * 18);
        let q4bits_1 = _mm_loadu_si128(xb0.add(2) as *const __m128i);
        let q4bits_2 = _mm_loadu_si128(xb1.add(2) as *const __m128i);
        let yb0 = y8.as_ptr().add(ib * 34);
        let yb1 = y8.as_ptr().add((ib + 1) * 34);
        let q8b_1 = _mm256_loadu_si256(yb0.add(2) as *const __m256i);
        let q8b_2 = _mm256_loadu_si256(yb1.add(2) as *const __m256i);
        let lo1 = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b));
        let hi1 = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b));
        let q4b_1 = _mm256_insertf128_si256(_mm256_castsi128_si256(lo1), hi1, 1);
        let lo2 = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b));
        let hi2 = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b));
        let q4b_2 = _mm256_insertf128_si256(_mm256_castsi128_si256(lo2), hi2, 1);
        let ax1 = _mm256_sign_epi8(q4b_1, q4b_1);
        let sy1 = _mm256_sign_epi8(q8b_1, q4b_1);
        let ax2 = _mm256_sign_epi8(q4b_2, q4b_2);
        let sy2 = _mm256_sign_epi8(q8b_2, q4b_2);
        let p_1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax1, sy1);
        let p_2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax2, sy2);
        let dx0 = fp16_pair_hw(xb0);
        let dx1 = fp16_pair_hw(xb1);
        let dy0 = fp16_pair_hw(yb0);
        let dy1 = fp16_pair_hw(yb1);
        accum1 = _mm256_fmadd_ps(_mm256_set1_ps(dy0 * dx0), _mm256_cvtepi32_ps(p_1), accum1);
        accum2 = _mm256_fmadd_ps(_mm256_set1_ps(dy1 * dx1), _mm256_cvtepi32_ps(p_2), accum2);
        ib += 2;
    }
    let mut sumf = hsum_float_8(_mm256_add_ps(accum1, accum2));
    while ib < nb {
        let xb = &raw[ib * 18..ib * 18 + 18];
        let yb = &y8[ib * 34..ib * 34 + 34];
        let dx = fp16_to_f32(u16::from_le_bytes([xb[0], xb[1]]));
        let dy = fp16_to_f32(u16::from_le_bytes([yb[0], yb[1]]));
        let d = dx * dy;
        let mut sumi = 0i32;
        for j in 0..16 {
            sumi += (yb[2 + j] as i8 as i32) * (KVALUES[(xb[2 + j] & 0xf) as usize] as i32);
            sumi += (yb[2 + 16 + j] as i8 as i32) * (KVALUES[(xb[2 + j] >> 4) as usize] as i32);
        }
        sumf += d * sumi as f32;
        ib += 1;
    }
    sumf
}

#[inline]
unsafe fn fp16_to_fp32_pair(p: *const u8) -> f32 {
    fp16_to_f32(u16::from_le_bytes([*p, *p.add(1)]))
}

#[cfg(target_arch = "x86_64")]

#[cfg(target_arch = "x86_64")]
pub fn has_vnni() -> bool {
    static mut CACHE: i8 = -1;
    unsafe {
        let c = CACHE;
        if c >= 0 {
            return c == 1;
        }
        let v = std::arch::is_x86_feature_detected!("avxvnni") && std::arch::is_x86_feature_detected!("f16c");
        CACHE = v as i8;
        v
    }
}

#[inline]
unsafe fn fp16_pair_hw(p: *const u8) -> f32 {
    use std::arch::x86_64::*;
    let bits = u16::from_le_bytes([*p, *p.add(1)]) as i32;
    let h = _mm_cvtsi32_si128(bits);
    _mm_cvtss_f32(_mm_cvtph_ps(h))
}

pub fn matvec_row_fast(ty: GgmlType, raw: &[u8], n: usize, y8_0: &[u8]) -> f32 {
    match ty {
        GgmlType::Iq4Nl => {
            #[cfg(target_arch = "x86_64")]
            {
                if has_vnni() {
                    return unsafe { vec_dot_iq4nl_q8_0_vnni(raw, y8_0, n) };
                }
                if is_x86_feature_detected!("avx2") {
                    return unsafe { vec_dot_iq4nl_q8_0(raw, y8_0, n) };
                }
            }
            panic!("avx2 required")
        }
        GgmlType::Q4K => {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") {
                    return unsafe { vec_dot_q4k_q8k(raw, y8_0, n) };
                }
            }
            panic!("avx2 required")
        }
        GgmlType::Iq4Xs => {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") {
                    return unsafe { vec_dot_iq4xs_q8k(raw, y8_0, n) };
                }
            }
            panic!("avx2 required")
        }
        GgmlType::Q6K => {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") {
                    return unsafe { vec_dot_q6k_q8k(raw, y8_0, n) };
                }
            }
            panic!("avx2 required")
        }
        GgmlType::Iq2Xxs => {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") {
                    return unsafe { crate::iq2dot::vec_dot_iq2xxs_q8k_best(raw, y8_0, n) };
                }
            }
            panic!("avx2 required")
        }
        GgmlType::Iq3Xxs => {
            #[cfg(target_arch = "x86_64")]
            {
                if has_vnni() && std::env::var("ZK_VNNIQ3").is_ok() {
                    return unsafe { vec_dot_iq3xxs_q8k_gather_vnni(raw, y8_0, n) };
                }
                if is_x86_feature_detected!("avx2") {

                    return unsafe { vec_dot_iq3xxs_q8k_gather(raw, y8_0, n) };
                }
            }
            panic!("avx2 required")
        }
        GgmlType::Iq2S => {
            #[cfg(target_arch = "x86_64")]
            {
                if crate::iq2dot::has_avx512_iq2() && std::env::var("ZK_IQ2S_NO_512").is_err() {
                    return unsafe { crate::iq2dot::vec_dot_iq2s_q8k_avx512(raw, y8_0, n) };
                }
                if is_x86_feature_detected!("avx2") {
                    return unsafe { vec_dot_iq2s_q8k(raw, y8_0, n) };
                }
            }
            panic!("avx2 required")
        }
        GgmlType::Iq3S => {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") {
                    return unsafe { vec_dot_iq3s_q8k(raw, y8_0, n) };
                }
            }
            panic!("avx2 required")
        }
        GgmlType::Q5K => {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") {
                    return unsafe { vec_dot_q5k_q8k(raw, y8_0, n) };
                }
            }
            panic!("avx2 required")
        }
        GgmlType::Q2K => {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") {
                    return unsafe { vec_dot_q2k_q8k(raw, y8_0, n) };
                }
            }
            panic!("avx2 required")
        }
        other => panic!("fast kernel not implemented for {other:?}"),
    }
}

static KEVEN_SIGNS: std::sync::OnceLock<[i8; 1024]> = std::sync::OnceLock::new();

fn keven_signs() -> &'static [i8; 1024] {
    KEVEN_SIGNS.get_or_init(|| {
        let mut t = [1i8; 1024];
        for p in 0..128 {
            for j in 0..8 {
                if crate::tables::KSIGNS_IQ2XS[p] & (1 << j) != 0 {
                    t[p * 8 + j] = -1;
                }
            }
        }
        t
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn quantize_q8_k_avx2(x: &[f32], out: &mut [u8]) {
    use std::arch::x86_64::*;
    let nb = x.len() / 256;
    let sign_mask = _mm256_set1_ps(-0.0);
    for i in 0..nb {
        let blk = x.as_ptr().add(i * 256);
        let base = i * 292;

        let mut vmaxv = _mm256_set1_ps(f32::MIN);
        let mut vminv = _mm256_set1_ps(f32::MAX);
        for j in (0..256).step_by(32) {
            for k in 0..4 {
                let v = _mm256_loadu_ps(blk.add(j + k * 8));
                vmaxv = _mm256_max_ps(vmaxv, v);
                vminv = _mm256_min_ps(vminv, v);
            }
        }

        let hmax = {
            let hi = _mm256_extractf128_ps(vmaxv, 1);
            let lo = _mm256_castps256_ps128(vmaxv);
            let m = _mm_max_ps(lo, hi);
            let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
            let m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
            _mm_cvtss_f32(m)
        };
        let hmin = {
            let hi = _mm256_extractf128_ps(vminv, 1);
            let lo = _mm256_castps256_ps128(vminv);
            let m = _mm_min_ps(lo, hi);
            let m = _mm_min_ps(m, _mm_movehl_ps(m, m));
            let m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 1));
            _mm_cvtss_f32(m)
        };
        let (amax, vmax) = if hmax >= -hmin { (hmax, hmax) } else { (-hmin, hmin) };
        if amax == 0.0 {
            out[base..base + 292].fill(0);
            continue;
        }
        let iscale = -127.0 / vmax;
        let d = 1.0 / iscale;
        out[base..base + 4].copy_from_slice(&d.to_le_bytes());
        let isv = _mm256_set1_ps(iscale);
        let half = _mm256_set1_ps(0.5);
        let mut qsbytes = [0u8; 256];
        for j in (0..256).step_by(32) {
            let mut q32 = [_mm256_setzero_si256(); 4];
            for k in 0..4 {
                let v = _mm256_loadu_ps(blk.add(j + k * 8));
                let x = _mm256_mul_ps(v, isv);

                let h = _mm256_or_ps(_mm256_and_ps(x, sign_mask), half);
                let t = _mm256_add_ps(x, h);
                let ii = _mm256_cvttps_epi32(t);

                let ii = _mm256_min_epi32(ii, _mm256_set1_epi32(127));
                q32[k] = ii;
            }

            let p16a = _mm256_packs_epi32(q32[0], q32[1]);
            let p16b = _mm256_packs_epi32(q32[2], q32[3]);
            let p8 = _mm256_packs_epi16(p16a, p16b);

            let lo128 = _mm256_castsi256_si128(p8);
            let hi128 = _mm256_extracti128_si256(p8, 1);
            let first = _mm_unpacklo_epi32(lo128, hi128);
            let second = _mm_unpackhi_epi32(lo128, hi128);
            _mm_storeu_si128(qsbytes.as_mut_ptr().add(j) as *mut __m128i, first);
            _mm_storeu_si128(qsbytes.as_mut_ptr().add(j + 16) as *mut __m128i, second);
        }

        out[base + 4..base + 4 + 256].copy_from_slice(&qsbytes);

        let mut bsums = [0i16; 16];
        for g in 0..16 {
            let v = _mm_loadu_si128(qsbytes.as_ptr().add(g * 16) as *const __m128i);

            let lo = _mm_cvtepi8_epi16(v);
            let hi = _mm_cvtepi8_epi16(_mm_srli_si128(v, 8));
            let sum16 = _mm_add_epi16(lo, hi);
            let mut acc = _mm_add_epi16(sum16, _mm_srli_si128(sum16, 8));
            acc = _mm_add_epi16(acc, _mm_srli_si128(acc, 4));
            acc = _mm_add_epi16(acc, _mm_srli_si128(acc, 2));
            bsums[g] = _mm_extract_epi16(acc, 0) as i16;
        }
        for g in 0..16 {
            let sb = bsums[g].to_le_bytes();
            out[base + 4 + 256 + g * 2] = sb[0];
            out[base + 4 + 256 + g * 2 + 1] = sb[1];
        }
    }

    let _ = (x, out);
}

pub fn quantize_q8_k_scalar_ref(x: &[f32], out: &mut [u8]) {
    let nb = x.len() / 256;
    for i in 0..nb {
        let blk = &x[i * 256..i * 256 + 256];
        let mut amax = 0f32;
        let mut vmax = 0f32;
        for &v in blk {
            if v.abs() > amax {
                amax = v.abs();
                vmax = v;
            }
        }
        let base = i * 292;
        if amax == 0.0 {
            out[base..base + 292].fill(0);
            continue;
        }
        let iscale = -127.0 / vmax;
        let d = 1.0 / iscale;
        out[base..base + 4].copy_from_slice(&d.to_le_bytes());
        let mut qs = [0i8; 256];
        for j in 0..256 {
            let v = (iscale * blk[j]).round() as i32;
            qs[j] = v.min(127) as i8;
        }
        for j in 0..256 {
            out[base + 4 + j] = qs[j] as u8;
        }
        for g in 0..16 {
            let mut sum = 0i32;
            for ii in 0..16 {
                sum += qs[g * 16 + ii] as i32;
            }
            let sb = (sum as i16).to_le_bytes();
            out[base + 4 + 256 + g * 2] = sb[0];
            out[base + 4 + 256 + g * 2 + 1] = sb[1];
        }
    }
}

pub fn quantize_q8_k(x: &[f32], out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::env::var("ZK_NO_AVX2_QUANT").is_err() && is_x86_feature_detected!("avx2") && x.len() % 256 == 0 {
            unsafe { quantize_q8_k_avx2(x, out) };
            return;
        }
    }
    quantize_q8_k_scalar_ref(x, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_iq3xxs_q8k(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    use crate::tables::IQ3XXS_GRID;
    let nb = n / 256;
    let signs64 = keven_signs().as_ptr() as *const u64;
    let mut accumf = _mm256_setzero_ps();
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * 98);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let yb = y8.as_ptr().add(i * 292);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let d = dx * dy;
        let mut q3 = xb.add(2);
        let mut gas = xb.add(2 + 64);
        let mut q8 = yb.add(4);
        let mut sumi1 = _mm256_setzero_si256();
        let mut sumi2 = _mm256_setzero_si256();
        for _ib32 in (0..8).step_by(2) {
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);
            let g = |k: usize| IQ3XXS_GRID[*q3.add(k) as usize] as i32;
            let q2_1 = _mm256_set_epi32(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
            q3 = q3.add(8);
            let g = |k: usize| IQ3XXS_GRID[*q3.add(k) as usize] as i32;
            let q2_2 = _mm256_set_epi32(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
            q3 = q3.add(8);
            let aux0 = u32::from_le_bytes([*gas, *gas.add(1), *gas.add(2), *gas.add(3)]);
            let aux1 = u32::from_le_bytes([*gas.add(4), *gas.add(5), *gas.add(6), *gas.add(7)]);
            gas = gas.add(8);
            let sg = |a: u32, sh: u32| *signs64.add(((a >> sh) & 127) as usize) as i64;
            let s2_1 = _mm256_set_epi64x(sg(aux0, 21), sg(aux0, 14), sg(aux0, 7), sg(aux0, 0));
            let s2_2 = _mm256_set_epi64x(sg(aux1, 21), sg(aux1, 14), sg(aux1, 7), sg(aux1, 0));
            let q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            let q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            let dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            let dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            let ls1 = (aux0 >> 28) as i16;
            let ls2 = (aux1 >> 28) as i16;
            let p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2 * ls1 + 1));
            let p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2 * ls2 + 1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    0.25 * hsum_float_8(accumf)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "bmi2")]
pub unsafe fn vec_dot_iq2xxs_q8k(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    use crate::tables::IQ2XXS_GRID;
    let nb = n / 256;
    let signs64 = keven_signs().as_ptr() as *const u64;
    let mut accumf = _mm256_setzero_ps();
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * 66);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let yb = y8.as_ptr().add(i * 292);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let d = dx * dy;
        let mut q2 = xb.add(2);
        let mut q8 = yb.add(4);
        let mut sumi1 = _mm256_setzero_si256();
        let mut sumi2 = _mm256_setzero_si256();
        for _ib32 in (0..8).step_by(2) {
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);
            let a0 = u32::from_le_bytes([*q2, *q2.add(1), *q2.add(2), *q2.add(3)]);
            let a1 = u32::from_le_bytes([*q2.add(4), *q2.add(5), *q2.add(6), *q2.add(7)]);
            let a2 = u32::from_le_bytes([*q2.add(8), *q2.add(9), *q2.add(10), *q2.add(11)]);
            let a3 = u32::from_le_bytes([*q2.add(12), *q2.add(13), *q2.add(14), *q2.add(15)]);
            q2 = q2.add(16);
            let gb = |w: u32, k: u32| IQ2XXS_GRID[((w >> (8 * k)) & 0xff) as usize] as i64;
            let q2_1 = _mm256_set_epi64x(gb(a0, 3), gb(a0, 2), gb(a0, 1), gb(a0, 0));
            let q2_2 = _mm256_set_epi64x(gb(a2, 3), gb(a2, 2), gb(a2, 1), gb(a2, 0));

            let sg = |a: u32, sh: u32| -> i64 {
                let x = (a >> sh) & 127;
                let bits = x | ((x.count_ones() & 1) << 7);
                (_pdep_u64(bits as u64, 0x8080808080808080u64) | 0x0101010101010101u64) as i64
            };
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
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    0.125 * hsum_float_8(accumf)
}

pub fn vec_dot_iq2xxs_q8k_scalar(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use crate::tables::IQ2XXS_GRID;
    let nb = n / 256;
    let mut acc = 0f64;
    for i in 0..nb {
        let xb = i * 66;
        let dx = fp16_to_f32(u16::from_le_bytes([raw[xb], raw[xb + 1]]));
        let yb = i * 292;
        let dy = f32::from_le_bytes([y8[yb], y8[yb + 1], y8[yb + 2], y8[yb + 3]]);
        let mut sumi = 0i64;
        for g in 0..8u32 {

            let pair = (g / 2) as usize;
            let first = g % 2 == 0;
            let base = xb + 2 + pair * 16 + if first { 0 } else { 8 };
            let gw = u32::from_le_bytes([raw[base], raw[base + 1], raw[base + 2], raw[base + 3]]);
            let sw = u32::from_le_bytes([raw[base + 4], raw[base + 5], raw[base + 6], raw[base + 7]]);
            let ls = (sw >> 28) as i64;
            let scale = 2 * ls + 1;
            let mut dot = 0i64;
            for lane in 0..4u32 {
                let idx = ((gw >> (8 * lane)) & 0xff) as usize;
                let grid = IQ2XXS_GRID[idx];
                let signw = ((sw >> (7 * lane)) & 127) as usize;
                let signs = crate::simd::keven_signs_u64(signw);
                for v in 0..8u32 {
                    let qv = ((grid >> (8 * v)) & 0xff) as i64;
                    let sgn = if (signs >> v) & 1 == 1 { -1i64 } else { 1i64 };
                    let pos = (g * 32 + lane * 8 + v) as usize;
                    let act = y8[yb + 4 + pos] as i8 as i64;
                    dot += qv * sgn * act;
                }
            }
            sumi += dot * scale;
        }
        acc += (dx * dy) as f64 * sumi as f64;
    }
    (0.125 * acc) as f32
}

pub fn keven_signs_u64(idx: usize) -> u64 {
    let t = keven_signs();
    let mut out = 0u64;
    for v in 0..8 {
        if t[idx * 8 + v] == -1 {
            out |= 1 << v;
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_iq2xxs_q8k_batch4(raw: &[u8], y8s: &[&[u8]; 4], n: usize, out: &mut [f32; 4]) {
    vec_dot_iq2xxs_q8k_batchn::<4>(raw, y8s, n, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_iq2xxs_q8k_batchn<const B: usize>(raw: &[u8], y8s: &[&[u8]; B], n: usize, out: &mut [f32; B]) {

    use std::arch::x86_64::*;
    use crate::tables::IQ2XXS_GRID;
    let nb = n / 256;
    let signs64 = keven_signs().as_ptr() as *const u64;
    let mut accumf = [_mm256_setzero_ps(); B];
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * 66);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let mut q2 = xb.add(2);
        let mut q8p: [*const u8; B] = core::array::from_fn(|b| y8s[b].as_ptr().add(i * 292 + 4));
        let mut sumi = [[_mm256_setzero_si256(); 2]; B];
        for _ib32 in (0..8).step_by(2) {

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
            let ls1 = (a1 >> 28) as i16;
            let ls2 = (a3 >> 28) as i16;
            let sc1 = _mm256_set1_epi16(2 * ls1 + 1);
            let sc2 = _mm256_set1_epi16(2 * ls2 + 1);

            for b in 0..B {
                let q8_1 = _mm256_loadu_si256(q8p[b] as *const __m256i);
                let q8_2 = _mm256_loadu_si256(q8p[b].add(32) as *const __m256i);
                q8p[b] = q8p[b].add(64);
                let q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
                let q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
                let dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
                let dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
                let p1 = _mm256_madd_epi16(dot1, sc1);
                let p2 = _mm256_madd_epi16(dot2, sc2);
                sumi[b][0] = _mm256_add_epi32(sumi[b][0], p1);
                sumi[b][1] = _mm256_add_epi32(sumi[b][1], p2);
            }
        }
        for b in 0..B {
            let yb = y8s[b].as_ptr().add(i * 292);
            let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
            let d = dx * dy;
            let isum = _mm256_add_epi32(sumi[b][0], sumi[b][1]);
            accumf[b] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(isum), accumf[b]);
        }
    }
    for b in 0..B {
        out[b] = 0.125 * hsum_float_8(accumf[b]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]

#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q2k_q8k(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    const SHUFFLE: [u8; 128] = {
        let mut t = [0u8; 128];
        let mut group = 0usize;
        while group < 4 {
            let lo = (4 * group) as u8;
            let hi = lo + 1;
            let half = lo + 2;
            let hih = lo + 3;
            let mut i = 0;
            while i < 8 {
                t[group * 32 + i * 2] = lo;
                t[group * 32 + i * 2 + 1] = hi;
                t[group * 32 + 16 + i * 2] = half;
                t[group * 32 + 16 + i * 2 + 1] = hih;
                i += 1;
            }
            group += 1;
        }
        t
    };
    let nb = n / 256;
    let m3 = _mm256_set1_epi8(3);
    let m4 = _mm_set1_epi8(0xF);
    let mut acc = _mm256_setzero_ps();
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * 84);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb.add(80), *xb.add(81)]));
        let dminx = fp16_to_f32(u16::from_le_bytes([*xb.add(82), *xb.add(83)]));
        let yb = y8.as_ptr().add(i * 292);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let d = dy * dx;
        let dmin = -dy * dminx;

        let mut q2 = xb.add(16);
        let mut q8 = yb.add(4);

        let mins_and_scales = _mm_loadu_si128(xb as *const __m128i);
        let scales8 = _mm_and_si128(mins_and_scales, m4);
        let mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
        let mins = _mm256_cvtepi8_epi16(mins8);
        let bsums = _mm256_loadu_si256(yb.add(4 + 256) as *const __m256i);
        let prod = _mm256_madd_epi16(mins, bsums);
        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&dmin), _mm256_cvtepi32_ps(prod), acc);

        let all_scales = _mm256_cvtepi8_epi16(scales8);
        let l_scales = _mm256_castsi256_si128(all_scales);
        let h_scales = _mm256_extracti128_si256(all_scales, 1);
        let scales = [
            _mm256_inserti128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1),
            _mm256_inserti128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1),
        ];

        let mut sumi = _mm256_setzero_si256();
        for j in 0..2 {
            let q2bits = _mm256_loadu_si256(q2 as *const __m256i);
            q2 = q2.add(32);
            let q8_0 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);
            let q8_3 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);

            let q2_0 = _mm256_and_si256(q2bits, m3);
            let q2_1 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2), m3);
            let q2_2 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 4), m3);
            let q2_3 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 6), m3);

            let mut p0 = _mm256_maddubs_epi16(q2_0, q8_0);
            let mut p1 = _mm256_maddubs_epi16(q2_1, q8_1);
            let mut p2 = _mm256_maddubs_epi16(q2_2, q8_2);
            let mut p3 = _mm256_maddubs_epi16(q2_3, q8_3);

            let sh = |k: usize| _mm256_loadu_si256(SHUFFLE.as_ptr().add(k * 32) as *const __m256i);
            p0 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh(0)), p0);
            p1 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh(1)), p1);
            p2 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh(2)), p2);
            p3 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh(3)), p3);

            p0 = _mm256_add_epi32(p0, p1);
            p2 = _mm256_add_epi32(p2, p3);
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p2));
        }
        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum_float_8(acc)
}

pub unsafe fn vec_dot_iq2s_q8k(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    use crate::tables::IQ2S_GRID;
    const K_MASK1: [u8; 32] = [
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,
    ];
    const K_MASK2: [u8; 32] = [
        1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
    ];
    const K_SHUFFLE: [u8; 256] = {
        let mut t = [0u8; 256];
        let mut i = 0;
        while i < 8 {
            let mut j = 0;
            while j < 32 {
                t[i * 32 + j] = (2 * i + (j % 2)) as u8;
                j += 1;
            }
            i += 1;
        }
        t
    };
    let nb = n / 256;
    let m4 = _mm_set1_epi8(0xf);
    let m1 = _mm_set1_epi8(1);
    let mask1 = _mm256_loadu_si256(K_MASK1.as_ptr() as *const __m256i);
    let mask2 = _mm256_loadu_si256(K_MASK2.as_ptr() as *const __m256i);
    let mut accumf = _mm256_setzero_ps();
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * 82);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let yb = y8.as_ptr().add(i * 292);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let d = dx * dy;
        let mut qs = xb.add(2);
        let qh = xb.add(2 + 64);
        let mut signs = xb.add(2 + 32) as *const u16;
        let scales_p = xb.add(2 + 64 + 8);
        let mut q8 = yb.add(4);
        let aux64 = u64::from_le_bytes([
            *scales_p, *scales_p.add(1), *scales_p.add(2), *scales_p.add(3),
            *scales_p.add(4), *scales_p.add(5), *scales_p.add(6), *scales_p.add(7),
        ]);
        let sc_lo = _mm_set_epi64x((aux64 >> 4) as i64, aux64 as i64);
        let scales8 = _mm_add_epi8(_mm_slli_epi16(_mm_and_si128(sc_lo, m4), 1), m1);
        let scales16 = _mm256_cvtepi8_epi16(scales8);
        let mut sumi1 = _mm256_setzero_si256();
        let mut sumi2 = _mm256_setzero_si256();
        let mut ib32 = 0usize;
        while ib32 < 8 {
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);
            let qh0 = *qh.add(ib32) as i32;
            let qh1 = *qh.add(ib32 + 1) as i32;

            let shifts = _mm_setr_epi32(8, 6, 4, 2);
            let m300 = _mm_set1_epi32(0x300);
            let grid = IQ2S_GRID.as_ptr() as *const i64;
            let qsa = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(i32::from_le_bytes([*qs, *qs.add(1), *qs.add(2), *qs.add(3)])));
            let idx1 = _mm_or_si128(qsa, _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32(qh0), shifts), m300));
            let q2_1 = _mm256_i32gather_epi64(grid, idx1, 8);
            let qsb = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(i32::from_le_bytes([*qs.add(4), *qs.add(5), *qs.add(6), *qs.add(7)])));
            let idx2 = _mm_or_si128(qsb, _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32(qh1), shifts), m300));
            let q2_2 = _mm256_i32gather_epi64(grid, idx2, 8);
            qs = qs.add(8);
            let s0 = *signs as u32 | ((*signs.add(1) as u32) << 16);
            let s1 = *signs.add(2) as u32 | ((*signs.add(3) as u32) << 16);
            signs = signs.add(4);
            let mut aux256 = _mm256_set1_epi32(s0 as i32);
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
            let s2_1 = _mm256_cmpeq_epi8(aux256, mask2);
            let q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);
            let mut aux256b = _mm256_set1_epi32(s1 as i32);
            aux256b = _mm256_and_si256(_mm256_shuffle_epi8(aux256b, mask1), mask2);
            let s2_2 = _mm256_cmpeq_epi8(aux256b, mask2);
            let q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);
            let dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            let dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            let shuf1 = _mm256_loadu_si256(K_SHUFFLE.as_ptr().add(ib32 * 32) as *const __m256i);
            let shuf2 = _mm256_loadu_si256(K_SHUFFLE.as_ptr().add((ib32 + 1) * 32) as *const __m256i);
            let p1 = _mm256_madd_epi16(dot1, _mm256_shuffle_epi8(scales16, shuf1));
            let p2 = _mm256_madd_epi16(dot2, _mm256_shuffle_epi8(scales16, shuf2));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
            ib32 += 2;
        }
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    0.125 * hsum_float_8(accumf)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_iq3s_q8k(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    use crate::tables::IQ3S_GRID;
    const K_MASK1: [u8; 32] = [
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,
    ];
    const K_MASK2: [u8; 32] = [
        1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
    ];
    let nb = n / 256;
    let mask1 = _mm256_loadu_si256(K_MASK1.as_ptr() as *const __m256i);
    let mask2 = _mm256_loadu_si256(K_MASK2.as_ptr() as *const __m256i);
    let idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
    let idx_mask = _mm256_set1_epi32(256);
    let mut accumf = _mm256_setzero_ps();
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * 110);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let yb = y8.as_ptr().add(i * 292);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let d = dx * dy;
        let mut qs = xb.add(2);
        let qh = xb.add(2 + 64);
        let mut signs = xb.add(2 + 64 + 8) as *const u16;
        let scales_p = xb.add(2 + 64 + 8 + 32);
        let mut q8 = yb.add(4);
        let mut sumi1 = _mm256_setzero_si256();
        let mut sumi2 = _mm256_setzero_si256();
        let mut ib32 = 0usize;
        while ib32 < 8 {
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);

            let qs128 = _mm_loadu_si128(qs as *const __m128i);
            qs = qs.add(16);
            let idx_l = _mm256_cvtepu8_epi16(qs128);
            let mut v0 = _mm256_set1_epi32(*qh.add(ib32) as i32);
            let mut v1 = _mm256_set1_epi32(*qh.add(ib32 + 1) as i32);
            v0 = _mm256_and_si256(_mm256_sllv_epi32(v0, idx_shift), idx_mask);
            v1 = _mm256_and_si256(_mm256_sllv_epi32(v1, idx_shift), idx_mask);
            v0 = _mm256_or_si256(v0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(idx_l)));
            v1 = _mm256_or_si256(v1, _mm256_cvtepi16_epi32(_mm256_extractf128_si256(idx_l, 1)));

            let mut idxbuf0 = [0i32; 8];
            let mut idxbuf1 = [0i32; 8];
            _mm256_storeu_si256(idxbuf0.as_mut_ptr() as *mut __m256i, v0);
            _mm256_storeu_si256(idxbuf1.as_mut_ptr() as *mut __m256i, v1);
            let gr = |ix: i32| IQ3S_GRID[ix as usize] as i32;
            let q2_1 = _mm256_set_epi32(
                gr(idxbuf0[7]), gr(idxbuf0[6]), gr(idxbuf0[5]), gr(idxbuf0[4]),
                gr(idxbuf0[3]), gr(idxbuf0[2]), gr(idxbuf0[1]), gr(idxbuf0[0]),
            );
            let q2_2 = _mm256_set_epi32(
                gr(idxbuf1[7]), gr(idxbuf1[6]), gr(idxbuf1[5]), gr(idxbuf1[4]),
                gr(idxbuf1[3]), gr(idxbuf1[2]), gr(idxbuf1[1]), gr(idxbuf1[0]),
            );
            let s0 = *signs as u32 | ((*signs.add(1) as u32) << 16);
            let s1 = *signs.add(2) as u32 | ((*signs.add(3) as u32) << 16);
            signs = signs.add(4);
            let mut aux256 = _mm256_set1_epi32(s0 as i32);
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
            let s2_1 = _mm256_cmpeq_epi8(aux256, mask2);
            let q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);
            let mut aux256b = _mm256_set1_epi32(s1 as i32);
            aux256b = _mm256_and_si256(_mm256_shuffle_epi8(aux256b, mask1), mask2);
            let s2_2 = _mm256_cmpeq_epi8(aux256b, mask2);
            let q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);
            let dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            let dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            let ls1 = (*scales_p.add(ib32 / 2) & 0xf) as i16;
            let ls2 = (*scales_p.add(ib32 / 2) >> 4) as i16;
            let p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2 * ls1 + 1));
            let p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2 * ls2 + 1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
            ib32 += 2;
        }
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    hsum_float_8(accumf)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q5k_q8k(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    const K_SHUFFLE: [u8; 256] = {
        let mut t = [0u8; 256];
        let mut i = 0;
        while i < 8 {
            let mut j = 0;
            while j < 32 {
                t[i * 32 + j] = (2 * i + (j % 2)) as u8;
                j += 1;
            }
            i += 1;
        }
        t
    };
    let kmask1: u32 = 0x3f3f3f3f;
    let kmask2: u32 = 0x0f0f0f0f;
    let kmask3: u32 = 0x03030303;
    let nb = n / 256;
    let m4 = _mm256_set1_epi8(0xF);
    let mzero = _mm_setzero_si128();
    let mone = _mm256_set1_epi8(1);
    let mut acc = _mm256_setzero_ps();
    let mut summs = 0f32;
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * 176);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let dmin = fp16_to_f32(u16::from_le_bytes([*xb.add(2), *xb.add(3)]));
        let yb = y8.as_ptr().add(i * 292);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let d = dy * dx;
        let dminf = -dy * dmin;

        let mut utmp = [0u32; 4];
        for k in 0..3 {
            utmp[k] = u32::from_le_bytes([
                *xb.add(4 + k * 4), *xb.add(5 + k * 4), *xb.add(6 + k * 4), *xb.add(7 + k * 4),
            ]);
        }
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        let uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3] as i32, utmp[2] as i32, utmp[1] as i32, utmp[0] as i32));

        let q8sums = _mm256_loadu_si256(yb.add(4 + 256) as *const __m256i);
        let q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        let hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
        summs += dminf * _mm_extract_epi32(hsum, 0) as f32;
        let sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        let scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        let mut q5 = xb.add(4 + 12 + 32);
        let hbits = _mm256_loadu_si256(xb.add(4 + 12) as *const __m256i);
        let mut hmask = mone;
        let mut sumi = _mm256_setzero_si256();
        let mut bit = 0i32;
        let mut q8 = yb.add(4);
        macro_rules! q5_iter {
            ($j:literal, $b0:literal, $b1:literal) => {
                let scale_0 = _mm256_shuffle_epi8(scales, _mm256_loadu_si256(K_SHUFFLE.as_ptr().add((2 * $j) * 32) as *const __m256i));
                let scale_1 = _mm256_shuffle_epi8(scales, _mm256_loadu_si256(K_SHUFFLE.as_ptr().add((2 * $j + 1) * 32) as *const __m256i));
                let q5bits = _mm256_loadu_si256(q5 as *const __m256i); q5 = q5.add(32);
                let q5l_0 = _mm256_and_si256(q5bits, m4);
                let q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), $b0), 4);
                let q5_0 = _mm256_add_epi8(q5l_0, q5h_0);
                hmask = _mm256_slli_epi16(hmask, 1);
                let q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
                let q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), $b1), 4);
                let q5_1 = _mm256_add_epi8(q5l_1, q5h_1);
                hmask = _mm256_slli_epi16(hmask, 1);
                let q8_0 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);
                let q8_1 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);
                let mut p16_0 = _mm256_maddubs_epi16(q5_0, q8_0);
                let mut p16_1 = _mm256_maddubs_epi16(q5_1, q8_1);
                p16_0 = _mm256_madd_epi16(scale_0, p16_0);
                p16_1 = _mm256_madd_epi16(scale_1, p16_1);
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
            }
        }
        q5_iter!(0, 0, 1);
        q5_iter!(1, 2, 3);
        q5_iter!(2, 4, 5);
        q5_iter!(3, 6, 7);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum_float_8(acc) + summs
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_iq3xxs_q8k_gather(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    use crate::tables::IQ3XXS_GRID;
    let nb = n / 256;
    let signs64 = keven_signs().as_ptr() as *const u64;
    let mut accumf = _mm256_setzero_ps();
    let grid = IQ3XXS_GRID.as_ptr() as *const i32;
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * 98);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let yb = y8.as_ptr().add(i * 292);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let d = dx * dy;
        let mut q3 = xb.add(2);
        let mut gas = xb.add(2 + 64);
        let mut q8 = yb.add(4);
        let mut sumi1 = _mm256_setzero_si256();
        let mut sumi2 = _mm256_setzero_si256();
        for _ib32 in (0..8).step_by(2) {
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);

            let idx1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(q3 as *const __m128i));
            let q2_1 = _mm256_i32gather_epi32(grid, idx1, 4);
            q3 = q3.add(8);
            let idx2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(q3 as *const __m128i));
            let q2_2 = _mm256_i32gather_epi32(grid, idx2, 4);
            q3 = q3.add(8);
            let aux0 = u32::from_le_bytes([*gas, *gas.add(1), *gas.add(2), *gas.add(3)]);
            let aux1 = u32::from_le_bytes([*gas.add(4), *gas.add(5), *gas.add(6), *gas.add(7)]);
            gas = gas.add(8);
            let sg = |a: u32, sh: u32| *signs64.add(((a >> sh) & 127) as usize) as i64;
            let s2_1 = _mm256_set_epi64x(sg(aux0, 21), sg(aux0, 14), sg(aux0, 7), sg(aux0, 0));
            let s2_2 = _mm256_set_epi64x(sg(aux1, 21), sg(aux1, 14), sg(aux1, 7), sg(aux1, 0));
            let q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            let q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            let dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            let dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            let ls1 = (aux0 >> 28) as i16;
            let ls2 = (aux1 >> 28) as i16;
            let p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2 * ls1 + 1));
            let p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2 * ls2 + 1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    0.25 * hsum_float_8(accumf)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_iq3xxs_q8k_scalar(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    use crate::tables::IQ3XXS_GRID;
    let nb = n / 256;
    let signs64 = keven_signs().as_ptr() as *const u64;
    let mut accumf = _mm256_setzero_ps();
    let grid = IQ3XXS_GRID.as_ptr();
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * 98);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let yb = y8.as_ptr().add(i * 292);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let d = dx * dy;
        let mut q3 = xb.add(2);
        let mut gas = xb.add(2 + 64);
        let mut q8 = yb.add(4);
        let mut sumi1 = _mm256_setzero_si256();
        let mut sumi2 = _mm256_setzero_si256();
        for _ib32 in (0..8).step_by(2) {
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);
            let ld = |p: *const u8, k: usize| *grid.add(*p.add(k) as usize) as i32;
            let q2_1 = _mm256_setr_epi32(
                ld(q3, 0), ld(q3, 1), ld(q3, 2), ld(q3, 3),
                ld(q3, 4), ld(q3, 5), ld(q3, 6), ld(q3, 7),
            );
            q3 = q3.add(8);
            let q2_2 = _mm256_setr_epi32(
                ld(q3, 0), ld(q3, 1), ld(q3, 2), ld(q3, 3),
                ld(q3, 4), ld(q3, 5), ld(q3, 6), ld(q3, 7),
            );
            q3 = q3.add(8);
            let aux0 = u32::from_le_bytes([*gas, *gas.add(1), *gas.add(2), *gas.add(3)]);
            let aux1 = u32::from_le_bytes([*gas.add(4), *gas.add(5), *gas.add(6), *gas.add(7)]);
            gas = gas.add(8);
            let sg = |a: u32, sh: u32| *signs64.add(((a >> sh) & 127) as usize) as i64;
            let s2_1 = _mm256_set_epi64x(sg(aux0, 21), sg(aux0, 14), sg(aux0, 7), sg(aux0, 0));
            let s2_2 = _mm256_set_epi64x(sg(aux1, 21), sg(aux1, 14), sg(aux1, 7), sg(aux1, 0));
            let q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            let q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            let dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            let dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            let ls1 = (aux0 >> 28) as i16;
            let ls2 = (aux1 >> 28) as i16;
            let p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2 * ls1 + 1));
            let p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2 * ls2 + 1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    0.25 * hsum_float_8(accumf)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn vec_dot_iq3xxs_q8k_gather_vnni(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    use crate::tables::IQ3XXS_GRID;
    let nb = n / 256;
    let signs64 = keven_signs().as_ptr() as *const u64;
    let mut accumf = _mm256_setzero_ps();
    let grid = IQ3XXS_GRID.as_ptr() as *const i32;
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * 98);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let yb = y8.as_ptr().add(i * 292);
        let dy = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let d = dx * dy;
        let mut q3 = xb.add(2);
        let mut gas = xb.add(2 + 64);
        let mut q8 = yb.add(4);
        let mut sumi1 = _mm256_setzero_si256();
        let mut sumi2 = _mm256_setzero_si256();
        for _ib32 in (0..8).step_by(2) {
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i); q8 = q8.add(32);
            let idx1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(q3 as *const __m128i));
            let q2_1 = _mm256_i32gather_epi32(grid, idx1, 4);
            q3 = q3.add(8);
            let idx2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(q3 as *const __m128i));
            let q2_2 = _mm256_i32gather_epi32(grid, idx2, 4);
            q3 = q3.add(8);
            let aux0 = u32::from_le_bytes([*gas, *gas.add(1), *gas.add(2), *gas.add(3)]);
            let aux1 = u32::from_le_bytes([*gas.add(4), *gas.add(5), *gas.add(6), *gas.add(7)]);
            gas = gas.add(8);
            let sg = |a: u32, sh: u32| *signs64.add(((a >> sh) & 127) as usize) as i64;
            let s2_1 = _mm256_set_epi64x(sg(aux0, 21), sg(aux0, 14), sg(aux0, 7), sg(aux0, 0));
            let s2_2 = _mm256_set_epi64x(sg(aux1, 21), sg(aux1, 14), sg(aux1, 7), sg(aux1, 0));
            let q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            let q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            let ls1 = (aux0 >> 28) as i32;
            let ls2 = (aux1 >> 28) as i32;
            let d1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q2_1, q8s_1);
            let d2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q2_2, q8s_2);
            let p1 = _mm256_mullo_epi32(d1, _mm256_set1_epi32(2 * ls1 + 1));
            let p2 = _mm256_mullo_epi32(d2, _mm256_set1_epi32(2 * ls2 + 1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    0.25 * hsum_float_8(accumf)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_iq3xxs_q8k_batch4(raw: &[u8], y8s: &[&[u8]; 4], n: usize, out: &mut [f32; 4]) {
    vec_dot_iq3xxs_q8k_batchn::<4>(raw, y8s, n, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_iq3xxs_q8k_batchn<const B: usize>(raw: &[u8], y8s: &[&[u8]; B], n: usize, out: &mut [f32; B]) {
    use std::arch::x86_64::*;
    use crate::tables::IQ3XXS_GRID;
    let nb = n / 256;
    let signs64 = keven_signs().as_ptr() as *const u64;
    let grid = IQ3XXS_GRID.as_ptr() as *const i32;
    let ystride = n / 256 * 292;
    let mut accf = [_mm256_setzero_ps(); B];
    let mut dys = [0f32; B];
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * 98);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        for b in 0..B {
            let yb = y8s[b].as_ptr().add(i * 292);
            dys[b] = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        }
        let mut q3 = xb.add(2);
        let mut gas = xb.add(2 + 64);
        let mut q8p: [*const u8; B] = core::array::from_fn(|b| unsafe { y8s[b].as_ptr().add(i * 292 + 4) });
        let mut sumi1 = [_mm256_setzero_si256(); B];
        let mut sumi2 = [_mm256_setzero_si256(); B];
        for _ib32 in (0..8).step_by(2) {

            let ld = |p: *const u8, kk: usize| *grid.add(*p.add(kk) as usize);
            let q2_1 = _mm256_setr_epi32(
                ld(q3, 0), ld(q3, 1), ld(q3, 2), ld(q3, 3),
                ld(q3, 4), ld(q3, 5), ld(q3, 6), ld(q3, 7),
            );
            q3 = q3.add(8);
            let q2_2 = _mm256_setr_epi32(
                ld(q3, 0), ld(q3, 1), ld(q3, 2), ld(q3, 3),
                ld(q3, 4), ld(q3, 5), ld(q3, 6), ld(q3, 7),
            );
            q3 = q3.add(8);
            let aux0 = u32::from_le_bytes([*gas, *gas.add(1), *gas.add(2), *gas.add(3)]);
            let aux1 = u32::from_le_bytes([*gas.add(4), *gas.add(5), *gas.add(6), *gas.add(7)]);
            gas = gas.add(8);
            let sg = |a: u32, sh: u32| *signs64.add(((a >> sh) & 127) as usize) as i64;
            let s2_1 = _mm256_set_epi64x(sg(aux0, 21), sg(aux0, 14), sg(aux0, 7), sg(aux0, 0));
            let s2_2 = _mm256_set_epi64x(sg(aux1, 21), sg(aux1, 14), sg(aux1, 7), sg(aux1, 0));
            let sc1 = _mm256_set1_epi16(2 * ((aux0 >> 28) as i16) + 1);
            let sc2 = _mm256_set1_epi16(2 * ((aux1 >> 28) as i16) + 1);
            for b in 0..B {
                let q8_1 = _mm256_loadu_si256(q8p[b] as *const __m256i);
                let q8_2 = _mm256_loadu_si256(q8p[b].add(32) as *const __m256i);
                q8p[b] = q8p[b].add(64);
                let q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
                let q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
                let dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
                let dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
                sumi1[b] = _mm256_add_epi32(sumi1[b], _mm256_madd_epi16(dot1, sc1));
                sumi2[b] = _mm256_add_epi32(sumi2[b], _mm256_madd_epi16(dot2, sc2));
            }
        }
        for b in 0..B {
            let d = dx * dys[b];
            accf[b] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1[b], sumi2[b])), accf[b]);
        }
    }
    let _ = ystride;
    for b in 0..B {
        out[b] = 0.25 * hsum_float_8(accf[b]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_iq4nl_q8_0_batch4(raw: &[u8], y8s: &[&[u8]; 4], n: usize, out: &mut [f32; 4]) {
    use std::arch::x86_64::*;
    const KVALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
    let nb = n / 32;
    let values128 = _mm_loadu_si128(KVALUES.as_ptr() as *const __m128i);
    let m4b = _mm_set1_epi8(0x0f);
    let mone = _mm256_set1_epi16(1);
    let mut acc1 = [_mm256_setzero_ps(); 4];
    let mut acc2 = [_mm256_setzero_ps(); 4];
    let yblk = 34usize;
    let mut ib = 0usize;
    while ib + 1 < nb {
        let xb0 = raw.as_ptr().add(ib * 18);
        let xb1 = raw.as_ptr().add((ib + 1) * 18);
        let q4bits_1 = _mm_loadu_si128(xb0.add(2) as *const __m128i);
        let q4bits_2 = _mm_loadu_si128(xb1.add(2) as *const __m128i);
        let lo1 = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b));
        let hi1 = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b));
        let q4b_1 = _mm256_insertf128_si256(_mm256_castsi128_si256(lo1), hi1, 1);
        let lo2 = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b));
        let hi2 = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b));
        let q4b_2 = _mm256_insertf128_si256(_mm256_castsi128_si256(lo2), hi2, 1);
        let dx0 = fp16_to_fp32_pair(xb0);
        let dx1 = fp16_to_fp32_pair(xb1);
        for b in 0..4 {
            let y8 = y8s[b].as_ptr();
            let yb0 = y8.add(ib * yblk);
            let yb1 = y8.add((ib + 1) * yblk);
            let q8b_1 = _mm256_loadu_si256(yb0.add(2) as *const __m256i);
            let q8b_2 = _mm256_loadu_si256(yb1.add(2) as *const __m256i);
            let p16_1 = mul_add_epi8(q4b_1, q8b_1);
            let p16_2 = mul_add_epi8(q4b_2, q8b_2);
            let p_1 = _mm256_madd_epi16(p16_1, mone);
            let p_2 = _mm256_madd_epi16(p16_2, mone);
            let dy0 = fp16_to_fp32_pair(yb0);
            let dy1 = fp16_to_fp32_pair(yb1);
            acc1[b] = _mm256_fmadd_ps(_mm256_set1_ps(dy0 * dx0), _mm256_cvtepi32_ps(p_1), acc1[b]);
            acc2[b] = _mm256_fmadd_ps(_mm256_set1_ps(dy1 * dx1), _mm256_cvtepi32_ps(p_2), acc2[b]);
        }
        ib += 2;
    }
    for b in 0..4 {
        let mut sumf = hsum_float_8(_mm256_add_ps(acc1[b], acc2[b]));
        let mut ib2 = ib;
        while ib2 < nb {
            let xb = &raw[ib2 * 18..ib2 * 18 + 18];
            let y8 = &y8s[b][ib2 * yblk..ib2 * yblk + yblk];
            let dx = fp16_to_f32(u16::from_le_bytes([xb[0], xb[1]]));
            let dy = fp16_to_f32(u16::from_le_bytes([y8[0], y8[1]]));
            let mut sumi = 0i32;
            for j in 0..16 {
                sumi += (y8[2 + j] as i8 as i32) * (KVALUES[(xb[2 + j] & 0xf) as usize] as i32);
                sumi += (y8[2 + 16 + j] as i8 as i32) * (KVALUES[(xb[2 + j] >> 4) as usize] as i32);
            }
            sumf += dx * dy * sumi as f32;
            ib2 += 1;
        }
        out[b] = sumf;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_iq3s_q8k_batch4(raw: &[u8], y8s: &[&[u8]; 4], n: usize, out: &mut [f32; 4]) {
    use std::arch::x86_64::*;
    use crate::tables::IQ3S_GRID;
    const K_MASK1: [u8; 32] = [
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,
    ];
    const K_MASK2: [u8; 32] = [
        1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
    ];
    let nb = n / 256;
    let mask1 = _mm256_loadu_si256(K_MASK1.as_ptr() as *const __m256i);
    let mask2 = _mm256_loadu_si256(K_MASK2.as_ptr() as *const __m256i);
    let idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
    let idx_mask = _mm256_set1_epi32(256);
    let mut accumf = [_mm256_setzero_ps(); 4];
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * 110);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let mut dys = [0f32; 4];
        for b in 0..4 {
            let yb = y8s[b].as_ptr().add(i * 292);
            dys[b] = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        }
        let mut qs = xb.add(2);
        let qh = xb.add(2 + 64);
        let mut signs = xb.add(2 + 64 + 8) as *const u16;
        let scales_p = xb.add(2 + 64 + 8 + 32);
        let mut q8p: [*const u8; 4] = core::array::from_fn(|b| unsafe { y8s[b].as_ptr().add(i * 292 + 4) });
        let mut sumi1 = [_mm256_setzero_si256(); 4];
        let mut sumi2 = [_mm256_setzero_si256(); 4];
        let mut ib32 = 0usize;
        while ib32 < 8 {

            let qs128 = _mm_loadu_si128(qs as *const __m128i);
            qs = qs.add(16);
            let idx_l = _mm256_cvtepu8_epi16(qs128);
            let mut v0 = _mm256_set1_epi32(*qh.add(ib32) as i32);
            let mut v1 = _mm256_set1_epi32(*qh.add(ib32 + 1) as i32);
            v0 = _mm256_and_si256(_mm256_sllv_epi32(v0, idx_shift), idx_mask);
            v1 = _mm256_and_si256(_mm256_sllv_epi32(v1, idx_shift), idx_mask);
            v0 = _mm256_or_si256(v0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(idx_l)));
            v1 = _mm256_or_si256(v1, _mm256_cvtepi16_epi32(_mm256_extractf128_si256(idx_l, 1)));
            let mut idxbuf0 = [0i32; 8];
            let mut idxbuf1 = [0i32; 8];
            _mm256_storeu_si256(idxbuf0.as_mut_ptr() as *mut __m256i, v0);
            _mm256_storeu_si256(idxbuf1.as_mut_ptr() as *mut __m256i, v1);
            let gr = |ix: i32| IQ3S_GRID[ix as usize] as i32;
            let q2_1 = _mm256_set_epi32(
                gr(idxbuf0[7]), gr(idxbuf0[6]), gr(idxbuf0[5]), gr(idxbuf0[4]),
                gr(idxbuf0[3]), gr(idxbuf0[2]), gr(idxbuf0[1]), gr(idxbuf0[0]),
            );
            let q2_2 = _mm256_set_epi32(
                gr(idxbuf1[7]), gr(idxbuf1[6]), gr(idxbuf1[5]), gr(idxbuf1[4]),
                gr(idxbuf1[3]), gr(idxbuf1[2]), gr(idxbuf1[1]), gr(idxbuf1[0]),
            );
            let s0 = *signs as u32 | ((*signs.add(1) as u32) << 16);
            let s1 = *signs.add(2) as u32 | ((*signs.add(3) as u32) << 16);
            signs = signs.add(4);
            let mut aux256 = _mm256_set1_epi32(s0 as i32);
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
            let s2_1 = _mm256_cmpeq_epi8(aux256, mask2);
            let mut aux256b = _mm256_set1_epi32(s1 as i32);
            aux256b = _mm256_and_si256(_mm256_shuffle_epi8(aux256b, mask1), mask2);
            let s2_2 = _mm256_cmpeq_epi8(aux256b, mask2);
            let ls1 = (*scales_p.add(ib32 / 2) & 0xf) as i16;
            let ls2 = (*scales_p.add(ib32 / 2) >> 4) as i16;
            let sc1 = _mm256_set1_epi16(2 * ls1 + 1);
            let sc2 = _mm256_set1_epi16(2 * ls2 + 1);
            for b in 0..4 {
                let q8_1 = _mm256_loadu_si256(q8p[b] as *const __m256i);
                let q8_2 = _mm256_loadu_si256(q8p[b].add(32) as *const __m256i);
                q8p[b] = q8p[b].add(64);
                let q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);
                let q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);
                let dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
                let dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
                sumi1[b] = _mm256_add_epi32(sumi1[b], _mm256_madd_epi16(dot1, sc1));
                sumi2[b] = _mm256_add_epi32(sumi2[b], _mm256_madd_epi16(dot2, sc2));
            }
            ib32 += 2;
        }
        for b in 0..4 {
            let d = dx * dys[b];
            accumf[b] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1[b], sumi2[b])), accumf[b]);
        }
    }
    for b in 0..4 {
        out[b] = hsum_float_8(accumf[b]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_iq2s_q8k_batch4(raw: &[u8], y8s: &[&[u8]; 4], n: usize, out: &mut [f32; 4]) {
    use std::arch::x86_64::*;
    use crate::tables::IQ2S_GRID;
    const K_MASK1: [u8; 32] = [
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,
    ];
    const K_MASK2: [u8; 32] = [
        1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
    ];
    const K_SHUFFLE: [u8; 256] = {
        let mut t = [0u8; 256];
        let mut i = 0;
        while i < 8 {
            let mut j = 0;
            while j < 32 {
                t[i * 32 + j] = (2 * i + (j % 2)) as u8;
                j += 1;
            }
            i += 1;
        }
        t
    };
    let nb = n / 256;
    let m4 = _mm_set1_epi8(0xf);
    let m1 = _mm_set1_epi8(1);
    let mask1 = _mm256_loadu_si256(K_MASK1.as_ptr() as *const __m256i);
    let mask2 = _mm256_loadu_si256(K_MASK2.as_ptr() as *const __m256i);
    let mut accumf = [_mm256_setzero_ps(); 4];
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * 82);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let mut dys = [0f32; 4];
        for b in 0..4 {
            let yb = y8s[b].as_ptr().add(i * 292);
            dys[b] = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        }
        let mut qs = xb.add(2);
        let qh = xb.add(2 + 64);
        let mut signs = xb.add(2 + 32) as *const u16;
        let scales_p = xb.add(2 + 64 + 8);
        let mut q8p: [*const u8; 4] = core::array::from_fn(|b| unsafe { y8s[b].as_ptr().add(i * 292 + 4) });
        let aux64 = u64::from_le_bytes([
            *scales_p, *scales_p.add(1), *scales_p.add(2), *scales_p.add(3),
            *scales_p.add(4), *scales_p.add(5), *scales_p.add(6), *scales_p.add(7),
        ]);
        let sc_lo = _mm_set_epi64x((aux64 >> 4) as i64, aux64 as i64);
        let scales8 = _mm_add_epi8(_mm_slli_epi16(_mm_and_si128(sc_lo, m4), 1), m1);
        let scales16 = _mm256_cvtepi8_epi16(scales8);
        let mut sumi1 = [_mm256_setzero_si256(); 4];
        let mut sumi2 = [_mm256_setzero_si256(); 4];
        let mut ib32 = 0usize;
        while ib32 < 8 {
            let qh0 = *qh.add(ib32) as i32;
            let qh1 = *qh.add(ib32 + 1) as i32;
            let shifts = _mm_setr_epi32(8, 6, 4, 2);
            let m300 = _mm_set1_epi32(0x300);
            let grid = IQ2S_GRID.as_ptr() as *const i64;
            let qsa = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(i32::from_le_bytes([*qs, *qs.add(1), *qs.add(2), *qs.add(3)])));
            let idx1 = _mm_or_si128(qsa, _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32(qh0), shifts), m300));
            let q2_1 = _mm256_i32gather_epi64(grid, idx1, 8);
            let qsb = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(i32::from_le_bytes([*qs.add(4), *qs.add(5), *qs.add(6), *qs.add(7)])));
            let idx2 = _mm_or_si128(qsb, _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32(qh1), shifts), m300));
            let q2_2 = _mm256_i32gather_epi64(grid, idx2, 8);
            qs = qs.add(8);
            let s0 = *signs as u32 | ((*signs.add(1) as u32) << 16);
            let s1 = *signs.add(2) as u32 | ((*signs.add(3) as u32) << 16);
            signs = signs.add(4);
            let mut aux256 = _mm256_set1_epi32(s0 as i32);
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
            let s2_1 = _mm256_cmpeq_epi8(aux256, mask2);
            let mut aux256b = _mm256_set1_epi32(s1 as i32);
            aux256b = _mm256_and_si256(_mm256_shuffle_epi8(aux256b, mask1), mask2);
            let s2_2 = _mm256_cmpeq_epi8(aux256b, mask2);
            let shuf1 = _mm256_loadu_si256(K_SHUFFLE.as_ptr().add(ib32 * 32) as *const __m256i);
            let shuf2 = _mm256_loadu_si256(K_SHUFFLE.as_ptr().add((ib32 + 1) * 32) as *const __m256i);
            let sc1 = _mm256_shuffle_epi8(scales16, shuf1);
            let sc2 = _mm256_shuffle_epi8(scales16, shuf2);
            for b in 0..4 {
                let q8_1 = _mm256_loadu_si256(q8p[b] as *const __m256i);
                let q8_2 = _mm256_loadu_si256(q8p[b].add(32) as *const __m256i);
                q8p[b] = q8p[b].add(64);
                let q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);
                let q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);
                let dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
                let dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
                sumi1[b] = _mm256_add_epi32(sumi1[b], _mm256_madd_epi16(dot1, sc1));
                sumi2[b] = _mm256_add_epi32(sumi2[b], _mm256_madd_epi16(dot2, sc2));
            }
            ib32 += 2;
        }
        for b in 0..4 {
            let d = dx * dys[b];
            accumf[b] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1[b], sumi2[b])), accumf[b]);
        }
    }
    for b in 0..4 {
        out[b] = 0.125 * hsum_float_8(accumf[b]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q5k_q8k_batch4(raw: &[u8], y8s: &[&[u8]; 4], n: usize, out: &mut [f32; 4]) {
    vec_dot_q5k_q8k_batchn::<4>(raw, y8s, n, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn vec_dot_q5k_q8k_batchn<const B: usize>(raw: &[u8], y8s: &[&[u8]; B], n: usize, out: &mut [f32; B]) {
    use std::arch::x86_64::*;
    const K_SHUFFLE: [u8; 256] = {
        let mut t = [0u8; 256];
        let mut i = 0;
        while i < 8 {
            let mut j = 0;
            while j < 32 {
                t[i * 32 + j] = (2 * i + (j % 2)) as u8;
                j += 1;
            }
            i += 1;
        }
        t
    };
    let kmask1: u32 = 0x3f3f3f3f;
    let kmask2: u32 = 0x0f0f0f0f;
    let kmask3: u32 = 0x03030303;
    let nb = n / 256;
    let m4 = _mm256_set1_epi8(0xF);
    let mzero = _mm_setzero_si128();
    let mone = _mm256_set1_epi8(1);
    let mut acc = [_mm256_setzero_ps(); B];
    let mut summs = [0f32; B];
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * 176);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let dmin = fp16_to_f32(u16::from_le_bytes([*xb.add(2), *xb.add(3)]));
        let mut dys = [0f32; B];
        let mut q8sums_v = [_mm256_setzero_si256(); B];
        for b in 0..B {
            let yb = y8s[b].as_ptr().add(i * 292);
            dys[b] = f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
            q8sums_v[b] = _mm256_loadu_si256(yb.add(4 + 256) as *const __m256i);
        }
        let mut utmp = [0u32; 4];
        for k in 0..3 {
            utmp[k] = u32::from_le_bytes([
                *xb.add(4 + k * 4), *xb.add(5 + k * 4), *xb.add(6 + k * 4), *xb.add(7 + k * 4),
            ]);
        }
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        let uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3] as i32, utmp[2] as i32, utmp[1] as i32, utmp[0] as i32));
        let mins128 = _mm256_extracti128_si256(mins_and_scales, 1);
        for b in 0..B {
            let q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums_v[b], 0), _mm256_extracti128_si256(q8sums_v[b], 1));
            let prod = _mm_madd_epi16(mins128, q8s);
            let hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs[b] += -dys[b] * dmin * _mm_extract_epi32(hsum, 0) as f32;
        }
        let sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        let scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        let mut q5 = xb.add(4 + 12 + 32);
        let hbits = _mm256_loadu_si256(xb.add(4 + 12) as *const __m256i);
        let mut hmask = mone;
        let mut sumi = [_mm256_setzero_si256(); B];
        let mut q8p: [*const u8; B] = core::array::from_fn(|b| unsafe { y8s[b].as_ptr().add(i * 292 + 4) });
        macro_rules! q5_iter {
            ($j:literal, $b0:literal, $b1:literal) => {
                let scale_0 = _mm256_shuffle_epi8(scales, _mm256_loadu_si256(K_SHUFFLE.as_ptr().add((2 * $j) * 32) as *const __m256i));
                let scale_1 = _mm256_shuffle_epi8(scales, _mm256_loadu_si256(K_SHUFFLE.as_ptr().add((2 * $j + 1) * 32) as *const __m256i));
                let q5bits = _mm256_loadu_si256(q5 as *const __m256i); q5 = q5.add(32);
                let q5l_0 = _mm256_and_si256(q5bits, m4);
                let q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), $b0), 4);
                let q5_0 = _mm256_add_epi8(q5l_0, q5h_0);
                hmask = _mm256_slli_epi16(hmask, 1);
                let q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
                let q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), $b1), 4);
                let q5_1 = _mm256_add_epi8(q5l_1, q5h_1);
                hmask = _mm256_slli_epi16(hmask, 1);
                for b in 0..B {
                    let q8_0 = _mm256_loadu_si256(q8p[b] as *const __m256i);
                    let q8_1 = _mm256_loadu_si256(q8p[b].add(32) as *const __m256i);
                    q8p[b] = q8p[b].add(64);
                    let p16_0 = _mm256_maddubs_epi16(q5_0, q8_0);
                    let p16_1 = _mm256_maddubs_epi16(q5_1, q8_1);
                    let pm_0 = _mm256_madd_epi16(scale_0, p16_0);
                    let pm_1 = _mm256_madd_epi16(scale_1, p16_1);
                    sumi[b] = _mm256_add_epi32(sumi[b], _mm256_add_epi32(pm_0, pm_1));
                }
            }
        }
        q5_iter!(0, 0, 1);
        q5_iter!(1, 2, 3);
        q5_iter!(2, 4, 5);
        q5_iter!(3, 6, 7);
        for b in 0..B {
            acc[b] = _mm256_fmadd_ps(_mm256_set1_ps(dys[b] * dx), _mm256_cvtepi32_ps(sumi[b]), acc[b]);
        }
    }
    for b in 0..B {
        out[b] = hsum_float_8(acc[b]) + summs[b];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn fdot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let mut s = hsum_float_8(acc);
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn fsacc_avx2(acc: &mut [f32], v: &[f32], scale: f32) {
    use std::arch::x86_64::*;
    let n = acc.len().min(v.len());
    let vs = _mm256_set1_ps(scale);
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(acc.as_ptr().add(i));
        let vv = _mm256_loadu_ps(v.as_ptr().add(i));
        _mm256_storeu_ps(acc.as_mut_ptr().add(i), _mm256_fmadd_ps(vv, vs, va));
        i += 8;
    }
    while i < n {
        acc[i] += scale * v[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
pub unsafe fn fdot_avx2_f16(a: &[f32], b16: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b16.len());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let h = _mm_loadu_si128(b16.as_ptr().add(i) as *const __m128i);
        let vb = _mm256_cvtph_ps(h);
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let mut s = hsum_float_8(acc);
    while i < n {
        s += a[i] * half::f16::from_bits(b16[i]).to_f32();
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
pub unsafe fn fsacc_avx2_f16(acc: &mut [f32], v16: &[u16], scale: f32) {
    use std::arch::x86_64::*;
    let n = acc.len().min(v16.len());
    let vs = _mm256_set1_ps(scale);
    let mut i = 0usize;
    while i + 8 <= n {
        let h = _mm_loadu_si128(v16.as_ptr().add(i) as *const __m128i);
        let vv = _mm256_cvtph_ps(h);
        let va = _mm256_loadu_ps(acc.as_ptr().add(i));
        _mm256_storeu_ps(acc.as_mut_ptr().add(i), _mm256_fmadd_ps(vv, vs, va));
        i += 8;
    }
    while i < n {
        acc[i] += scale * half::f16::from_bits(v16[i]).to_f32();
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
pub unsafe fn f32_to_f16_batch(x: &[f32], out: &mut [u16]) {
    use std::arch::x86_64::*;
    let n = x.len().min(out.len());
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(x.as_ptr().add(i));
        let h = _mm256_cvtps_ph(v, 0);
        _mm_storeu_si128(out.as_mut_ptr().add(i) as *mut __m128i, h);
        i += 8;
    }
    while i < n {
        out[i] = half::f16::from_f32(x[i]).to_bits();
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_bf16_f32(row: *const u16, x: *const f32, n: usize) -> f32 {
    use core::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let raw = _mm256_loadu_si256(row.add(i) as *const __m256i);
        let lo = _mm256_castsi256_si128(raw);
        let hi = _mm256_extracti128_si256(raw, 1);
        let lo32 = _mm256_cvtepu16_epi32(lo);
        let hi32 = _mm256_cvtepu16_epi32(hi);
        let wf0 = _mm256_castsi256_ps(_mm256_slli_epi32(lo32, 16));
        let wf1 = _mm256_castsi256_ps(_mm256_slli_epi32(hi32, 16));
        let xf0 = _mm256_loadu_ps(x.add(i));
        let xf1 = _mm256_loadu_ps(x.add(i + 8));
        acc0 = _mm256_fmadd_ps(wf0, xf0, acc0);
        acc1 = _mm256_fmadd_ps(wf1, xf1, acc1);
        i += 16;
    }
    if i + 8 <= n {
        let lo = _mm_loadu_si128(row.add(i) as *const __m128i);
        let lo32 = _mm256_cvtepu16_epi32(lo);
        let wf0 = _mm256_castsi256_ps(_mm256_slli_epi32(lo32, 16));
        let xf0 = _mm256_loadu_ps(x.add(i));
        acc0 = _mm256_fmadd_ps(wf0, xf0, acc0);
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let hi128 = _mm256_extractf128_ps(acc, 1);
    let lo128 = _mm256_castps256_ps128(acc);
    let s = _mm_add_ps(lo128, hi128);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_movehdup_ps(s));
    let mut total = _mm_cvtss_f32(s);

    while i < n {
        let bits = (*row.add(i) as u32) << 16;
        total += f32::from_bits(bits) * *x.add(i);
        i += 1;
    }
    total
}

pub fn matvec_bf16(raw: &[u8], rows: usize, n: usize, x: &[f32], out: &mut [f32]) {
    let row_bytes = n * 2;
    let base = raw.as_ptr() as usize;
    let xptr = x.as_ptr() as usize;
    let optr = out.as_mut_ptr() as usize;
    crate::pool::parallel_for(rows, row_bytes, |r0, r1| {
        for r in r0..r1 {
            let row = unsafe { (base + r * row_bytes) as *const u16 };
            let v = unsafe { vec_dot_bf16_f32(row, xptr as *const f32, n) };
            unsafe { *(optr as *mut f32).add(r) = v };
        }
    });
}

pub fn quantize_q8_0_row(x: &[f32], out: &mut [u8]) {
    let nb = x.len() / 32;
    for ib in 0..nb {
        let blk = &x[ib * 32..ib * 32 + 32];
        let amax = blk.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        let o = ib * 34;
        out[o..o + 2].copy_from_slice(&f32_to_fp16(d).to_le_bytes());
        for j in 0..32 {
            let q = (blk[j] * inv).round() as i32;
            out[o + 2 + j] = q.clamp(-127, 127) as i8 as u8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q8_0_q8(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = n / 32;
    let mone = _mm256_set1_epi16(1);
    let mut accum1 = _mm256_setzero_ps();
    let mut accum2 = _mm256_setzero_ps();
    let mut ib = 0usize;
    while ib + 1 < nb {
        let xb0 = raw.as_ptr().add(ib * 34);
        let xb1 = raw.as_ptr().add((ib + 1) * 34);
        let yb0 = y8.as_ptr().add(ib * 34);
        let yb1 = y8.as_ptr().add((ib + 1) * 34);
        let w1 = _mm256_loadu_si256(xb0.add(2) as *const __m256i);
        let w2 = _mm256_loadu_si256(xb1.add(2) as *const __m256i);
        let a1 = _mm256_loadu_si256(yb0.add(2) as *const __m256i);
        let a2 = _mm256_loadu_si256(yb1.add(2) as *const __m256i);

        let ax1 = _mm256_sign_epi8(w1, w1);
        let sy1 = _mm256_sign_epi8(a1, w1);
        let ax2 = _mm256_sign_epi8(w2, w2);
        let sy2 = _mm256_sign_epi8(a2, w2);
        let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, sy1), mone);
        let d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax2, sy2), mone);
        let dx0 = fp16_pair_hw(xb0);
        let dx1 = fp16_pair_hw(xb1);
        let dy0 = fp16_pair_hw(yb0);
        let dy1 = fp16_pair_hw(yb1);
        accum1 = _mm256_fmadd_ps(_mm256_set1_ps(dy0 * dx0), _mm256_cvtepi32_ps(d1), accum1);
        accum2 = _mm256_fmadd_ps(_mm256_set1_ps(dy1 * dx1), _mm256_cvtepi32_ps(d2), accum2);
        ib += 2;
    }
    let mut sumf = hsum_float_8(_mm256_add_ps(accum1, accum2));
    while ib < nb {
        let xb = &raw[ib * 34..ib * 34 + 34];
        let yb = &y8[ib * 34..ib * 34 + 34];
        let dx = fp16_to_f32(u16::from_le_bytes([xb[0], xb[1]]));
        let dy = fp16_to_f32(u16::from_le_bytes([yb[0], yb[1]]));
        let mut sumi = 0i32;
        for j in 0..32 {
            sumi += (xb[2 + j] as i8 as i32) * (yb[2 + j] as i8 as i32);
        }
        sumf += dx * dy * sumi as f32;
        ib += 1;
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q8_0_q8_batchn<const B: usize>(raw: &[u8], y8s: &[&[u8]; B], n: usize, out: &mut [f32; B]) {
    use std::arch::x86_64::*;
    let nb = n / 32;
    let mone = _mm256_set1_epi16(1);
    let mut accum1 = [_mm256_setzero_ps(); B];
    let mut accum2 = [_mm256_setzero_ps(); B];
    let mut ib = 0usize;
    while ib + 1 < nb {
        let xb0 = raw.as_ptr().add(ib * 34);
        let xb1 = raw.as_ptr().add((ib + 1) * 34);

        let w1 = _mm256_loadu_si256(xb0.add(2) as *const __m256i);
        let w2 = _mm256_loadu_si256(xb1.add(2) as *const __m256i);
        let ax1 = _mm256_sign_epi8(w1, w1);
        let ax2 = _mm256_sign_epi8(w2, w2);
        let dx0 = fp16_pair_hw(xb0);
        let dx1 = fp16_pair_hw(xb1);
        for b in 0..B {
            let yb0 = y8s[b].as_ptr().add(ib * 34);
            let yb1 = y8s[b].as_ptr().add((ib + 1) * 34);
            let a1 = _mm256_loadu_si256(yb0.add(2) as *const __m256i);
            let a2 = _mm256_loadu_si256(yb1.add(2) as *const __m256i);
            let sy1 = _mm256_sign_epi8(a1, w1);
            let sy2 = _mm256_sign_epi8(a2, w2);
            let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, sy1), mone);
            let d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax2, sy2), mone);
            let dy0 = fp16_pair_hw(yb0);
            let dy1 = fp16_pair_hw(yb1);
            accum1[b] = _mm256_fmadd_ps(_mm256_set1_ps(dy0 * dx0), _mm256_cvtepi32_ps(d1), accum1[b]);
            accum2[b] = _mm256_fmadd_ps(_mm256_set1_ps(dy1 * dx1), _mm256_cvtepi32_ps(d2), accum2[b]);
        }
        ib += 2;
    }
    for b in 0..B {
        let mut sumf = hsum_float_8(_mm256_add_ps(accum1[b], accum2[b]));
        let mut ib2 = ib;
        while ib2 < nb {
            let xb = &raw[ib2 * 34..ib2 * 34 + 34];
            let yb = &y8s[b][ib2 * 34..ib2 * 34 + 34];
            let dx = fp16_to_f32(u16::from_le_bytes([xb[0], xb[1]]));
            let dy = fp16_to_f32(u16::from_le_bytes([yb[0], yb[1]]));
            let mut sumi = 0i32;
            for j in 0..32 {
                sumi += (xb[2 + j] as i8 as i32) * (yb[2 + j] as i8 as i32);
            }
            sumf += dx * dy * sumi as f32;
            ib2 += 1;
        }
        out[b] = sumf;
    }
}

pub unsafe fn q8_0_scales_f32(y8: &[u8], nb: usize) -> Vec<f32> {
    use std::arch::x86_64::*;
    let mut out = vec![0f32; nb];
    let mut i = 0usize;
    while i + 8 <= nb {

        let mut halves = [0u16; 8];
        for k in 0..8 {
            halves[k] = u16::from_le_bytes([y8[(i + k) * 34], y8[(i + k) * 34 + 1]]);
        }
        let h = _mm_loadu_si128(halves.as_ptr() as *const __m128i);
        let f = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), f);
        i += 8;
    }
    while i < nb {
        out[i] = fp16_to_f32(u16::from_le_bytes([y8[i * 34], y8[i * 34 + 1]]));
        i += 1;
    }
    out
}

pub unsafe fn vec_dot_q8_0_q8_batchn_pre<const B: usize>(raw: &[u8], y8s: &[&[u8]; B], dys: &[&[f32]; B], n: usize, out: &mut [f32; B]) {
    use std::arch::x86_64::*;
    let nb = n / 32;
    let mone = _mm256_set1_epi16(1);
    let mut accum1 = [_mm256_setzero_ps(); B];
    let mut accum2 = [_mm256_setzero_ps(); B];
    let mut ib = 0usize;
    while ib + 1 < nb {
        let xb0 = raw.as_ptr().add(ib * 34);
        let xb1 = raw.as_ptr().add((ib + 1) * 34);
        let w1 = _mm256_loadu_si256(xb0.add(2) as *const __m256i);
        let w2 = _mm256_loadu_si256(xb1.add(2) as *const __m256i);
        let ax1 = _mm256_sign_epi8(w1, w1);
        let ax2 = _mm256_sign_epi8(w2, w2);
        let dx0 = fp16_pair_hw(xb0);
        let dx1 = fp16_pair_hw(xb1);
        for b in 0..B {
            let yb0 = y8s[b].as_ptr().add(ib * 34);
            let yb1 = y8s[b].as_ptr().add((ib + 1) * 34);
            let a1 = _mm256_loadu_si256(yb0.add(2) as *const __m256i);
            let a2 = _mm256_loadu_si256(yb1.add(2) as *const __m256i);
            let sy1 = _mm256_sign_epi8(a1, w1);
            let sy2 = _mm256_sign_epi8(a2, w2);
            let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, sy1), mone);
            let d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax2, sy2), mone);
            let dy0 = dys[b][ib];
            let dy1 = dys[b][ib + 1];
            accum1[b] = _mm256_fmadd_ps(_mm256_set1_ps(dy0 * dx0), _mm256_cvtepi32_ps(d1), accum1[b]);
            accum2[b] = _mm256_fmadd_ps(_mm256_set1_ps(dy1 * dx1), _mm256_cvtepi32_ps(d2), accum2[b]);
        }
        ib += 2;
    }
    for b in 0..B {
        let mut sumf = hsum_float_8(_mm256_add_ps(accum1[b], accum2[b]));
        let mut ib2 = ib;
        while ib2 < nb {
            let xb = &raw[ib2 * 34..ib2 * 34 + 34];
            let yb = &y8s[b][ib2 * 34..ib2 * 34 + 34];
            let dx = fp16_to_f32(u16::from_le_bytes([xb[0], xb[1]]));
            let dy = dys[b][ib2];
            let mut sumi = 0i32;
            for j in 0..32 {
                sumi += (xb[2 + j] as i8 as i32) * (yb[2 + j] as i8 as i32);
            }
            sumf += dx * dy * sumi as f32;
            ib2 += 1;
        }
        out[b] = sumf;
    }
}

pub fn matvec_q8(raw: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    let row_bytes = cols / 32 * 34;
    let mut y8 = vec![0u8; cols / 32 * 34];
    quantize_q8_0(x, &mut y8);
    let base = raw.as_ptr() as usize;
    let y8p = y8.as_ptr() as usize;
    let optr = out.as_mut_ptr() as usize;
    crate::pool::parallel_for(rows, row_bytes, |r0, r1| {
        for r in r0..r1 {
            let rb = unsafe { std::slice::from_raw_parts((base + r * row_bytes) as *const u8, row_bytes) };
            let y = unsafe { std::slice::from_raw_parts(y8p as *const u8, cols / 32 * 34) };
            let v = unsafe { vec_dot_q8_0_q8(rb, y, cols) };
            unsafe { *(optr as *mut f32).add(r) = v };
        }
    });
}

pub fn quantize_q4_0_row(x: &[f32], out: &mut [u8]) {
    let nb = x.len() / 32;
    for ib in 0..nb {
        let blk = &x[ib * 32..ib * 32 + 32];
        let amax = blk.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let d = amax / 7.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        let o = ib * 18;
        out[o..o + 2].copy_from_slice(&f32_to_fp16(d).to_le_bytes());
        for j in 0..16 {
            let q0 = (blk[j] * inv + 8.5) as i32;
            let q1 = (blk[j + 16] * inv + 8.5) as i32;
            let q0 = q0.clamp(0, 15) as u8;
            let q1 = q1.clamp(0, 15) as u8;
            out[o + 2 + j] = q0 | (q1 << 4);
        }
    }
}

#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q4_0_q8(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = n / 32;
    let m4b = _mm_set1_epi8(0x0f);
    let m8 = _mm_set1_epi8(8);
    let mone = _mm256_set1_epi16(1);
    let mut accum1 = _mm256_setzero_ps();
    let mut accum2 = _mm256_setzero_ps();
    let mut ib = 0usize;
    while ib + 1 < nb {
        let xb0 = raw.as_ptr().add(ib * 18);
        let xb1 = raw.as_ptr().add((ib + 1) * 18);
        let q4bits_1 = _mm_loadu_si128(xb0.add(2) as *const __m128i);
        let q4bits_2 = _mm_loadu_si128(xb1.add(2) as *const __m128i);
        let yb0 = y8.as_ptr().add(ib * 34);
        let yb1 = y8.as_ptr().add((ib + 1) * 34);
        let q8b_1 = _mm256_loadu_si256(yb0.add(2) as *const __m256i);
        let q8b_2 = _mm256_loadu_si256(yb1.add(2) as *const __m256i);
        let lo1 = _mm_sub_epi8(_mm_and_si128(q4bits_1, m4b), m8);
        let hi1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b), m8);
        let q4b_1 = _mm256_insertf128_si256(_mm256_castsi128_si256(lo1), hi1, 1);
        let lo2 = _mm_sub_epi8(_mm_and_si128(q4bits_2, m4b), m8);
        let hi2 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b), m8);
        let q4b_2 = _mm256_insertf128_si256(_mm256_castsi128_si256(lo2), hi2, 1);
        let p16_1 = mul_add_epi8(q4b_1, q8b_1);
        let p16_2 = mul_add_epi8(q4b_2, q8b_2);
        let p_1 = _mm256_madd_epi16(p16_1, mone);
        let p_2 = _mm256_madd_epi16(p16_2, mone);
        let dx0 = fp16_to_fp32_pair(xb0);
        let dx1 = fp16_to_fp32_pair(xb1);
        let dy0 = fp16_to_fp32_pair(yb0);
        let dy1 = fp16_to_fp32_pair(yb1);
        accum1 = _mm256_fmadd_ps(_mm256_set1_ps(dy0 * dx0), _mm256_cvtepi32_ps(p_1), accum1);
        accum2 = _mm256_fmadd_ps(_mm256_set1_ps(dy1 * dx1), _mm256_cvtepi32_ps(p_2), accum2);
        ib += 2;
    }
    let mut sumf = hsum_float_8(_mm256_add_ps(accum1, accum2));
    while ib < nb {
        let xb = &raw[ib * 18..ib * 18 + 18];
        let yb = &y8[ib * 34..ib * 34 + 34];
        let dx = fp16_to_f32(u16::from_le_bytes([xb[0], xb[1]]));
        let dy = fp16_to_f32(u16::from_le_bytes([yb[0], yb[1]]));
        let mut sumi = 0i32;
        for j in 0..16 {
            sumi += (yb[2 + j] as i8 as i32) * ((xb[2 + j] & 0xf) as i32 - 8);
            sumi += (yb[2 + 16 + j] as i8 as i32) * ((xb[2 + j] >> 4) as i32 - 8);
        }
        sumf += dx * dy * sumi as f32;
        ib += 1;
    }
    sumf
}

pub fn matvec_q4(raw: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    let row_bytes = cols / 32 * 18;
    let mut y8 = vec![0u8; cols / 32 * 34];
    quantize_q8_0(x, &mut y8);
    let base = raw.as_ptr() as usize;
    let y8p = y8.as_ptr() as usize;
    let optr = out.as_mut_ptr() as usize;
    crate::pool::parallel_for(rows, row_bytes, |r0, r1| {
        for r in r0..r1 {
            let rb = unsafe { std::slice::from_raw_parts((base + r * row_bytes) as *const u8, row_bytes) };
            let y = unsafe { std::slice::from_raw_parts(y8p as *const u8, cols / 32 * 34) };
            let v = unsafe { vec_dot_q4_0_q8(rb, y, cols) };
            unsafe { *(optr as *mut f32).add(r) = v };
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q4k_q8k(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = n / 256;
    let xb = 144usize;
    let yb = 292usize;
    let kmask1: u32 = 0x3f3f3f3f;
    let kmask2: u32 = 0x0f0f0f0f;
    let kmask3: u32 = 0x03030303;
    let m4 = _mm256_set1_epi8(0xF);
    let mut acc = _mm256_setzero_ps();
    let mut acc_m = _mm_setzero_ps();
    for i in 0..nb {
        let x = raw.as_ptr().add(i * xb);
        let y = y8.as_ptr().add(i * yb);
        let xd = fp16_bits(x as *const u16) ;
        let xdmin = fp16_bits(x.add(2) as *const u16);
        let yd = (y as *const f32).read_unaligned();
        let d = yd * xd;
        let dmin = -yd * xdmin;

        let mut utmp = [0u32; 4];
        utmp[0] = u32::from_le_bytes([*x.add(4), *x.add(5), *x.add(6), *x.add(7)]);
        utmp[1] = u32::from_le_bytes([*x.add(8), *x.add(9), *x.add(10), *x.add(11)]);
        utmp[2] = u32::from_le_bytes([*x.add(12), *x.add(13), *x.add(14), *x.add(15)]);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        let uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3] as i32, utmp[2] as i32, utmp[1] as i32, utmp[0] as i32));
        let q8sums = _mm256_loadu_si256(y.add(4 + 256) as *const __m256i);
        let q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);
        let sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        let scales = _mm256_set_m128i(sc128, sc128);
        let mut sumi = _mm256_setzero_si256();
        let mut q4 = x.add(16);
        let mut q8 = y.add(4);
        for j in 0..4 {

            let sh_l = scale_shuffle_k4(2 * j);
            let sh_h = scale_shuffle_k4(2 * j + 1);
            let scale_l = _mm256_shuffle_epi8(scales, sh_l);
            let scale_h = _mm256_shuffle_epi8(scales, sh_h);
            let q4bits = _mm256_loadu_si256(q4 as *const __m256i);
            q4 = q4.add(32);
            let q4l = _mm256_and_si256(q4bits, m4);
            let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            let q8l = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let mut p16l = _mm256_maddubs_epi16(q4l, q8l);
            p16l = _mm256_madd_epi16(scale_l, p16l);
            let q8h = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let mut p16h = _mm256_maddubs_epi16(q4h, q8h);
            p16h = _mm256_madd_epi16(scale_h, p16h);
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    let mut tmp = [0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut tm2 = [0f32; 4];
    _mm_storeu_ps(tm2.as_mut_ptr(), acc_m);
    tmp.iter().sum::<f32>() + tm2.iter().sum::<f32>()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn vec_dot_q4k_q8k_batch4(raw: &[u8], y8s: &[&[u8]; 4], n: usize, out: &mut [f32; 4]) {
    vec_dot_q4k_q8k_batchn::<4>(raw, y8s, n, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn vec_dot_q4k_q8k_batchn<const B: usize>(raw: &[u8], y8s: &[&[u8]; B], n: usize, out: &mut [f32; B]) {

    use std::arch::x86_64::*;
    let nb = n / 256;
    let xb = 144usize;
    let yb = 292usize;
    let kmask1: u32 = 0x3f3f3f3f;
    let kmask2: u32 = 0x0f0f0f0f;
    let kmask3: u32 = 0x03030303;
    let m4 = _mm256_set1_epi8(0xF);
    let mut acc = [_mm256_setzero_ps(); B];
    let mut acc_m = [_mm_setzero_ps(); B];
    for i in 0..nb {
        let x = raw.as_ptr().add(i * xb);
        let xd = fp16_bits(x as *const u16);
        let xdmin = fp16_bits(x.add(2) as *const u16);

        let mut utmp = [0u32; 4];
        utmp[0] = u32::from_le_bytes([*x.add(4), *x.add(5), *x.add(6), *x.add(7)]);
        utmp[1] = u32::from_le_bytes([*x.add(8), *x.add(9), *x.add(10), *x.add(11)]);
        utmp[2] = u32::from_le_bytes([*x.add(12), *x.add(13), *x.add(14), *x.add(15)]);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        let uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3] as i32, utmp[2] as i32, utmp[1] as i32, utmp[0] as i32));
        let mins16 = _mm256_extracti128_si256(mins_and_scales, 1);
        let sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        let scales = _mm256_set_m128i(sc128, sc128);

        for b in 0..B {
            let y = y8s[b].as_ptr().add(i * yb);
            let yd = (y as *const f32).read_unaligned();
            let dmin = -yd * xdmin;
            let q8sums = _mm256_loadu_si256(y.add(4 + 256) as *const __m256i);
            let q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            let prod = _mm_madd_epi16(mins16, q8s);
            acc_m[b] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[b]);
        }

        let mut sumi = [_mm256_setzero_si256(); B];
        let mut q4 = x.add(16);
        let mut q8p: [*const u8; B] = core::array::from_fn(|b| y8s[b].as_ptr().add(i * yb + 4));
        let yd0 = (y8s[0].as_ptr().add(i * yb) as *const f32).read_unaligned();
        let mut dys = [0f32; B];
        dys[0] = yd0;
        for b in 1..B {
            dys[b] = (y8s[b].as_ptr().add(i * yb) as *const f32).read_unaligned();
        }
        for j in 0..4 {

            let sh_l = scale_shuffle_k4(2 * j);
            let sh_h = scale_shuffle_k4(2 * j + 1);
            let scale_l = _mm256_shuffle_epi8(scales, sh_l);
            let scale_h = _mm256_shuffle_epi8(scales, sh_h);
            let q4bits = _mm256_loadu_si256(q4 as *const __m256i);
            q4 = q4.add(32);
            let q4l = _mm256_and_si256(q4bits, m4);
            let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            for b in 0..B {
                let q8l = _mm256_loadu_si256(q8p[b] as *const __m256i);
                let q8h = _mm256_loadu_si256(q8p[b].add(32) as *const __m256i);
                q8p[b] = q8p[b].add(64);
                let mut p16l = _mm256_maddubs_epi16(q4l, q8l);
                p16l = _mm256_madd_epi16(scale_l, p16l);
                let mut p16h = _mm256_maddubs_epi16(q4h, q8h);
                p16h = _mm256_madd_epi16(scale_h, p16h);
                sumi[b] = _mm256_add_epi32(sumi[b], _mm256_add_epi32(p16l, p16h));
            }
        }
        for b in 0..B {
            let d = dys[b] * xd;
            acc[b] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[b]), acc[b]);
        }
    }
    for b in 0..B {
        let mut tmp = [0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), acc[b]);
        let mut tm2 = [0f32; 4];
        _mm_storeu_ps(tm2.as_mut_ptr(), acc_m[b]);
        out[b] = tmp.iter().sum::<f32>() + tm2.iter().sum::<f32>();
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn fp16_bits(p: *const u16) -> f32 {
    half::f16::from_bits(p.read_unaligned()).to_f32()
}

#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn vec_dot_iq4xs_q8k(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = n / 256;
    let values128 = _mm_loadu_si128(crate::tables::KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let m4b = _mm_set1_epi8(0x0f);
    let mut accum = _mm256_setzero_ps();
    for ibl in 0..nb {
        let xb = raw.as_ptr().add(ibl * 136);
        let yb = y8.as_ptr().add(ibl * 292);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb, *xb.add(1)]));
        let dy = (yb as *const f32).read_unaligned();
        let scales_l = xb.add(4);
        let mut sh = u16::from_le_bytes([*xb.add(2), *xb.add(3)]) as i32;
        let mut sumi1 = _mm256_setzero_si256();
        let mut sumi2 = _mm256_setzero_si256();
        let mut qs = xb.add(8);
        let mut q8 = yb.add(4);
        for ib in (0..8).step_by(2) {
            let q4bits_1 = _mm_loadu_si128(qs as *const __m128i);
            let q4bits_2 = _mm_loadu_si128(qs.add(16) as *const __m128i);
            qs = qs.add(32);
            let q8b_1 = _mm256_loadu_si256(q8 as *const __m256i);
            let q8b_2 = _mm256_loadu_si256(q8.add(32) as *const __m256i);
            q8 = q8.add(64);
            let q4b_1 = _mm256_set_m128i(
                _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b)),
            );
            let q4b_2 = _mm256_set_m128i(
                _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b)),
            );
            let p16_1 = mul_add_epi8(q4b_1, q8b_1);
            let p16_2 = mul_add_epi8(q4b_2, q8b_2);
            let sl = *scales_l.add(ib / 2) as i32;
            let ls1 = (((sl & 0xf) | ((sh << 4) & 0x30)) - 32) as i16;
            let ls2 = (((sl >> 4) | ((sh << 2) & 0x30)) - 32) as i16;
            sh >>= 4;
            let p_1 = _mm256_madd_epi16(p16_1, _mm256_set1_epi16(ls1));
            let p_2 = _mm256_madd_epi16(p16_2, _mm256_set1_epi16(ls2));
            sumi1 = _mm256_add_epi32(p_1, sumi1);
            sumi2 = _mm256_add_epi32(p_2, sumi2);
        }
        let d = _mm256_set1_ps(dx * dy);
        accum = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accum);
    }
    hsum_float_8(accum)
}

#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn vec_dot_q6k_q8k(raw: &[u8], y8: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = n / 256;
    let m3 = _mm256_set1_epi8(3);
    let m15 = _mm256_set1_epi8(15);
    let mut acc = _mm256_setzero_ps();
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * 210);
        let yb = y8.as_ptr().add(i * 292);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb.add(208), *xb.add(209)]));
        let dy = (yb as *const f32).read_unaligned();
        let d = dx * dy;

        let q8sums = _mm256_loadu_si256(yb.add(260) as *const __m256i);
        let scales = _mm_loadu_si128(xb.add(192) as *const __m128i);
        let scales_16 = _mm256_cvtepi8_epi16(scales);
        let q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);

        let mut sumi = _mm256_setzero_si256();
        let mut qoff = 0usize;
        let mut hoff = 128usize;
        let mut yoff = 4usize;
        let mut is = 0usize;
        for _j in 0..2 {
            let q4bits1 = _mm256_loadu_si256(xb.add(qoff) as *const __m256i);
            let q4bits2 = _mm256_loadu_si256(xb.add(qoff + 32) as *const __m256i);
            let q4bitsh = _mm256_loadu_si256(xb.add(hoff) as *const __m256i);
            qoff += 64;
            hoff += 32;

            let q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsh, m3), 4);
            let q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsh, _mm256_set1_epi8(12)), 2);
            let q4h_2 = _mm256_and_si256(q4bitsh, _mm256_set1_epi8(48));
            let q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsh, _mm256_set1_epi8(-64)), 2);

            let q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            let q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            let q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            let q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

            let q8_0 = _mm256_loadu_si256(yb.add(yoff) as *const __m256i);
            let q8_1 = _mm256_loadu_si256(yb.add(yoff + 32) as *const __m256i);
            let q8_2 = _mm256_loadu_si256(yb.add(yoff + 64) as *const __m256i);
            let q8_3 = _mm256_loadu_si256(yb.add(yoff + 96) as *const __m256i);
            yoff += 128;

            let mut p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
            let mut p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
            let mut p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
            let mut p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

            let sh = |row: usize| -> __m128i {
                let mut b = [0u8; 16];
                for k in 0..16 {
                    b[k] = (2 * row + k / 8) as u8;
                }
                _mm_loadu_si128(b.as_ptr() as *const __m128i)
            };
            let sc0 = _mm_shuffle_epi8(scales, sh(is));
            let sc1 = _mm_shuffle_epi8(scales, sh(is + 1));
            let sc2 = _mm_shuffle_epi8(scales, sh(is + 2));
            let sc3 = _mm_shuffle_epi8(scales, sh(is + 3));
            is += 4;

            p16_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(sc0), p16_0);
            p16_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(sc1), p16_1);
            p16_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(sc2), p16_2);
            p16_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(sc3), p16_3);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
        }
        sumi = _mm256_sub_epi32(sumi, q8sclsub);
        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum_float_8(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q6k_q8k_batchn<const B: usize>(raw: &[u8], y8s: &[&[u8]; B], n: usize, out: &mut [f32; B]) {
    use std::arch::x86_64::*;
    let nb = n / 256;
    let m3 = _mm256_set1_epi8(3);
    let m15 = _mm256_set1_epi8(15);
    let mut acc = [_mm256_setzero_ps(); B];
    for i in 0..nb {
        let xb = raw.as_ptr().add(i * 210);
        let dx = fp16_to_f32(u16::from_le_bytes([*xb.add(208), *xb.add(209)]));

        let scales = _mm_loadu_si128(xb.add(192) as *const __m128i);
        let scales_16 = _mm256_cvtepi8_epi16(scales);

        let mut q8sclsub = [_mm256_setzero_si256(); B];
        let mut dys = [0f32; B];
        for b in 0..B {
            let yb = y8s[b].as_ptr().add(i * 292);
            dys[b] = (yb as *const f32).read_unaligned();
            let q8sums = _mm256_loadu_si256(yb.add(260) as *const __m256i);
            q8sclsub[b] = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
        }

        let mut sumi = [_mm256_setzero_si256(); B];
        let mut qoff = 0usize;
        let mut hoff = 128usize;
        let mut yoff = 4usize;
        let mut is = 0usize;
        for _j in 0..2 {

            let q4bits1 = _mm256_loadu_si256(xb.add(qoff) as *const __m256i);
            let q4bits2 = _mm256_loadu_si256(xb.add(qoff + 32) as *const __m256i);
            let q4bitsh = _mm256_loadu_si256(xb.add(hoff) as *const __m256i);
            qoff += 64;
            hoff += 32;

            let q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsh, m3), 4);
            let q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsh, _mm256_set1_epi8(12)), 2);
            let q4h_2 = _mm256_and_si256(q4bitsh, _mm256_set1_epi8(48));
            let q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsh, _mm256_set1_epi8(-64)), 2);

            let q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            let q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            let q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            let q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

            let sh = |row: usize| -> __m128i {
                let mut b = [0u8; 16];
                for k in 0..16 {
                    b[k] = (2 * row + k / 8) as u8;
                }
                _mm_loadu_si128(b.as_ptr() as *const __m128i)
            };
            let sc0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, sh(is)));
            let sc1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, sh(is + 1)));
            let sc2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, sh(is + 2)));
            let sc3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, sh(is + 3)));
            is += 4;

            for b in 0..B {
                let yb = y8s[b].as_ptr().add(i * 292);
                let q8_0 = _mm256_loadu_si256(yb.add(yoff) as *const __m256i);
                let q8_1 = _mm256_loadu_si256(yb.add(yoff + 32) as *const __m256i);
                let q8_2 = _mm256_loadu_si256(yb.add(yoff + 64) as *const __m256i);
                let q8_3 = _mm256_loadu_si256(yb.add(yoff + 96) as *const __m256i);

                let p16_0 = _mm256_madd_epi16(sc0, _mm256_maddubs_epi16(q4_0, q8_0));
                let p16_1 = _mm256_madd_epi16(sc1, _mm256_maddubs_epi16(q4_1, q8_1));
                let p16_2 = _mm256_madd_epi16(sc2, _mm256_maddubs_epi16(q4_2, q8_2));
                let p16_3 = _mm256_madd_epi16(sc3, _mm256_maddubs_epi16(q4_3, q8_3));

                sumi[b] = _mm256_add_epi32(sumi[b], _mm256_add_epi32(p16_0, p16_1));
                sumi[b] = _mm256_add_epi32(sumi[b], _mm256_add_epi32(p16_2, p16_3));
            }
            yoff += 128;
        }
        for b in 0..B {
            let d = dx * dys[b];
            let sfix = _mm256_sub_epi32(sumi[b], q8sclsub[b]);
            acc[b] = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sfix), acc[b]);
        }
    }
    for b in 0..B {
        out[b] = hsum_float_8(acc[b]);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn scale_shuffle_k4(i: usize) -> std::arch::x86_64::__m256i {
    let mut b = [0u8; 32];
    let lo = (2 * i) as u8;
    let hi = (2 * i + 1) as u8;
    for k in 0..16 {
        b[2 * k] = lo;
        b[2 * k + 1] = hi;
    }
    std::arch::x86_64::_mm256_loadu_si256(b.as_ptr() as *const std::arch::x86_64::__m256i)
}
