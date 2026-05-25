pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

pub fn rope(x: &mut [f32], pos: usize, freq_base: f32, head_dim: usize) {
    let half = head_dim / 2;
    for i in 0..half {
        let freq = 1.0 / freq_base.powf(2.0 * i as f32 / head_dim as f32);
        let angle = pos as f32 * freq;
        let (s, c) = angle.sin_cos();
        let x0 = x[i];
        let x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
    }
}

#[cfg(target_arch = "x86_64")]
pub fn matvec_bf16(row_major: &[u16], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    for r in 0..rows {
        let row = &row_major[r * cols..(r + 1) * cols];
        out[r] = unsafe { crate::bw::bf16::matvec_row_bf16(row, x) };
    }
}

pub fn matvec_f32(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        out[r] = row.iter().zip(x).map(|(a, b)| a * b).sum();
    }
}

#[inline]
pub fn fma_scaled(out: &mut [f32], src: &[f32], scale: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { fma_scaled_avx2(out, src, scale) };
        }
    }
    for i in 0..out.len() {
        out[i] += src[i] * scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn fma_scaled_avx2(out: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::*;
    let n = out.len();
    let s = _mm256_set1_ps(scale);
    let mut i = 0;
    while i + 8 <= n {
        let o = _mm256_loadu_ps(out.as_ptr().add(i));
        let x = _mm256_loadu_ps(src.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_add_ps(o, _mm256_mul_ps(x, s)));
        i += 8;
    }
    while i < n {
        out[i] += src[i] * scale;
        i += 1;
    }
}

#[inline]
pub fn mul_scale_into(out: &mut [f32], src: &[f32], scale: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { mul_scale_avx2(out, src, scale) };
        }
    }
    for i in 0..out.len() {
        out[i] = src[i] * scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mul_scale_avx2(out: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::*;
    let n = out.len();
    let s = _mm256_set1_ps(scale);
    let mut i = 0;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(src.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(x, s));
        i += 8;
    }
    while i < n {
        out[i] = src[i] * scale;
        i += 1;
    }
}
