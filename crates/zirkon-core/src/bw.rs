use std::time::Instant;

pub const QK: usize = 256;
pub const BLOCK_BYTES: usize = 144;

#[inline]
pub fn fp16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    if exp == 0 {

        let v = (frac as f32) * 5.960_464_477_539_063e-8;
        return if sign == 1 { -v } else { v };
    }
    if exp == 0x1f {
        return f32::from_bits((sign << 31) | (0xff << 23) | (frac << 13));
    }
    let exp32 = exp + (127 - 15);
    f32::from_bits((sign << 31) | (exp32 << 23) | (frac << 13))
}

#[inline]
pub fn fp32_to_fp16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = bits & 0x7fffff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 0x1f {
        return sign | 0x7c00;
    }
    sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
}

pub struct Q4kBlock {
    pub bytes: [u8; BLOCK_BYTES],
}

pub fn make_test_block(seed: u32) -> Q4kBlock {
    let mut bytes = [0u8; BLOCK_BYTES];
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    let mut next = move || {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        (s >> 24) as u8
    };
    let d = fp32_to_fp16(0.01);
    let dm = fp32_to_fp16(0.005);
    bytes[0] = (d & 0xff) as u8;
    bytes[1] = (d >> 8) as u8;
    bytes[2] = (dm & 0xff) as u8;
    bytes[3] = (dm >> 8) as u8;
    for b in bytes[4..].iter_mut() {
        *b = next();
    }
    for b in bytes[4..16].iter_mut() {
        *b &= 0x3f;
    }
    Q4kBlock { bytes }
}

pub struct Q4kMatrix {
    pub data: Vec<u8>,
    pub rows: usize,
    pub cols: usize,
}

impl Q4kMatrix {
    pub fn new(rows: usize, cols: usize) -> Self {
        assert!(cols % QK == 0);
        let blocks_per_row = cols / QK;
        let total = rows * blocks_per_row * BLOCK_BYTES;
        let mut data = Vec::with_capacity(total);
        for i in 0..(rows * blocks_per_row) {
            let blk = make_test_block(i as u32);
            data.extend_from_slice(&blk.bytes);
        }
        Q4kMatrix { data, rows, cols }
    }

    pub fn byte_len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn row_slice(&self, row: usize) -> &[u8] {
        let rb = (self.cols / QK) * BLOCK_BYTES;
        &self.data[row * rb..(row + 1) * rb]
    }
}

#[inline]
fn unpack_scale_min(scales: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4);
        let mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, mn)
    }
}

pub fn matvec_row_scalar(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    let nblocks = row.len() / BLOCK_BYTES;
    for b in 0..nblocks {
        let blk = &row[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
        let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dm = fp16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let xbase = b * QK;
        for j in 0..8usize {
            let (sc, mn) = unpack_scale_min(scales, j);
            let dsc = d * sc as f32;
            let dmn = dm * mn as f32;
            let qoff = j * 16;
            let xoff = xbase + j * 32;
            for k in 0..16 {
                let byte = qs[qoff + k];
                let q0 = (byte & 0x0f) as f32;
                let q1 = (byte >> 4) as f32;
                acc += (dsc * q0 - dmn) * x[xoff + k];
                acc += (dsc * q1 - dmn) * x[xoff + 16 + k];
            }
        }
    }
    acc
}

pub struct ProbeReport {
    pub name: String,
    pub threads: usize,
    pub bytes: u64,
    pub millis: f64,
    pub gbps: f64,
    pub checksum: f64,
}

pub fn probe_stream_read(size: usize, threads: usize) -> ProbeReport {
    let buf = vec![1u8; size];
    let chunk = size / threads;
    let start = Instant::now();
    let mut total = 0u64;
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..threads {
            let slice = &buf[t * chunk..(t + 1) * chunk];
            handles.push(s.spawn(move || {
                let mut acc = 0u64;
                for chunk128 in slice.chunks_exact(4096) {
                    for &b in chunk128.iter().step_by(64) {
                        acc = acc.wrapping_add(b as u64);
                    }
                }
                acc
            }));
        }
        for h in handles {
            total = total.wrapping_add(h.join().unwrap());
        }
    });
    let elapsed = start.elapsed();
    let millis = elapsed.as_secs_f64() * 1000.0;
    ProbeReport {
        name: "stream_read".into(),
        threads,
        bytes: size as u64,
        millis,
        gbps: size as f64 / elapsed.as_secs_f64() / 1e9,
        checksum: total as f64,
    }
}

pub fn probe_matvec(rows: usize, cols: usize, threads: usize, x: &[f32]) -> ProbeReport {
    let mat = Q4kMatrix::new(rows, cols);
    let rows_per_thread = rows / threads;
    let start = Instant::now();
    let mut acc = 0.0f64;
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..threads {
            let mat_ref = &mat;
            let x_ref = x;
            handles.push(s.spawn(move || {
                let mut local = 0.0f32;
                let r0 = t * rows_per_thread;
                let r1 = r0 + rows_per_thread;
                for r in r0..r1 {
                    local += matvec_row_scalar(mat_ref.row_slice(r), x_ref);
                }
                local
            }));
        }
        for h in handles {
            acc += h.join().unwrap() as f64;
        }
    });
    let elapsed = start.elapsed();
    let millis = elapsed.as_secs_f64() * 1000.0;
    let bytes = mat.byte_len() as u64;
    ProbeReport {
        name: "matvec_q4k_scalar".into(),
        threads,
        bytes,
        millis,
        gbps: bytes as f64 / elapsed.as_secs_f64() / 1e9,
        checksum: acc,
    }
}

#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use super::*;
    use core::arch::x86_64::*;

    #[inline]
    pub fn xsum_windows(x: &[f32]) -> Vec<f32> {
        x.chunks_exact(32)
            .map(|w| w.iter().sum())
            .collect()
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn matvec_row_avx2(row: &[u8], x: &[f32], xsum: &[f32]) -> f32 {
        unsafe {
            let nblocks = row.len() / BLOCK_BYTES;
            let mut total = 0.0f32;
            let m0f = _mm_set1_epi8(0x0f);

            for b in 0..nblocks {
                let blk = row.as_ptr().add(b * BLOCK_BYTES);
                let d = fp16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                let dm = fp16_to_f32(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
                let scales = blk.add(4);
                let qs = blk.add(16);
                let xbase = b * QK;

                let mut vacc = _mm256_setzero_ps();
                let mut corr = 0.0f32;
                for j in 0..8usize {
                    let (sc, mn) = unpack_scale_min(std::slice::from_raw_parts(scales, 12), j);
                    let dsc = d * sc as f32;
                    let dmn = dm * mn as f32;

                    let v = _mm_loadu_si128(qs.add(j * 16) as *const __m128i);
                    let lo = _mm_and_si128(v, m0f);
                    let hi = _mm_and_si128(_mm_srli_epi16(v, 4), m0f);

                    let mut acc = _mm256_setzero_ps();
                    let xoff = xbase + j * 32;

                    let lo_lo = _mm256_cvtepu8_epi32(lo);
                    let lo_hi = _mm256_cvtepu8_epi32(_mm_unpackhi_epi64(lo, lo));
                    let hi_lo = _mm256_cvtepu8_epi32(hi);
                    let hi_hi = _mm256_cvtepu8_epi32(_mm_unpackhi_epi64(hi, hi));

                    acc = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(lo_lo),
                        _mm256_loadu_ps(x.as_ptr().add(xoff)),
                        acc,
                    );
                    acc = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(lo_hi),
                        _mm256_loadu_ps(x.as_ptr().add(xoff + 8)),
                        acc,
                    );
                    acc = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(hi_lo),
                        _mm256_loadu_ps(x.as_ptr().add(xoff + 16)),
                        acc,
                    );
                    acc = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(hi_hi),
                        _mm256_loadu_ps(x.as_ptr().add(xoff + 24)),
                        acc,
                    );

                    vacc = _mm256_fmadd_ps(_mm256_set1_ps(dsc), acc, vacc);
                    corr -= dmn * xsum[xoff / 32];
                }
                let mut tmp = [0f32; 8];
                _mm256_storeu_ps(tmp.as_mut_ptr(), vacc);
                total += tmp.iter().sum::<f32>() + corr;
            }
            total
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn matvec_row_avx2_pf(row: &[u8], x: &[f32], xsum: &[f32], next_row: Option<&[u8]>) -> f32 {
        unsafe {
            if let Some(nr) = next_row {
                let mut p = nr.as_ptr();
                let end = nr.as_ptr().add(nr.len().min(4096));
                while p < end {
                    _mm_prefetch(p as *const i8, _MM_HINT_T0);
                    p = p.add(256);
                }
            }
            matvec_row_avx2(row, x, xsum)
        }
    }

    pub fn probe_matvec_avx2_cfg(
        rows: usize,
        cols: usize,
        threads: usize,
        x: &[f32],
        reps: usize,
        prefetch: bool,
    ) -> ProbeReport {
        let mat = Q4kMatrix::new(rows, cols);
        let xsum = xsum_windows(x);
        let rows_per_thread = rows / threads;
        let mut best_ms = f64::MAX;
        let mut acc = 0.0f64;
        for _rep in 0..reps.max(1) {
            let start = Instant::now();
            acc = 0.0;
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for t in 0..threads {
                    let mat_ref = &mat;
                    let x_ref = x;
                    let xs_ref = &xsum;
                    handles.push(s.spawn(move || {
                        let mut local = 0.0f32;
                        let r0 = t * rows_per_thread;
                        let r1 = r0 + rows_per_thread;
                        for r in r0..r1 {
                            local += if prefetch {
                                let next = if r + 1 < r1 {
                                    Some(mat_ref.row_slice(r + 1))
                                } else {
                                    None
                                };
                                unsafe { matvec_row_avx2_pf(mat_ref.row_slice(r), x_ref, xs_ref, next) }
                            } else {
                                unsafe { matvec_row_avx2(mat_ref.row_slice(r), x_ref, xs_ref) }
                            };
                        }
                        local
                    }));
                }
                for h in handles {
                    acc += h.join().unwrap() as f64;
                }
            });
            best_ms = best_ms.min(start.elapsed().as_secs_f64() * 1000.0);
        }
        let bytes = mat.byte_len() as u64;
        ProbeReport {
            name: if prefetch { "matvec_q4k_avx2_pf".into() } else { "matvec_q4k_avx2".into() },
            threads,
            bytes,
            millis: best_ms,
            gbps: bytes as f64 / (best_ms / 1000.0) / 1e9,
            checksum: acc,
        }
    }

    pub fn probe_matvec_avx2(rows: usize, cols: usize, threads: usize, x: &[f32]) -> ProbeReport {
        probe_matvec_avx2_cfg(rows, cols, threads, x, 1, false)
    }
}

#[cfg(target_arch = "x86_64")]
pub mod bf16 {
    use super::*;
    use core::arch::x86_64::*;

    pub struct Bf16Matrix {
        pub rows: usize,
        pub cols: usize,
        pub data: Vec<u16>,
    }

    impl Bf16Matrix {
        pub fn new(rows: usize, cols: usize) -> Self {
            let mut data = vec![0u16; rows * cols];
            let mut s = 12345u32;
            for v in data.iter_mut() {
                s = s.wrapping_mul(1103515245).wrapping_add(12345);
                let f = ((s >> 16) as f32 / 32768.0) - 0.5;
                *v = (f.to_bits() >> 16) as u16;
            }
            Self { rows, cols, data }
        }
        pub fn byte_len(&self) -> usize {
            self.data.len() * 2
        }
        pub fn row(&self, r: usize) -> &[u16] {
            &self.data[r * self.cols..(r + 1) * self.cols]
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn matvec_row_bf16(row: &[u16], x: &[f32]) -> f32 {
        unsafe {
            let n = row.len();
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let rp = row.as_ptr();
            let xp = x.as_ptr();
            let mut i = 0usize;
            while i + 16 <= n {
                let w0 = _mm_loadu_si128(rp.add(i) as *const __m128i);
                let w1 = _mm_loadu_si128(rp.add(i + 8) as *const __m128i);
                let f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w0), 16));
                let f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w1), 16));
                acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xp.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp.add(i + 8)), acc1);
                i += 16;
            }
            let acc = _mm256_add_ps(acc0, acc1);
            let mut tmp = [0f32; 8];
            _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
            let mut total: f32 = tmp.iter().sum();
            while i < n {
                total += fp16like_bf16(*row.get_unchecked(i)) * x[i];
                i += 1;
            }
            total
        }
    }

    #[inline]
    fn fp16like_bf16(h: u16) -> f32 {
        f32::from_bits((h as u32) << 16)
    }

    pub fn probe_matvec_bf16(rows: usize, cols: usize, threads: usize, x: &[f32], reps: usize) -> ProbeReport {
        let mat = Bf16Matrix::new(rows, cols);
        let rows_per_thread = rows / threads;
        let mut best_ms = f64::MAX;
        let mut acc = 0.0f64;
        for _ in 0..reps.max(1) {
            let start = Instant::now();
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for t in 0..threads {
                    let mat_ref = &mat;
                    let x_ref = x;
                    handles.push(s.spawn(move || {
                        let mut local = 0.0f32;
                        let r0 = t * rows_per_thread;
                        for r in r0..(r0 + rows_per_thread) {
                            local += unsafe { matvec_row_bf16(mat_ref.row(r), x_ref) };
                        }
                        local
                    }));
                }
                acc = handles.into_iter().map(|h| h.join().unwrap() as f64).sum();
            });
            best_ms = best_ms.min(start.elapsed().as_secs_f64() * 1000.0);
        }
        let bytes = mat.byte_len() as u64;
        ProbeReport {
            name: "matvec_bf16_avx2".into(),
            threads,
            bytes,
            millis: best_ms,
            gbps: bytes as f64 / (best_ms / 1000.0) / 1e9,
            checksum: acc,
        }
    }
}
