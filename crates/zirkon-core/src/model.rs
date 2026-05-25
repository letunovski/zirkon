use crate::dequant::dequant_row;
use crate::store::WeightStore;
use zirkon_gguf::{GgmlType, Value};

thread_local! {
    static ACC_POS: std::cell::RefCell<[usize; 4]> = std::cell::RefCell::new([0; 4]);
}

pub struct Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub head_dim_swa: usize,
    pub head_dim_full: usize,
    pub kv_heads: Vec<usize>,
    pub swa_pattern: Vec<bool>,
    pub sliding_window: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff: usize,
    pub rope_base_full: f32,
    pub rope_base_swa: f32,
    pub norm_eps: f32,
    pub softcap: f32,
    pub vocab: usize,
}

pub struct Gemma4<'a> {
    pub store: &'a WeightStore,
    pub cfg: Config,
    pub rope_freqs: Vec<f32>,
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (x * 0.7978845608028654 * (1.0 + 0.044715 * x * x)).tanh())
}

pub fn rms_norm_inplace(x: &mut [f32], w: Option<&[f32]>, eps: f32) {
    let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    match w {
        Some(w) => x.iter_mut().zip(w).for_each(|(v, wv)| *v = *v * inv * wv),
        None => x.iter_mut().for_each(|v| *v *= inv),
    }
}

thread_local! {
    static Q8K_MEMO: std::cell::RefCell<(usize, usize, Vec<u8>, u32, u32, u32)> = std::cell::RefCell::new((0, 0, Vec::new(), 0, 0, 0));
}

pub fn quantize_q8k_memo(x: &[f32], out: &mut [u8]) {

    let s0 = x.first().copied().unwrap_or(0.0).to_bits();
    let s1 = x.get(x.len() / 2).copied().unwrap_or(0.0).to_bits();
    let s2 = x.last().copied().unwrap_or(0.0).to_bits();
    let key = (x.as_ptr() as usize, x.len());
    Q8K_MEMO.with(|m| {
        let mut m = m.borrow_mut();
        if m.0 == key.0 && m.1 == key.1 && !m.2.is_empty() {
            let sm = (m.3, m.4, m.5);
            if sm == (s0, s1, s2) {
                out.copy_from_slice(&m.2);
                return;
            }
        }
        crate::simd::quantize_q8_k(x, out);
        m.0 = key.0;
        m.1 = key.1;
        m.2.clear();
        m.2.extend_from_slice(out);
        m.3 = s0;
        m.4 = s1;
        m.5 = s2;
    });
}

thread_local! {
    static Q80_MEMO: std::cell::RefCell<[(usize, usize, u32, u32, u32, Vec<u8>); 8]> =
        std::cell::RefCell::new(Default::default());
    static Q80_MEMO_POS: std::cell::Cell<usize> = std::cell::Cell::new(0);
}

pub fn quantize_q80_memo(x: &[f32], out: &mut [u8]) {
    if std::env::var("ZK_NO_MEMO").is_ok() {
        crate::simd::quantize_q8_0(x, out);
        return;
    }
    let s0 = x.first().copied().unwrap_or(0.0).to_bits();
    let s1 = x.get(x.len() / 2).copied().unwrap_or(0.0).to_bits();
    let s2 = x.last().copied().unwrap_or(0.0).to_bits();
    let key = (x.as_ptr() as usize, x.len());
    Q80_MEMO.with(|m| {
        let mut entries = m.borrow_mut();
        for e in entries.iter() {
            if e.0 == key.0 && e.1 == key.1 && !e.5.is_empty() && (e.2, e.3, e.4) == (s0, s1, s2) {
                out.copy_from_slice(&e.5);
                return;
            }
        }
        crate::simd::quantize_q8_0(x, out);
        let pos = Q80_MEMO_POS.with(|p| {
            let v = p.get();
            p.set((v + 1) % 8);
            v
        });
        let e = &mut entries[pos];
        e.0 = key.0;
        e.1 = key.1;
        e.2 = s0;
        e.3 = s1;
        e.4 = s2;
        e.5.clear();
        e.5.extend_from_slice(out);
    });
}

fn matvec_rows_iq4nl_fast(raw: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32], threads: usize) {
    let row_bytes = cols / 32 * 18;
    let mut y8 = vec![0u8; cols / 32 * 34];
    crate::simd::quantize_q8_0(x, &mut y8);
    let _ = threads;
    let optr = out.as_mut_ptr() as usize;
    let base = raw.as_ptr() as usize;
    let y8p = y8.as_ptr() as usize;
    let replicas = crate::store::replica_bases_for(base).cloned();
    crate::pool::parallel_for_split_node(rows, row_bytes, move |node, r0, r1| {
        let wbase = match &replicas {
            Some(b) => b[node.min(b.len() - 1)],
            None => base,
        };
        for r in r0..r1 {
            let rb = unsafe { std::slice::from_raw_parts((wbase + r * row_bytes) as *const u8, row_bytes) };
            let y = unsafe { std::slice::from_raw_parts(y8p as *const u8, cols / 32 * 34) };
            let v = crate::simd::matvec_row_fast(GgmlType::Iq4Nl, rb, cols, y);
            unsafe { *(optr as *mut f32).add(r) = v };
        }
    });
}

fn matvec_rows_q8k_fast(raw: &[u8], ty: zirkon_gguf::GgmlType, rows: usize, cols: usize, x: &[f32], out: &mut [f32], threads: usize) {
    let (bs, ts) = ty.block_shape().unwrap();
    let row_bytes = cols / bs * ts;
    let mut y8 = vec![0u8; cols / 256 * 292];
    quantize_q8k_memo(x, &mut y8);
    let _ = threads;
    let optr = out.as_mut_ptr() as usize;
    let base = raw.as_ptr() as usize;
    let y8p = y8.as_ptr() as usize;
    let ylen = cols / 256 * 292;
    let replicas = crate::store::replica_bases_for(base).cloned();
    crate::pool::parallel_for_split_node(rows, row_bytes, move |node, r0, r1| {
        let wbase = match &replicas {
            Some(b) => b[node.min(b.len() - 1)],
            None => base,
        };
        for r in r0..r1 {
            let rb = unsafe { std::slice::from_raw_parts((wbase + r * row_bytes) as *const u8, row_bytes) };
            let y = unsafe { std::slice::from_raw_parts(y8p as *const u8, ylen) };
            let v = crate::simd::matvec_row_fast(ty, rb, cols, y);
            unsafe { *(optr as *mut f32).add(r) = v };
        }
    });
}

pub fn matvec_rows_pub(raw: &[u8], ty: GgmlType, rows: usize, cols: usize, x: &[f32], out: &mut [f32], threads: usize) {
    matvec_rows(raw, ty, rows, cols, x, out, threads);
}

pub fn matvec_rows_q8k_serial(raw: &[u8], ty: zirkon_gguf::GgmlType, rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    let (bs, ts) = ty.block_shape().expect("quant");
    let row_bytes = cols / bs * ts;
    let fast = matches!(ty, zirkon_gguf::GgmlType::Iq3Xxs | zirkon_gguf::GgmlType::Iq2S | zirkon_gguf::GgmlType::Iq3S | zirkon_gguf::GgmlType::Q5K | zirkon_gguf::GgmlType::Iq2Xxs | zirkon_gguf::GgmlType::Q4K | zirkon_gguf::GgmlType::Q6K | zirkon_gguf::GgmlType::Iq4Xs | GgmlType::Q2K);
    if fast {
        let mut y8 = vec![0u8; cols / 256 * 292];
        quantize_q8k_memo(x, &mut y8);
        for r in 0..rows {
            let rb = &raw[r * row_bytes..(r + 1) * row_bytes];
            out[r] = crate::simd::matvec_row_fast(ty, rb, cols, &y8);
        }
    } else {
        let mut scratch = vec![0f32; cols];
        for r in 0..rows {
            let rb = &raw[r * row_bytes..(r + 1) * row_bytes];
            dequant_row(ty, rb, &mut scratch);
            out[r] = scratch.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
        }
    }
}

pub fn matvec_rows_batch4(
    raw: &[u8],
    ty: GgmlType,
    rows: usize,
    cols: usize,
    xs: &[&[f32]; 4],
    outs: &mut [&mut [f32]; 4],
) {
    let use_simd = std::env::var("ZK_NO_SIMD").is_err();
    let (bs, ts) = ty.block_shape().expect("quant type");
    let row_bytes = cols / bs * ts;
    let q8k = matches!(ty, GgmlType::Iq3Xxs | GgmlType::Iq2S | GgmlType::Iq3S | GgmlType::Q5K | GgmlType::Iq2Xxs | GgmlType::Q4K | GgmlType::Q6K | GgmlType::Iq4Xs | GgmlType::Q2K);

    let mut y8s: Vec<Vec<u8>> = Vec::new();
    for b in 0..4 {
        if use_simd && q8k {
            let mut y = vec![0u8; cols / 256 * 292];
            let __qt = std::time::Instant::now();
            quantize_q8k_memo(xs[b], &mut y);
            crate::glm::PROF_DETAIL_NS[12].fetch_add(__qt.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            y8s.push(y);
        } else if use_simd && ty == GgmlType::Iq4Nl {
            let mut y = vec![0u8; cols / 32 * 34];
            quantize_q80_memo(xs[b], &mut y);
            y8s.push(y);
        } else {
            y8s.push(Vec::new());
        }
    }
    let out_ptrs: [usize; 4] = core::array::from_fn(|b| outs[b].as_mut_ptr() as usize);
    let y8s = &y8s;
    let xs = xs;
    let mmap_base = raw.as_ptr() as usize;
    let replicas = crate::store::replica_bases_for(mmap_base).cloned();
    crate::pool::parallel_for_split_node(rows, row_bytes, move |node, r0, r1| {
        let base = match &replicas {
            Some(b) => b[node.min(b.len() - 1)],
            None => mmap_base,
        };
        for r in r0..r1 {
            let rb = unsafe { std::slice::from_raw_parts((base + r * row_bytes) as *const u8, row_bytes) };
            if use_simd && ty == GgmlType::Iq2Xxs {
                let yrefs: [&[u8]; 4] = core::array::from_fn(|b| &y8s[b][..]);
                let mut o = [0f32; 4];
                unsafe { crate::simd::vec_dot_iq2xxs_q8k_batch4(rb, &yrefs, cols, &mut o) };
                for b in 0..4 {
                    unsafe { *(out_ptrs[b] as *mut f32).add(r) = o[b]; }
                }
            } else if use_simd && ty == GgmlType::Iq3Xxs {
                let yrefs: [&[u8]; 4] = core::array::from_fn(|b| &y8s[b][..]);
                let mut o = [0f32; 4];
                unsafe { crate::simd::vec_dot_iq3xxs_q8k_batch4(rb, &yrefs, cols, &mut o) };
                for b in 0..4 {
                    unsafe { *(out_ptrs[b] as *mut f32).add(r) = o[b]; }
                }
            } else if use_simd && ty == GgmlType::Iq4Nl {
                let yrefs: [&[u8]; 4] = core::array::from_fn(|b| &y8s[b][..]);
                let mut o = [0f32; 4];
                unsafe { crate::simd::vec_dot_iq4nl_q8_0_batch4(rb, &yrefs, cols, &mut o) };
                for b in 0..4 {
                    unsafe { *(out_ptrs[b] as *mut f32).add(r) = o[b]; }
                }
            } else if use_simd && ty == GgmlType::Iq3S {
                let yrefs: [&[u8]; 4] = core::array::from_fn(|b| &y8s[b][..]);
                let mut o = [0f32; 4];
                unsafe { crate::simd::vec_dot_iq3s_q8k_batch4(rb, &yrefs, cols, &mut o) };
                for b in 0..4 {
                    unsafe { *(out_ptrs[b] as *mut f32).add(r) = o[b]; }
                }
            } else if use_simd && ty == GgmlType::Q5K {
                let yrefs: [&[u8]; 4] = core::array::from_fn(|b| &y8s[b][..]);
                let mut o = [0f32; 4];
                unsafe { crate::simd::vec_dot_q5k_q8k_batch4(rb, &yrefs, cols, &mut o) };
                for b in 0..4 {
                    unsafe { *(out_ptrs[b] as *mut f32).add(r) = o[b]; }
                }
            } else if use_simd && ty == GgmlType::Iq2S {
                let yrefs: [&[u8]; 4] = core::array::from_fn(|b| &y8s[b][..]);
                let mut o = [0f32; 4];
                unsafe { crate::simd::vec_dot_iq2s_q8k_batch4(rb, &yrefs, cols, &mut o) };
                for b in 0..4 {
                    unsafe { *(out_ptrs[b] as *mut f32).add(r) = o[b]; }
                }
            } else {
                for b in 0..4 {
                    let v = if use_simd && (q8k || ty == GgmlType::Iq4Nl) {
                        crate::simd::matvec_row_fast(ty, rb, cols, &y8s[b])
                    } else {
                        let mut scratch = vec![0f32; cols];
                        dequant_row(ty, rb, &mut scratch);
                        scratch.iter().zip(xs[b].iter()).map(|(a, x)| a * x).sum::<f32>()
                    };
                    unsafe { *(out_ptrs[b] as *mut f32).add(r) = v; }
                }
            }
        }
    });
}

pub fn row_dot_shared(ty: GgmlType, row: &[u8], cols: usize, y8users: &[&[u8]], outs: &mut [f32]) {
    use crate::simd::*;
    let has_batchn = matches!(ty, GgmlType::Iq2Xxs | GgmlType::Iq3Xxs | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K);
    if !has_batchn {
        for (u, y8) in y8users.iter().enumerate() {
            outs[u] = matvec_row_fast(ty, row, cols, y8);
        }
        return;
    }
    let mut u0 = 0;
    while u0 < y8users.len() {
        let g = (y8users.len() - u0).min(4);
        macro_rules! grp {
            ($b:expr) => {{
                let mut yr: [&[u8]; $b] = [&[]; $b];
                for gi in 0..$b {
                    yr[gi] = y8users[u0 + gi];
                }
                let mut o = [0f32; $b];
                unsafe {
                    match ty {
                        GgmlType::Iq2Xxs => {
                            if crate::iq2dot::has_vbmi_iq2() {
                                crate::iq2dot::vec_dot_iq2xxs_q8k_vbmi_batchn::<$b>(row, &yr, cols, &mut o)
                            } else {
                                vec_dot_iq2xxs_q8k_batchn::<$b>(row, &yr, cols, &mut o)
                            }
                        }
                        GgmlType::Iq3Xxs => vec_dot_iq3xxs_q8k_batchn::<$b>(row, &yr, cols, &mut o),
                        GgmlType::Q4K => vec_dot_q4k_q8k_batchn::<$b>(row, &yr, cols, &mut o),
                        GgmlType::Q5K => vec_dot_q5k_q8k_batchn::<$b>(row, &yr, cols, &mut o),
                        GgmlType::Q6K => vec_dot_q6k_q8k_batchn::<$b>(row, &yr, cols, &mut o),
                        _ => unreachable!(),
                    }
                }
                for gi in 0..$b {
                    outs[u0 + gi] = o[gi];
                }
            }};
        }
        match g {
            1 => grp!(1),
            2 => grp!(2),
            3 => grp!(3),
            _ => grp!(4),
        }
        u0 += g;
    }
}

pub fn matvec_rows_batchn<const B: usize>(
    raw: &[u8],
    ty: GgmlType,
    rows: usize,
    cols: usize,
    xs: &[&[f32]; B],
    outs: &mut [&mut [f32]; B],
) {
    let use_simd = std::env::var("ZK_NO_SIMD").is_err();
    let (bs, ts) = ty.block_shape().expect("quant type");
    let row_bytes = cols / bs * ts;
    let q8k = matches!(ty, GgmlType::Iq3Xxs | GgmlType::Iq2S | GgmlType::Iq3S | GgmlType::Q5K | GgmlType::Iq2Xxs | GgmlType::Q4K | GgmlType::Q6K | GgmlType::Iq4Xs | GgmlType::Q2K);
    let mut y8s: Vec<Vec<u8>> = Vec::new();
    for b in 0..B {
        if use_simd && q8k {
            let mut y = vec![0u8; cols / 256 * 292];
            let __qt = std::time::Instant::now();
            quantize_q8k_memo(xs[b], &mut y);
            crate::glm::PROF_DETAIL_NS[12].fetch_add(__qt.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            y8s.push(y);
        } else if use_simd && (ty == GgmlType::Iq4Nl || ty == GgmlType::Q8_0) {
            let mut y = vec![0u8; cols / 32 * 34];
            let __qt = std::time::Instant::now();
            quantize_q80_memo(xs[b], &mut y);
            crate::glm::PROF_DETAIL_NS[12].fetch_add(__qt.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            y8s.push(y);
        } else {
            y8s.push(Vec::new());
        }
    }

    let dys: Vec<Vec<f32>> = if use_simd && ty == GgmlType::Q8_0 {
        y8s.iter().map(|y| unsafe { crate::simd::q8_0_scales_f32(y, cols / 32) }).collect()
    } else {
        Vec::new()
    };

    let mut y8pad: Vec<&[u8]> = y8s.iter().map(|v| &v[..]).collect();
    while y8pad.len() < 4 {
        y8pad.push(y8s[B - 1].as_slice());
    }
    let y4: [&[u8]; 4] = [y8pad[0], y8pad[1], y8pad[2], y8pad[3]];
    let out_ptrs: [usize; B] = core::array::from_fn(|b| outs[b].as_mut_ptr() as usize);
    let y8s = &y8s;
    let xs = xs;
    let mmap_base = raw.as_ptr() as usize;
    let replicas = crate::store::replica_bases_for(mmap_base).cloned();
    crate::pool::parallel_for_split_node(rows, row_bytes, move |node, r0, r1| {
        let base = match &replicas {
            Some(b) => b[node.min(b.len() - 1)],
            None => mmap_base,
        };
        for r in r0..r1 {
            let rb = unsafe { std::slice::from_raw_parts((base + r * row_bytes) as *const u8, row_bytes) };
            if use_simd && ty == GgmlType::Iq2Xxs {
                let yrefs: [&[u8]; B] = core::array::from_fn(|b| &y8s[b][..]);
                let mut o = [0f32; B];
                unsafe { crate::simd::vec_dot_iq2xxs_q8k_batchn::<B>(rb, &yrefs, cols, &mut o) };
                for b in 0..B {
                    unsafe { *(out_ptrs[b] as *mut f32).add(r) = o[b]; }
                }
            } else if use_simd && ty == GgmlType::Q4K {
                let yrefs: [&[u8]; B] = core::array::from_fn(|b| &y8s[b][..]);
                let mut o = [0f32; B];
                unsafe { crate::simd::vec_dot_q4k_q8k_batchn::<B>(rb, &yrefs, cols, &mut o) };
                for b in 0..B {
                    unsafe { *(out_ptrs[b] as *mut f32).add(r) = o[b]; }
                }
            } else if use_simd && ty == GgmlType::Iq3Xxs {
                let yrefs: [&[u8]; B] = core::array::from_fn(|b| &y8s[b][..]);
                let mut o = [0f32; B];
                unsafe { crate::simd::vec_dot_iq3xxs_q8k_batchn::<B>(rb, &yrefs, cols, &mut o) };
                for b in 0..B {
                    unsafe { *(out_ptrs[b] as *mut f32).add(r) = o[b]; }
                }
            } else if use_simd && ty == GgmlType::Iq4Nl {

                let mut b0 = 0;
                while b0 < B {
                    let g = (B - b0).min(4);
                    let mut yg: [&[u8]; 4] = [&y8s[b0][..]; 4];
                    for gi in 0..g {
                        yg[gi] = &y8s[b0 + gi][..];
                    }
                    let mut o = [0f32; 4];
                    unsafe { crate::simd::vec_dot_iq4nl_q8_0_batch4(rb, &yg, cols, &mut o) };
                    for gi in 0..g {
                        unsafe { *(out_ptrs[b0 + gi] as *mut f32).add(r) = o[gi]; }
                    }
                    b0 += g;
                }
            } else if use_simd && ty == GgmlType::Iq3S {

                let mut b0 = 0;
                while b0 < B {
                    let g = (B - b0).min(4);
                    let mut yg: [&[u8]; 4] = [&y8s[b0][..]; 4];
                    for gi in 0..g {
                        yg[gi] = &y8s[b0 + gi][..];
                    }
                    let mut o = [0f32; 4];
                    unsafe { crate::simd::vec_dot_iq3s_q8k_batch4(rb, &yg, cols, &mut o) };
                    for gi in 0..g {
                        unsafe { *(out_ptrs[b0 + gi] as *mut f32).add(r) = o[gi]; }
                    }
                    b0 += g;
                }
            } else if use_simd && ty == GgmlType::Q5K {
                let yrefs: [&[u8]; B] = core::array::from_fn(|b| &y8s[b][..]);
                let mut o = [0f32; B];
                unsafe { crate::simd::vec_dot_q5k_q8k_batchn::<B>(rb, &yrefs, cols, &mut o) };
                for b in 0..B {
                    unsafe { *(out_ptrs[b] as *mut f32).add(r) = o[b]; }
                }
            } else if use_simd && ty == GgmlType::Iq2S {

                let mut b0 = 0;
                while b0 < B {
                    let g = (B - b0).min(4);
                    let mut yg: [&[u8]; 4] = [&y8s[b0][..]; 4];
                    for gi in 0..g {
                        yg[gi] = &y8s[b0 + gi][..];
                    }
                    let mut o = [0f32; 4];
                    unsafe { crate::simd::vec_dot_iq2s_q8k_batch4(rb, &yg, cols, &mut o) };
                    for gi in 0..g {
                        unsafe { *(out_ptrs[b0 + gi] as *mut f32).add(r) = o[gi]; }
                    }
                    b0 += g;
                }
            } else if use_simd && ty == GgmlType::Q6K {
                let yrefs: [&[u8]; B] = core::array::from_fn(|b| &y8s[b][..]);
                let mut o = [0f32; B];
                unsafe { crate::simd::vec_dot_q6k_q8k_batchn::<B>(rb, &yrefs, cols, &mut o) };
                for b in 0..B {
                    unsafe { *(out_ptrs[b] as *mut f32).add(r) = o[b]; }
                }
            } else if use_simd && ty == GgmlType::Q8_0 {
                let yrefs: [&[u8]; B] = core::array::from_fn(|b| &y8s[b][..]);
                let mut o = [0f32; B];
                let drefs: [&[f32]; B] = core::array::from_fn(|b| &dys[b][..]);
                unsafe { crate::simd::vec_dot_q8_0_q8_batchn_pre::<B>(rb, &yrefs, &drefs, cols, &mut o) };
                for b in 0..B {
                    unsafe { *(out_ptrs[b] as *mut f32).add(r) = o[b]; }
                }
            } else {
                for b in 0..B {
                    let v = if use_simd && (q8k || ty == GgmlType::Iq4Nl) {
                        crate::simd::matvec_row_fast(ty, rb, cols, &y8s[b])
                    } else {
                        let mut scratch = vec![0f32; cols];
                        dequant_row(ty, rb, &mut scratch);
                        scratch.iter().zip(xs[b].iter()).map(|(a, x)| a * x).sum::<f32>()
                    };
                    unsafe { *(out_ptrs[b] as *mut f32).add(r) = v; }
                }
            }
        }
    });
}

pub fn matvec_rows_batch8(
    raw: &[u8],
    ty: GgmlType,
    rows: usize,
    cols: usize,
    xs: &[&[f32]; 8],
    outs: &mut [&mut [f32]; 8],
) {
    let use_simd = std::env::var("ZK_NO_SIMD").is_err();
    let (bs, ts) = ty.block_shape().expect("quant type");
    let row_bytes = cols / bs * ts;
    let q8k = matches!(ty, GgmlType::Iq3Xxs | GgmlType::Iq2S | GgmlType::Iq3S | GgmlType::Q5K | GgmlType::Iq2Xxs | GgmlType::Q4K | GgmlType::Q6K | GgmlType::Iq4Xs | GgmlType::Q2K);
    let mut y8s: Vec<Vec<u8>> = Vec::new();
    for b in 0..8 {
        if use_simd && q8k {
            let mut y = vec![0u8; cols / 256 * 292];
            let __qt = std::time::Instant::now();
            quantize_q8k_memo(xs[b], &mut y);
            crate::glm::PROF_DETAIL_NS[12].fetch_add(__qt.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            y8s.push(y);
        } else if use_simd && ty == GgmlType::Iq4Nl {
            let mut y = vec![0u8; cols / 32 * 34];
            quantize_q80_memo(xs[b], &mut y);
            y8s.push(y);
        } else {
            y8s.push(Vec::new());
        }
    }
    let out_ptrs: [usize; 8] = core::array::from_fn(|b| outs[b].as_mut_ptr() as usize);
    let y8s = &y8s;
    let xs = xs;
    let mmap_base = raw.as_ptr() as usize;
    let replicas = crate::store::replica_bases_for(mmap_base).cloned();
    crate::pool::parallel_for_split_node(rows, row_bytes, move |node, r0, r1| {
        let base = match &replicas {
            Some(b) => b[node.min(b.len() - 1)],
            None => mmap_base,
        };
        for r in r0..r1 {
            let rb = unsafe { std::slice::from_raw_parts((base + r * row_bytes) as *const u8, row_bytes) };
            let batched = use_simd && matches!(ty, GgmlType::Iq3Xxs | GgmlType::Iq4Nl | GgmlType::Iq3S | GgmlType::Q5K | GgmlType::Iq2S | GgmlType::Iq2Xxs);
            if batched {
                for half in 0..2 {
                    let yrefs: [&[u8]; 4] = core::array::from_fn(|b| &y8s[half * 4 + b][..]);
                    let mut o = [0f32; 4];
                    unsafe {
                        match ty {
                            GgmlType::Iq3Xxs => crate::simd::vec_dot_iq3xxs_q8k_batch4(rb, &yrefs, cols, &mut o),
                            GgmlType::Iq2Xxs => crate::simd::vec_dot_iq2xxs_q8k_batch4(rb, &yrefs, cols, &mut o),
                            GgmlType::Iq4Nl => crate::simd::vec_dot_iq4nl_q8_0_batch4(rb, &yrefs, cols, &mut o),
                            GgmlType::Iq3S => crate::simd::vec_dot_iq3s_q8k_batch4(rb, &yrefs, cols, &mut o),
                            GgmlType::Q5K => crate::simd::vec_dot_q5k_q8k_batch4(rb, &yrefs, cols, &mut o),
                            GgmlType::Iq2S => crate::simd::vec_dot_iq2s_q8k_batch4(rb, &yrefs, cols, &mut o),
                            _ => unreachable!(),
                        }
                    }
                    for b in 0..4 {
                        unsafe { *(out_ptrs[half * 4 + b] as *mut f32).add(r) = o[b]; }
                    }
                }
            } else {
                for b in 0..8 {
                    let v = if use_simd && (q8k || ty == GgmlType::Iq4Nl) {
                        crate::simd::matvec_row_fast(ty, rb, cols, &y8s[b])
                    } else {
                        let mut scratch = vec![0f32; cols];
                        dequant_row(ty, rb, &mut scratch);
                        scratch.iter().zip(xs[b].iter()).map(|(a, x)| a * x).sum::<f32>()
                    };
                    unsafe { *(out_ptrs[b] as *mut f32).add(r) = v; }
                }
            }
        }
    });
}

pub fn matvec_rows(raw: &[u8], ty: GgmlType, rows: usize, cols: usize, x: &[f32], out: &mut [f32], threads: usize) {
    if std::env::var("ZK_NO_SIMD").is_err() {
        if ty == GgmlType::Iq4Nl {
            return matvec_rows_iq4nl_fast(raw, rows, cols, x, out, threads);
        }
        if ty == GgmlType::Q8_0 {
            return crate::simd::matvec_q8(raw, rows, cols, x, out);
        }
        if ty == GgmlType::Iq3Xxs || ty == GgmlType::Iq2S || ty == GgmlType::Iq3S || ty == GgmlType::Q5K || ty == GgmlType::Iq2Xxs || ty == GgmlType::Q4K || ty == GgmlType::Q6K || ty == GgmlType::Iq4Xs || ty == GgmlType::Q2K {
            return matvec_rows_q8k_fast(raw, ty, rows, cols, x, out, threads);
        }
    }
    let (bs, ts) = ty.block_shape().expect("quant type");
    let row_bytes = cols / bs * ts;
    let chunk = rows.div_ceil(threads);
    let out_ptr = out.as_mut_ptr() as usize;
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..threads {
            let r0 = t * chunk;
            let r1 = (r0 + chunk).min(rows);
            if r0 >= r1 {
                break;
            }
            let raw = &raw[r0 * row_bytes..r1 * row_bytes];
            let x = &*x;
            let out_ptr = out_ptr;
            handles.push(s.spawn(move || {
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut((out_ptr + r0 * 4) as *mut f32, r1 - r0)
                };
                let mut scratch = vec![0f32; cols];
                for (ri, row_out) in out_slice.iter_mut().enumerate() {
                    let row_raw = &raw[ri * row_bytes..(ri + 1) * row_bytes];
                    dequant_row(ty, row_raw, &mut scratch);
                    *row_out = scratch.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
}

impl<'a> Gemma4<'a> {
    pub fn new(store: &'a WeightStore) -> Self {
        let g = &store.gguf;
        let arr_u32 = |key: &str, default: Vec<usize>| -> Vec<usize> {
            g.metadata
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| match v {
                    Value::Arr(a) => a
                        .iter()
                        .map(|x| match x {
                            Value::U32(n) => *n as usize,
                            Value::I32(n) => *n as usize,
                            _ => default[0],
                        })
                        .collect(),
                    _ => default.clone(),
                })
                .unwrap_or(default)
        };
        let arr_bool = |key: &str, default: Vec<bool>| -> Vec<bool> {
            g.metadata
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| match v {
                    Value::Arr(a) => a
                        .iter()
                        .map(|x| matches!(x, Value::Bool(true)))
                        .collect(),
                    _ => default.clone(),
                })
                .unwrap_or(default)
        };
        let f32_meta = |key: &str, default: f32| -> f32 {
            g.metadata
                .iter()
                .find(|(k, _)| k == key)
                .and_then(|(_, v)| match v {
                    Value::F32(x) => Some(*x),
                    _ => None,
                })
                .unwrap_or(default)
        };
        let kv = arr_u32("gemma4.attention.head_count_kv", vec![8; 30]);
        let swa = arr_bool("gemma4.attention.sliding_window_pattern", vec![true; 30]);
        let mut rope_freqs = vec![0f32; 256];
        if let Some(t) = g.tensor("rope_freqs.weight") {
            if let Some(raw) = g.tensor_data(t) {
                dequant_row(t.ty, raw, &mut rope_freqs);
            }
        }
        let cfg = Config {
            n_layer: g.meta_u32("gemma4.block_count").unwrap() as usize,
            n_embd: g.meta_u32("gemma4.embedding_length").unwrap() as usize,
            n_head: g.meta_u32("gemma4.attention.head_count").unwrap() as usize,
            head_dim_swa: g.meta_u32("gemma4.attention.key_length_swa").unwrap() as usize,
            head_dim_full: g.meta_u32("gemma4.attention.key_length").unwrap() as usize,
            kv_heads: kv,
            swa_pattern: swa,
            sliding_window: g.meta_u32("gemma4.attention.sliding_window").unwrap() as usize,
            n_expert: g.meta_u32("gemma4.expert_count").unwrap() as usize,
            n_expert_used: g.meta_u32("gemma4.expert_used_count").unwrap() as usize,
            n_ff_exp: g.meta_u32("gemma4.expert_feed_forward_length").unwrap() as usize,
            n_ff: g.meta_u32("gemma4.feed_forward_length").unwrap() as usize,
            rope_base_full: f32_meta("gemma4.rope.freq_base", 1e6),
            rope_base_swa: f32_meta("gemma4.rope.freq_base_swa", 10000.0),
            norm_eps: f32_meta("gemma4.attention.layer_norm_rms_epsilon", 1e-6),
            softcap: f32_meta("gemma4.final_logit_softcapping", 30.0),
            vocab: 262144,
        };
        Gemma4 { store, cfg, rope_freqs }
    }

    fn raw(&self, name: &str) -> (&[u8], GgmlType, Vec<u64>) {
        let t = self.store.get(name).unwrap_or_else(|| panic!("missing tensor {name}"));
        let raw = self.store.raw(t).unwrap();
        (raw, t.ty, t.dims.clone())
    }

    fn f32vec(&self, name: &str) -> Vec<f32> {
        let (raw, ty, dims) = self.raw(name);
        let n: usize = dims.iter().product::<u64>() as usize;
        let mut out = vec![0f32; n];
        dequant_row(ty, raw, &mut out);
        out
    }

    pub fn new_caches(&self) -> Vec<KvCache> {
        (0..self.cfg.n_layer)
            .map(|il| {
                let kvh = self.cfg.kv_heads[il];
                let hd = if self.cfg.swa_pattern[il] { self.cfg.head_dim_swa } else { self.cfg.head_dim_full };
                let win = if self.cfg.swa_pattern[il] { self.cfg.sliding_window } else { 0 };
                KvCache::new_windowed(kvh, hd, win)
            })
            .collect()
    }

    pub fn step_hidden(&self, tok: u32, pos: usize, caches: &mut [KvCache], threads: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let mut x = vec![0f32; cfg.n_embd];
        let embd = self.store.get("token_embd.weight").unwrap();
        let embd_raw = self.store.raw(embd).unwrap();
        let (bs, ts) = embd.ty.block_shape().unwrap();
        let row_bytes = cfg.n_embd / bs * ts;
        self.embed_into(embd_raw, embd.ty, row_bytes, tok, &mut x);
        for il in 0..cfg.n_layer {
            self.forward_layer(&mut x, il, pos, &mut caches[il], threads);
        }
        let out_norm = self.f32vec("output_norm.weight");
        rms_norm_inplace(&mut x, Some(&out_norm), cfg.norm_eps);
        x
    }

    pub fn step_batch4(&self, toks: [u32; 4], pos0: usize, caches: &mut [KvCache], threads: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let embd = self.store.get("token_embd.weight").unwrap();
        let embd_raw = self.store.raw(embd).unwrap();
        let (bs, ts) = embd.ty.block_shape().unwrap();
        let row_bytes = cfg.n_embd / bs * ts;
        let mut xs_vec: Vec<Vec<f32>> = toks
            .iter()
            .map(|&tok| {
                let mut x = vec![0f32; cfg.n_embd];
                self.embed_into(embd_raw, embd.ty, row_bytes, tok, &mut x);
                x
            })
            .collect();
        let mut xs: [Vec<f32>; 4] = [
            xs_vec.remove(0), xs_vec.remove(0), xs_vec.remove(0), xs_vec.remove(0),
        ];
        for il in 0..cfg.n_layer {
            self.forward_layer_batch4(&mut xs, il, pos0, &mut caches[il], threads);
        }
        let out_norm = self.f32vec("output_norm.weight");
        let mut last = xs[3].clone();
        rms_norm_inplace(&mut last, Some(&out_norm), cfg.norm_eps);
        last
    }

    fn forward_layer_batch4(&self, xs: &mut [Vec<f32>; 4], il: usize, pos0: usize, cache: &mut KvCache, threads: usize) {
        let cfg = &self.cfg;
        let eps = cfg.norm_eps;
        let n_embd = cfg.n_embd;
        let swa = cfg.swa_pattern[il];
        let hd = if swa { cfg.head_dim_swa } else { cfg.head_dim_full };
        let n_head = cfg.n_head;
        let n_kv = cfg.kv_heads[il];
        let q_rows = n_head * hd;
        let kv_rows = n_kv * hd;

        let an = self.f32vec(&format!("blk.{il}.attn_norm.weight"));
        let curs: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| {
                let mut c = x.clone();
                rms_norm_inplace(&mut c, Some(&an), eps);
                c
            })
            .collect();

        let (wq_raw, wq_ty, _) = self.raw(&format!("blk.{il}.attn_q.weight"));
        let (wk_raw, wk_ty, _) = self.raw(&format!("blk.{il}.attn_k.weight"));
        let v_name = format!("blk.{il}.attn_v.weight");
        let has_v = self.store.has(&v_name);
        let cur_refs: [&[f32]; 4] = core::array::from_fn(|b| &curs[b][..]);
        let mut qs: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; q_rows]).collect();
        let mut ks: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; kv_rows]).collect();
        let mut vs: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; kv_rows]).collect();
        {
            let mut qo: [&mut [f32]; 4] = qs.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch4(wq_raw, wq_ty, q_rows, n_embd, &cur_refs, &mut qo);
        }
        {
            let mut ko: [&mut [f32]; 4] = ks.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch4(wk_raw, wk_ty, kv_rows, n_embd, &cur_refs, &mut ko);
        }
        if has_v {
            let (wv_raw, wv_ty, _) = self.raw(&v_name);
            let mut vo: [&mut [f32]; 4] = vs.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch4(wv_raw, wv_ty, kv_rows, n_embd, &cur_refs, &mut vo);
        }

        let qn = self.f32vec(&format!("blk.{il}.attn_q_norm.weight"));
        let kn = self.f32vec(&format!("blk.{il}.attn_k_norm.weight"));
        for b in 0..4 {
            for h in 0..n_head {
                let head = &mut qs[b][h * hd..(h + 1) * hd];
                rms_norm_inplace(head, Some(&qn), eps);
                self.rope(head, pos0 + b, swa);
            }
            for h in 0..n_kv {
                let head = &mut ks[b][h * hd..(h + 1) * hd];
                rms_norm_inplace(head, Some(&kn), eps);
                self.rope(head, pos0 + b, swa);
            }
            if !has_v {
                vs[b] = ks[b].clone();
            }
            for h in 0..n_kv {
                let vhead = &mut vs[b][h * hd..(h + 1) * hd];
                rms_norm_inplace(vhead, None, eps);
            }
        }

        for b in 0..4 {
            cache.push(&ks[b], &vs[b]);
        }
        let cache_len = cache.len;

        let group = n_head / n_kv;
        let mut attn_outs: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; n_head * hd]).collect();
        {
            let out_ptrs: [usize; 4] = core::array::from_fn(|b| attn_outs[b].as_mut_ptr() as usize);
            let cache = &*cache;
            let qs = &qs;
            let total_attn = 4 * n_head;
            crate::pool::pool().run(total_attn, 1, |t0, t1| {
                for task in t0..t1 {
                    let b = task / n_head;
                    let h = task % n_head;
                    let pos = pos0 + b;
                    let attend_len = (pos + 1).min(cache_len);
                    let kvh = h / group;
                    let q_head = &qs[b][h * hd..(h + 1) * hd];
                    let mut scores = Vec::with_capacity(cache_len);

                    let t_start = if swa && pos + 1 > cfg.sliding_window { pos + 1 - cfg.sliding_window } else { 0 };
                    if cache.fp16 {
                        for t in t_start..attend_len {
                            let kk = cache.k16_at(kvh, t);
                            let dot: f32 = unsafe { crate::simd::fdot_avx2_f16(q_head, kk) };
                            scores.push((t, dot));
                        }
                    } else {
                        for t in t_start..attend_len {
                            let kk = cache.k_at(kvh, t);
                            let dot: f32 = unsafe { crate::simd::fdot_avx2(q_head, kk) };
                            scores.push((t, dot));
                        }
                    }
                    let max = scores.iter().map(|(_, sc)| *sc).fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0;
                    let mut weights = Vec::with_capacity(scores.len());
                    for (t, sc) in &scores {
                        let e = (sc - max).exp();
                        weights.push((*t, e));
                        sum += e;
                    }
                    let out_base = out_ptrs[b] as *mut f32;
                    let head_slice = unsafe { std::slice::from_raw_parts_mut(out_base.add(h * hd), hd) };
                    if cache.fp16 {
                        for (t, w) in weights {
                            let vv = cache.v16_at(kvh, t);
                            unsafe { crate::simd::fsacc_avx2_f16(head_slice, vv, w / sum) };
                        }
                    } else {
                        for (t, w) in weights {
                            let vv = cache.v_at(kvh, t);
                            unsafe { crate::simd::fsacc_avx2(head_slice, vv, w / sum) };
                        }
                    }
                }
            });
        }

        let (wo_raw, wo_ty, _) = self.raw(&format!("blk.{il}.attn_output.weight"));
        let mut projs: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; n_embd]).collect();
        {
            let ao_refs: [&[f32]; 4] = core::array::from_fn(|b| &attn_outs[b][..]);
            let mut po: [&mut [f32]; 4] = projs.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch4(wo_raw, wo_ty, n_embd, n_head * hd, &ao_refs, &mut po);
        }
        let apn = self.f32vec(&format!("blk.{il}.post_attention_norm.weight"));
        for b in 0..4 {
            rms_norm_inplace(&mut projs[b], Some(&apn), eps);
        }

        let skip_attn = std::env::var("ZK_SKIP_ATTN").is_ok();
        let mut attn_res: Vec<Vec<f32>> = (0..4)
            .map(|b| {
                if skip_attn {
                    xs[b].clone()
                } else {
                    xs[b].iter().zip(&projs[b]).map(|(a, p)| a + p).collect()
                }
            })
            .collect();

        if std::env::var("ZK_SKIP_FFN").is_ok() {
            for b in 0..4 {
                xs[b].copy_from_slice(&attn_res[b]);
            }
            return;
        }

        let fn1 = self.f32vec(&format!("blk.{il}.ffn_norm.weight"));
        let mlp_ins: Vec<Vec<f32>> = attn_res
            .iter()
            .map(|ar| {
                let mut m = ar.clone();
                rms_norm_inplace(&mut m, Some(&fn1), eps);
                m
            })
            .collect();
        let n_ff = cfg.n_ff;
        let (g_raw, g_ty, _) = self.raw(&format!("blk.{il}.ffn_gate.weight"));
        let (u_raw, u_ty, _) = self.raw(&format!("blk.{il}.ffn_up.weight"));
        let (d_raw, d_ty, _) = self.raw(&format!("blk.{il}.ffn_down.weight"));
        let mi_refs: [&[f32]; 4] = core::array::from_fn(|b| &mlp_ins[b][..]);
        let mut gates: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; n_ff]).collect();
        let mut ups: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; n_ff]).collect();
        {
            let mut go: [&mut [f32]; 4] = gates.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch4(g_raw, g_ty, n_ff, n_embd, &mi_refs, &mut go);
        }
        {
            let mut uo: [&mut [f32]; 4] = ups.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch4(u_raw, u_ty, n_ff, n_embd, &mi_refs, &mut uo);
        }
        let hiddens: Vec<Vec<f32>> = (0..4)
            .map(|b| (0..n_ff).map(|i| gelu(gates[b][i]) * ups[b][i]).collect())
            .collect();
        let mut mlps: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; n_embd]).collect();
        {
            let h_refs: [&[f32]; 4] = core::array::from_fn(|b| &hiddens[b][..]);
            let mut mo: [&mut [f32]; 4] = mlps.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch4(d_raw, d_ty, n_embd, n_ff, &h_refs, &mut mo);
        }
        let pn1 = self.f32vec(&format!("blk.{il}.post_ffw_norm_1.weight"));
        for b in 0..4 {
            rms_norm_inplace(&mut mlps[b], Some(&pn1), eps);
        }

        let has_router = self.store.has(&format!("blk.{il}.ffn_gate_inp.weight"));
        let skip_moe = std::env::var("ZK_SKIP_MOE").is_ok();
        let ppn = self.f32vec(&format!("blk.{il}.post_ffw_norm.weight"));
        let moe_outs: Option<[Vec<f32>; 4]> = if has_router && !skip_moe {
            let ar_refs: [&[f32]; 4] = core::array::from_fn(|b| &attn_res[b][..]);
            Some(self.moe_ffn_batch4(&ar_refs, il, threads))
        } else {
            None
        };
        for b in 0..4 {
            let mut combined = mlps[b].clone();
            if let Some(ref mo) = moe_outs {
                for i in 0..n_embd {
                    combined[i] += mo[b][i];
                }
            }
            rms_norm_inplace(&mut combined, Some(&ppn), eps);
            for i in 0..n_embd {
                attn_res[b][i] += combined[i];
            }
            if let Some(t) = self.store.get(&format!("blk.{il}.layer_output_scale.weight")) {
                let raw = self.store.raw(t).unwrap();
                let scale = f32::from_le_bytes(raw[0..4].try_into().unwrap());
                attn_res[b].iter_mut().for_each(|v| *v *= scale);
            }
            xs[b].copy_from_slice(&attn_res[b]);
        }
    }

    pub fn step_batch4ms(&self, toks: [u32; 4], positions: [usize; 4], caches_ms: &mut [Vec<KvCache>], threads: usize) -> ([Vec<f32>; 4], [Vec<f32>; 4]) {
        let cfg = &self.cfg;
        let embd = self.store.get("token_embd.weight").unwrap();
        let embd_raw = self.store.raw(embd).unwrap();
        let (bs, ts) = embd.ty.block_shape().unwrap();
        let row_bytes = cfg.n_embd / bs * ts;
        let mut xs_vec: Vec<Vec<f32>> = toks
            .iter()
            .map(|&tok| {
                let mut x = vec![0f32; cfg.n_embd];
                self.embed_into(embd_raw, embd.ty, row_bytes, tok, &mut x);
                x
            })
            .collect();
        let mut xs: [Vec<f32>; 4] = [
            xs_vec.remove(0), xs_vec.remove(0), xs_vec.remove(0), xs_vec.remove(0),
        ];
        for il in 0..cfg.n_layer {
            let mut carr: [&mut KvCache; 4] = match caches_ms.iter_mut().map(|c| &mut c[il]).collect::<Vec<_>>().try_into() {
                Ok(a) => a,
                Err(_) => unreachable!(),
            };
            self.forward_layer_batch4ms(&mut xs, il, positions, &mut carr, threads);
        }
        let out_norm = self.f32vec("output_norm.weight");
        for b in 0..4 {
            rms_norm_inplace(&mut xs[b], Some(&out_norm), cfg.norm_eps);
        }
        let mut logits: [Vec<f32>; 4] = [
            vec![0f32; cfg.vocab], vec![0f32; cfg.vocab], vec![0f32; cfg.vocab], vec![0f32; cfg.vocab],
        ];
        {
            let xrefs: [&[f32]; 4] = core::array::from_fn(|b| &xs[b][..]);
            let mut louts: [&mut [f32]; 4] = logits.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch4(embd_raw, embd.ty, cfg.vocab, cfg.n_embd, &xrefs, &mut louts);
        }
        let cap = cfg.softcap;
        for b in 0..4 {
            for v in logits[b].iter_mut() {
                *v = (*v / cap).tanh() * cap;
            }
        }
        let hiddens: [Vec<f32>; 4] = [xs[0].clone(), xs[1].clone(), xs[2].clone(), xs[3].clone()];
        (logits, hiddens)
    }

    fn forward_layer_batch4ms(&self, xs: &mut [Vec<f32>; 4], il: usize, positions: [usize; 4], caches: &mut [&mut KvCache; 4], threads: usize) {
        let cfg = &self.cfg;
        let eps = cfg.norm_eps;
        let n_embd = cfg.n_embd;
        let swa = cfg.swa_pattern[il];
        let hd = if swa { cfg.head_dim_swa } else { cfg.head_dim_full };
        let n_head = cfg.n_head;
        let n_kv = cfg.kv_heads[il];
        let q_rows = n_head * hd;
        let kv_rows = n_kv * hd;

        let an = self.f32vec(&format!("blk.{il}.attn_norm.weight"));
        let curs: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| {
                let mut c = x.clone();
                rms_norm_inplace(&mut c, Some(&an), eps);
                c
            })
            .collect();

        let (wq_raw, wq_ty, _) = self.raw(&format!("blk.{il}.attn_q.weight"));
        let (wk_raw, wk_ty, _) = self.raw(&format!("blk.{il}.attn_k.weight"));
        let v_name = format!("blk.{il}.attn_v.weight");
        let has_v = self.store.has(&v_name);
        let cur_refs: [&[f32]; 4] = core::array::from_fn(|b| &curs[b][..]);
        let mut qs: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; q_rows]).collect();
        let mut ks: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; kv_rows]).collect();
        let mut vs: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; kv_rows]).collect();
        {
            let mut qo: [&mut [f32]; 4] = qs.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch4(wq_raw, wq_ty, q_rows, n_embd, &cur_refs, &mut qo);
        }
        {
            let mut ko: [&mut [f32]; 4] = ks.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch4(wk_raw, wk_ty, kv_rows, n_embd, &cur_refs, &mut ko);
        }
        if has_v {
            let (wv_raw, wv_ty, _) = self.raw(&v_name);
            let mut vo: [&mut [f32]; 4] = vs.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch4(wv_raw, wv_ty, kv_rows, n_embd, &cur_refs, &mut vo);
        }

        let qn = self.f32vec(&format!("blk.{il}.attn_q_norm.weight"));
        let kn = self.f32vec(&format!("blk.{il}.attn_k_norm.weight"));
        for b in 0..4 {
            for h in 0..n_head {
                let head = &mut qs[b][h * hd..(h + 1) * hd];
                rms_norm_inplace(head, Some(&qn), eps);
                self.rope(head, positions[b], swa);
            }
            for h in 0..n_kv {
                let head = &mut ks[b][h * hd..(h + 1) * hd];
                rms_norm_inplace(head, Some(&kn), eps);
                self.rope(head, positions[b], swa);
            }
            if !has_v {
                vs[b] = ks[b].clone();
            }
            for h in 0..n_kv {
                let vhead = &mut vs[b][h * hd..(h + 1) * hd];
                rms_norm_inplace(vhead, None, eps);
            }
        }

        for b in 0..4 {
            caches[b].push(&ks[b], &vs[b]);
        }
        let cache_refs: Vec<&KvCache> = caches.iter().map(|c| &**c).collect();

        let group = n_head / n_kv;
        let mut attn_outs: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; n_head * hd]).collect();
        {
            let out_ptrs: [usize; 4] = core::array::from_fn(|b| attn_outs[b].as_mut_ptr() as usize);
            let qs = &qs;
            let cache_refs = &cache_refs;
            let total_attn = 4 * n_head;
            crate::pool::pool().run(total_attn, 1, |t0, t1| {
                for task in t0..t1 {
                    let b = task / n_head;
                    let h = task % n_head;
                    let pos = positions[b];
                    let cache = cache_refs[b];
                    let cache_len = cache.len;
                    let attend_len = (pos + 1).min(cache_len);
                    let kvh = h / group;
                    let q_head = &qs[b][h * hd..(h + 1) * hd];
                    let mut scores = Vec::with_capacity(cache_len);
                    let t_start = if swa && pos + 1 > cfg.sliding_window { pos + 1 - cfg.sliding_window } else { 0 };
                    if cache.fp16 {
                        for t in t_start..attend_len {
                            let kk = cache.k16_at(kvh, t);
                            let dot: f32 = unsafe { crate::simd::fdot_avx2_f16(q_head, kk) };
                            scores.push((t, dot));
                        }
                    } else {
                        for t in t_start..attend_len {
                            let kk = cache.k_at(kvh, t);
                            let dot: f32 = unsafe { crate::simd::fdot_avx2(q_head, kk) };
                            scores.push((t, dot));
                        }
                    }
                    let max = scores.iter().map(|(_, sc)| *sc).fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0;
                    let mut weights = Vec::with_capacity(scores.len());
                    for (t, sc) in &scores {
                        let e = (sc - max).exp();
                        weights.push((*t, e));
                        sum += e;
                    }
                    let out_base = out_ptrs[b] as *mut f32;
                    let head_slice = unsafe { std::slice::from_raw_parts_mut(out_base.add(h * hd), hd) };
                    if cache.fp16 {
                        for (t, w) in weights {
                            let vv = cache.v16_at(kvh, t);
                            unsafe { crate::simd::fsacc_avx2_f16(head_slice, vv, w / sum) };
                        }
                    } else {
                        for (t, w) in weights {
                            let vv = cache.v_at(kvh, t);
                            unsafe { crate::simd::fsacc_avx2(head_slice, vv, w / sum) };
                        }
                    }
                }
            });
        }

        let (wo_raw, wo_ty, _) = self.raw(&format!("blk.{il}.attn_output.weight"));
        let mut projs: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; n_embd]).collect();
        {
            let ao_refs: [&[f32]; 4] = core::array::from_fn(|b| &attn_outs[b][..]);
            let mut po: [&mut [f32]; 4] = projs.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch4(wo_raw, wo_ty, n_embd, n_head * hd, &ao_refs, &mut po);
        }
        let apn = self.f32vec(&format!("blk.{il}.post_attention_norm.weight"));
        for b in 0..4 {
            rms_norm_inplace(&mut projs[b], Some(&apn), eps);
        }

        let skip_attn = std::env::var("ZK_SKIP_ATTN").is_ok();
        let mut attn_res: Vec<Vec<f32>> = (0..4)
            .map(|b| {
                if skip_attn {
                    xs[b].clone()
                } else {
                    xs[b].iter().zip(&projs[b]).map(|(a, p)| a + p).collect()
                }
            })
            .collect();

        if std::env::var("ZK_SKIP_FFN").is_ok() {
            for b in 0..4 {
                xs[b].copy_from_slice(&attn_res[b]);
            }
            return;
        }

        let fn1 = self.f32vec(&format!("blk.{il}.ffn_norm.weight"));
        let mlp_ins: Vec<Vec<f32>> = attn_res
            .iter()
            .map(|ar| {
                let mut m = ar.clone();
                rms_norm_inplace(&mut m, Some(&fn1), eps);
                m
            })
            .collect();
        let n_ff = cfg.n_ff;
        let (g_raw, g_ty, _) = self.raw(&format!("blk.{il}.ffn_gate.weight"));
        let (u_raw, u_ty, _) = self.raw(&format!("blk.{il}.ffn_up.weight"));
        let (d_raw, d_ty, _) = self.raw(&format!("blk.{il}.ffn_down.weight"));
        let mi_refs: [&[f32]; 4] = core::array::from_fn(|b| &mlp_ins[b][..]);
        let mut gates: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; n_ff]).collect();
        let mut ups: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; n_ff]).collect();
        {
            let mut go: [&mut [f32]; 4] = gates.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch4(g_raw, g_ty, n_ff, n_embd, &mi_refs, &mut go);
        }
        {
            let mut uo: [&mut [f32]; 4] = ups.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch4(u_raw, u_ty, n_ff, n_embd, &mi_refs, &mut uo);
        }
        let hiddens: Vec<Vec<f32>> = (0..4)
            .map(|b| (0..n_ff).map(|i| gelu(gates[b][i]) * ups[b][i]).collect())
            .collect();
        let mut mlps: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; n_embd]).collect();
        {
            let h_refs: [&[f32]; 4] = core::array::from_fn(|b| &hiddens[b][..]);
            let mut mo: [&mut [f32]; 4] = mlps.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch4(d_raw, d_ty, n_embd, n_ff, &h_refs, &mut mo);
        }
        let pn1 = self.f32vec(&format!("blk.{il}.post_ffw_norm_1.weight"));
        for b in 0..4 {
            rms_norm_inplace(&mut mlps[b], Some(&pn1), eps);
        }

        let has_router = self.store.has(&format!("blk.{il}.ffn_gate_inp.weight"));
        let skip_moe = std::env::var("ZK_SKIP_MOE").is_ok();
        let ppn = self.f32vec(&format!("blk.{il}.post_ffw_norm.weight"));
        let moe_outs: Option<[Vec<f32>; 4]> = if has_router && !skip_moe {
            let ar_refs: [&[f32]; 4] = core::array::from_fn(|b| &attn_res[b][..]);
            Some(self.moe_ffn_batch4(&ar_refs, il, threads))
        } else {
            None
        };
        for b in 0..4 {
            let mut combined = mlps[b].clone();
            if let Some(ref mo) = moe_outs {
                for i in 0..n_embd {
                    combined[i] += mo[b][i];
                }
            }
            rms_norm_inplace(&mut combined, Some(&ppn), eps);
            for i in 0..n_embd {
                attn_res[b][i] += combined[i];
            }
            if let Some(t) = self.store.get(&format!("blk.{il}.layer_output_scale.weight")) {
                let raw = self.store.raw(t).unwrap();
                let scale = f32::from_le_bytes(raw[0..4].try_into().unwrap());
                attn_res[b].iter_mut().for_each(|v| *v *= scale);
            }
            xs[b].copy_from_slice(&attn_res[b]);
        }
    }

    pub fn step_batch8ms(&self, toks: [u32; 8], positions: [usize; 8], caches_ms: &mut [Vec<KvCache>], threads: usize) -> ([Vec<f32>; 8], [Vec<f32>; 8]) {
        let cfg = &self.cfg;
        let embd = self.store.get("token_embd.weight").unwrap();
        let embd_raw = self.store.raw(embd).unwrap();
        let (bs, ts) = embd.ty.block_shape().unwrap();
        let row_bytes = cfg.n_embd / bs * ts;
        let mut xs_vec: Vec<Vec<f32>> = toks
            .iter()
            .map(|&tok| {
                let mut x = vec![0f32; cfg.n_embd];
                self.embed_into(embd_raw, embd.ty, row_bytes, tok, &mut x);
                x
            })
            .collect();
        let mut xs: [Vec<f32>; 8] = [
            xs_vec.remove(0), xs_vec.remove(0), xs_vec.remove(0), xs_vec.remove(0),
            xs_vec.remove(0), xs_vec.remove(0), xs_vec.remove(0), xs_vec.remove(0),
        ];
        for il in 0..cfg.n_layer {
            let mut carr: [&mut KvCache; 8] = match caches_ms.iter_mut().map(|c| &mut c[il]).collect::<Vec<_>>().try_into() {
                Ok(a) => a,
                Err(_) => unreachable!(),
            };
            self.forward_layer_batch8ms(&mut xs, il, positions, &mut carr, threads);
        }
        let out_norm = self.f32vec("output_norm.weight");
        for b in 0..8 {
            rms_norm_inplace(&mut xs[b], Some(&out_norm), cfg.norm_eps);
        }
        let mut logits: [Vec<f32>; 8] = [
            vec![0f32; cfg.vocab], vec![0f32; cfg.vocab], vec![0f32; cfg.vocab], vec![0f32; cfg.vocab],
            vec![0f32; cfg.vocab], vec![0f32; cfg.vocab], vec![0f32; cfg.vocab], vec![0f32; cfg.vocab],
        ];
        {
            let xrefs: [&[f32]; 8] = core::array::from_fn(|b| &xs[b][..]);
            let mut louts: [&mut [f32]; 8] = logits.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch8(embd_raw, embd.ty, cfg.vocab, cfg.n_embd, &xrefs, &mut louts);
        }
        let cap = cfg.softcap;
        for b in 0..8 {
            for v in logits[b].iter_mut() {
                *v = (*v / cap).tanh() * cap;
            }
        }
        let hiddens: [Vec<f32>; 8] = [xs[0].clone(), xs[1].clone(), xs[2].clone(), xs[3].clone(), xs[4].clone(), xs[5].clone(), xs[6].clone(), xs[7].clone()];
        (logits, hiddens)
    }
    fn forward_layer_batch8ms(&self, xs: &mut [Vec<f32>; 8], il: usize, positions: [usize; 8], caches: &mut [&mut KvCache; 8], threads: usize) {
        let cfg = &self.cfg;
        let eps = cfg.norm_eps;
        let n_embd = cfg.n_embd;
        let swa = cfg.swa_pattern[il];
        let hd = if swa { cfg.head_dim_swa } else { cfg.head_dim_full };
        let n_head = cfg.n_head;
        let n_kv = cfg.kv_heads[il];
        let q_rows = n_head * hd;
        let kv_rows = n_kv * hd;

        let an = self.f32vec(&format!("blk.{il}.attn_norm.weight"));
        let curs: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| {
                let mut c = x.clone();
                rms_norm_inplace(&mut c, Some(&an), eps);
                c
            })
            .collect();

        let (wq_raw, wq_ty, _) = self.raw(&format!("blk.{il}.attn_q.weight"));
        let (wk_raw, wk_ty, _) = self.raw(&format!("blk.{il}.attn_k.weight"));
        let v_name = format!("blk.{il}.attn_v.weight");
        let has_v = self.store.has(&v_name);
        let cur_refs: [&[f32]; 8] = core::array::from_fn(|b| &curs[b][..]);
        let mut qs: Vec<Vec<f32>> = (0..8).map(|_| vec![0f32; q_rows]).collect();
        let mut ks: Vec<Vec<f32>> = (0..8).map(|_| vec![0f32; kv_rows]).collect();
        let mut vs: Vec<Vec<f32>> = (0..8).map(|_| vec![0f32; kv_rows]).collect();
        {
            let mut qo: [&mut [f32]; 8] = qs.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch8(wq_raw, wq_ty, q_rows, n_embd, &cur_refs, &mut qo);
        }
        {
            let mut ko: [&mut [f32]; 8] = ks.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch8(wk_raw, wk_ty, kv_rows, n_embd, &cur_refs, &mut ko);
        }
        if has_v {
            let (wv_raw, wv_ty, _) = self.raw(&v_name);
            let mut vo: [&mut [f32]; 8] = vs.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch8(wv_raw, wv_ty, kv_rows, n_embd, &cur_refs, &mut vo);
        }

        let qn = self.f32vec(&format!("blk.{il}.attn_q_norm.weight"));
        let kn = self.f32vec(&format!("blk.{il}.attn_k_norm.weight"));
        for b in 0..8 {
            for h in 0..n_head {
                let head = &mut qs[b][h * hd..(h + 1) * hd];
                rms_norm_inplace(head, Some(&qn), eps);
                self.rope(head, positions[b], swa);
            }
            for h in 0..n_kv {
                let head = &mut ks[b][h * hd..(h + 1) * hd];
                rms_norm_inplace(head, Some(&kn), eps);
                self.rope(head, positions[b], swa);
            }
            if !has_v {
                vs[b] = ks[b].clone();
            }
            for h in 0..n_kv {
                let vhead = &mut vs[b][h * hd..(h + 1) * hd];
                rms_norm_inplace(vhead, None, eps);
            }
        }

        for b in 0..8 {
            caches[b].push(&ks[b], &vs[b]);
        }
        let cache_refs: Vec<&KvCache> = caches.iter().map(|c| &**c).collect();

        let group = n_head / n_kv;
        let mut attn_outs: Vec<Vec<f32>> = (0..8).map(|_| vec![0f32; n_head * hd]).collect();
        {
            let out_ptrs: [usize; 8] = core::array::from_fn(|b| attn_outs[b].as_mut_ptr() as usize);
            let qs = &qs;
            let cache_refs = &cache_refs;
            let total_attn = 8 * n_head;
            crate::pool::pool().run(total_attn, 1, |t0, t1| {
                for task in t0..t1 {
                    let b = task / n_head;
                    let h = task % n_head;
                    let pos = positions[b];
                    let cache = cache_refs[b];
                    let cache_len = cache.len;
                    let attend_len = (pos + 1).min(cache_len);
                    let kvh = h / group;
                    let q_head = &qs[b][h * hd..(h + 1) * hd];
                    let mut scores = Vec::with_capacity(cache_len);
                    let t_start = if swa && pos + 1 > cfg.sliding_window { pos + 1 - cfg.sliding_window } else { 0 };
                    if cache.fp16 {
                        for t in t_start..attend_len {
                            let kk = cache.k16_at(kvh, t);
                            let dot: f32 = unsafe { crate::simd::fdot_avx2_f16(q_head, kk) };
                            scores.push((t, dot));
                        }
                    } else {
                        for t in t_start..attend_len {
                            let kk = cache.k_at(kvh, t);
                            let dot: f32 = unsafe { crate::simd::fdot_avx2(q_head, kk) };
                            scores.push((t, dot));
                        }
                    }
                    let max = scores.iter().map(|(_, sc)| *sc).fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0;
                    let mut weights = Vec::with_capacity(scores.len());
                    for (t, sc) in &scores {
                        let e = (sc - max).exp();
                        weights.push((*t, e));
                        sum += e;
                    }
                    let out_base = out_ptrs[b] as *mut f32;
                    let head_slice = unsafe { std::slice::from_raw_parts_mut(out_base.add(h * hd), hd) };
                    if cache.fp16 {
                        for (t, w) in weights {
                            let vv = cache.v16_at(kvh, t);
                            unsafe { crate::simd::fsacc_avx2_f16(head_slice, vv, w / sum) };
                        }
                    } else {
                        for (t, w) in weights {
                            let vv = cache.v_at(kvh, t);
                            unsafe { crate::simd::fsacc_avx2(head_slice, vv, w / sum) };
                        }
                    }
                }
            });
        }

        let (wo_raw, wo_ty, _) = self.raw(&format!("blk.{il}.attn_output.weight"));
        let mut projs: Vec<Vec<f32>> = (0..8).map(|_| vec![0f32; n_embd]).collect();
        {
            let ao_refs: [&[f32]; 8] = core::array::from_fn(|b| &attn_outs[b][..]);
            let mut po: [&mut [f32]; 8] = projs.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch8(wo_raw, wo_ty, n_embd, n_head * hd, &ao_refs, &mut po);
        }
        let apn = self.f32vec(&format!("blk.{il}.post_attention_norm.weight"));
        for b in 0..8 {
            rms_norm_inplace(&mut projs[b], Some(&apn), eps);
        }

        let skip_attn = std::env::var("ZK_SKIP_ATTN").is_ok();
        let mut attn_res: Vec<Vec<f32>> = (0..8)
            .map(|b| {
                if skip_attn {
                    xs[b].clone()
                } else {
                    xs[b].iter().zip(&projs[b]).map(|(a, p)| a + p).collect()
                }
            })
            .collect();

        if std::env::var("ZK_SKIP_FFN").is_ok() {
            for b in 0..8 {
                xs[b].copy_from_slice(&attn_res[b]);
            }
            return;
        }

        let fn1 = self.f32vec(&format!("blk.{il}.ffn_norm.weight"));
        let mlp_ins: Vec<Vec<f32>> = attn_res
            .iter()
            .map(|ar| {
                let mut m = ar.clone();
                rms_norm_inplace(&mut m, Some(&fn1), eps);
                m
            })
            .collect();
        let n_ff = cfg.n_ff;
        let (g_raw, g_ty, _) = self.raw(&format!("blk.{il}.ffn_gate.weight"));
        let (u_raw, u_ty, _) = self.raw(&format!("blk.{il}.ffn_up.weight"));
        let (d_raw, d_ty, _) = self.raw(&format!("blk.{il}.ffn_down.weight"));
        let mi_refs: [&[f32]; 8] = core::array::from_fn(|b| &mlp_ins[b][..]);
        let mut gates: Vec<Vec<f32>> = (0..8).map(|_| vec![0f32; n_ff]).collect();
        let mut ups: Vec<Vec<f32>> = (0..8).map(|_| vec![0f32; n_ff]).collect();
        {
            let mut go: [&mut [f32]; 8] = gates.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch8(g_raw, g_ty, n_ff, n_embd, &mi_refs, &mut go);
        }
        {
            let mut uo: [&mut [f32]; 8] = ups.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch8(u_raw, u_ty, n_ff, n_embd, &mi_refs, &mut uo);
        }
        let hiddens: Vec<Vec<f32>> = (0..8)
            .map(|b| (0..n_ff).map(|i| gelu(gates[b][i]) * ups[b][i]).collect())
            .collect();
        let mut mlps: Vec<Vec<f32>> = (0..8).map(|_| vec![0f32; n_embd]).collect();
        {
            let h_refs: [&[f32]; 8] = core::array::from_fn(|b| &hiddens[b][..]);
            let mut mo: [&mut [f32]; 8] = mlps.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch8(d_raw, d_ty, n_embd, n_ff, &h_refs, &mut mo);
        }
        let pn1 = self.f32vec(&format!("blk.{il}.post_ffw_norm_1.weight"));
        for b in 0..8 {
            rms_norm_inplace(&mut mlps[b], Some(&pn1), eps);
        }

        let has_router = self.store.has(&format!("blk.{il}.ffn_gate_inp.weight"));
        let skip_moe = std::env::var("ZK_SKIP_MOE").is_ok();
        let ppn = self.f32vec(&format!("blk.{il}.post_ffw_norm.weight"));
        let moe_outs: Option<[Vec<f32>; 8]> = if has_router && !skip_moe {
            let ar_refs: [&[f32]; 8] = core::array::from_fn(|b| &attn_res[b][..]);
            Some(self.moe_ffn_batch8(&ar_refs, il, threads))
        } else {
            None
        };
        for b in 0..8 {
            let mut combined = mlps[b].clone();
            if let Some(ref mo) = moe_outs {
                for i in 0..n_embd {
                    combined[i] += mo[b][i];
                }
            }
            rms_norm_inplace(&mut combined, Some(&ppn), eps);
            for i in 0..n_embd {
                attn_res[b][i] += combined[i];
            }
            if let Some(t) = self.store.get(&format!("blk.{il}.layer_output_scale.weight")) {
                let raw = self.store.raw(t).unwrap();
                let scale = f32::from_le_bytes(raw[0..4].try_into().unwrap());
                attn_res[b].iter_mut().for_each(|v| *v *= scale);
            }
            xs[b].copy_from_slice(&attn_res[b]);
        }
    }
    pub fn step(&self, tok: u32, pos: usize, caches: &mut [KvCache], threads: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let mut x = vec![0f32; cfg.n_embd];
        let embd = self.store.get("token_embd.weight").unwrap();
        let embd_raw = self.store.raw(embd).unwrap();
        let (bs, ts) = embd.ty.block_shape().unwrap();
        let row_bytes = cfg.n_embd / bs * ts;
        self.embed_into(embd_raw, embd.ty, row_bytes, tok, &mut x);
        for il in 0..cfg.n_layer {
            self.forward_layer(&mut x, il, pos, &mut caches[il], threads);
        }
        let out_norm = self.f32vec("output_norm.weight");
        rms_norm_inplace(&mut x, Some(&out_norm), cfg.norm_eps);
        let mut logits = vec![0f32; cfg.vocab];
        self.logits_into(&x, &mut logits, threads);
        logits
    }

    pub fn generate(&self, prompt: &[u32], n_gen: usize, threads: usize) -> Vec<u32> {
        self.generate_s(prompt, n_gen, threads, &mut crate::sample::Sampler::greedy(), &[])
    }

    pub fn generate_stream(&self, prompt: &[u32], n_gen: usize, threads: usize, sampler: &mut crate::sample::Sampler, stop: &[u32], on_token: &mut dyn FnMut(u32) -> bool) {
        let mut caches = self.new_caches();
        let mut logits = Vec::new();
        let mut pos = 0usize;
        for &t in prompt {
            logits = self.step(t, pos, &mut caches, threads);
            pos += 1;
        }
        for _ in 0..n_gen {
            let next = sampler.sample(&logits);
            if stop.contains(&next) {
                break;
            }
            if !on_token(next) {
                break;
            }
            logits = self.step(next, pos, &mut caches, threads);
            pos += 1;
        }
    }

    pub fn generate_s(&self, prompt: &[u32], n_gen: usize, threads: usize, sampler: &mut crate::sample::Sampler, stop: &[u32]) -> Vec<u32> {
        let mut caches = self.new_caches();
        let mut out = Vec::new();
        let mut logits = Vec::new();
        let mut pos = 0usize;
        for &t in prompt {
            logits = self.step(t, pos, &mut caches, threads);
            pos += 1;
        }
        for _ in 0..n_gen {
            let next = sampler.sample(&logits);
            if stop.contains(&next) {
                break;
            }
            out.push(next);
            logits = self.step(next, pos, &mut caches, threads);
            pos += 1;
        }
        out
    }

    pub fn step_batch4_logits(&self, toks: [u32; 4], pos0: usize, caches: &mut [KvCache], threads: usize) -> ([Vec<f32>; 4], [Vec<f32>; 4]) {
        let cfg = &self.cfg;
        let embd = self.store.get("token_embd.weight").unwrap();
        let embd_raw = self.store.raw(embd).unwrap();
        let (bs, ts) = embd.ty.block_shape().unwrap();
        let row_bytes = cfg.n_embd / bs * ts;
        let mut xs_vec: Vec<Vec<f32>> = toks
            .iter()
            .map(|&tok| {
                let mut x = vec![0f32; cfg.n_embd];
                self.embed_into(embd_raw, embd.ty, row_bytes, tok, &mut x);
                x
            })
            .collect();
        let mut xs: [Vec<f32>; 4] = [
            xs_vec.remove(0), xs_vec.remove(0), xs_vec.remove(0), xs_vec.remove(0),
        ];
        for il in 0..cfg.n_layer {
            self.forward_layer_batch4(&mut xs, il, pos0, &mut caches[il], threads);
        }
        let out_norm = self.f32vec("output_norm.weight");
        for b in 0..4 {
            rms_norm_inplace(&mut xs[b], Some(&out_norm), cfg.norm_eps);
        }

        let mut logits: [Vec<f32>; 4] = [
            vec![0f32; cfg.vocab], vec![0f32; cfg.vocab], vec![0f32; cfg.vocab], vec![0f32; cfg.vocab],
        ];
        {
            let xrefs: [&[f32]; 4] = core::array::from_fn(|b| &xs[b][..]);
            let mut louts: [&mut [f32]; 4] = logits.iter_mut().map(|v| &mut v[..]).collect::<Vec<_>>().try_into().unwrap();
            matvec_rows_batch4(embd_raw, embd.ty, cfg.vocab, cfg.n_embd, &xrefs, &mut louts);
        }
        let cap = cfg.softcap;
        for b in 0..4 {
            for v in logits[b].iter_mut() {
                *v = (*v / cap).tanh() * cap;
            }
        }
        let hiddens: [Vec<f32>; 4] = [xs[0].clone(), xs[1].clone(), xs[2].clone(), xs[3].clone()];
        (logits, hiddens)
    }

    pub fn generate_batched(&self, prompt: &[u32], n_gen: usize, threads: usize) -> Vec<u32> {
        let mut caches = self.new_caches();
        let mut out = Vec::new();
        let mut hidden = Vec::new();
        let mut pos = 0usize;
        while pos + 4 <= prompt.len() {
            hidden = self.step_batch4(
                [prompt[pos], prompt[pos + 1], prompt[pos + 2], prompt[pos + 3]],
                pos,
                &mut caches,
                threads,
            );
            pos += 4;
        }
        while pos < prompt.len() {
            hidden = self.step_hidden(prompt[pos], pos, &mut caches, threads);
            pos += 1;
        }
        let mut logits = vec![0f32; self.cfg.vocab];
        self.logits_into(&hidden, &mut logits, threads);
        for _ in 0..n_gen {
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i as u32)
                .unwrap();
            out.push(next);
            logits = self.step(next, pos, &mut caches, threads);
            pos += 1;
        }
        out
    }

    pub fn embed_scaled(&self, tok: u32) -> Vec<f32> {
        let cfg = &self.cfg;
        let embd = self.store.get("token_embd.weight").unwrap();
        let embd_raw = self.store.raw(embd).unwrap();
        let (bs, ts) = embd.ty.block_shape().unwrap();
        let row_bytes = cfg.n_embd / bs * ts;
        let mut x = vec![0f32; cfg.n_embd];
        self.embed_into(embd_raw, embd.ty, row_bytes, tok, &mut x);
        x
    }

    pub fn generate_specdec_mtp(
        &self,
        draft: &crate::draft::DraftModel,
        prompt: &[u32],
        n_gen: usize,
        threads: usize,
    ) -> Vec<u32> {
        let argmax = |logits: &[f32]| {
            logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i as u32)
                .unwrap()
        };
        let mut caches = self.new_caches();
        let mut out: Vec<u32> = Vec::new();
        let mut hidden = Vec::new();
        let mut pos = 0usize;
        while pos + 4 <= prompt.len() {
            hidden = self.step_batch4(
                [prompt[pos], prompt[pos + 1], prompt[pos + 2], prompt[pos + 3]],
                pos,
                &mut caches,
                threads,
            );
            pos += 4;
        }
        while pos < prompt.len() {
            hidden = self.step_hidden(prompt[pos], pos, &mut caches, threads);
            pos += 1;
        }

        let mut pending = vec![0f32; self.cfg.vocab];
        self.logits_into(&hidden, &mut pending, threads);
        let mut pending_h = hidden;

        let mut accepted_total = 0usize;
        let mut drafted_total = 0usize;
        let mut rounds = 0usize;
        while out.len() < n_gen {
            let t0 = argmax(&pending);

            let kv28_len = caches[28].len;
            let kv29_len = caches[29].len;
            debug_assert_eq!(kv28_len, pos);
            debug_assert_eq!(kv29_len, pos);
            let chain_k: usize = std::env::var("ZK_MTPK").ok().and_then(|v| v.parse().ok()).unwrap_or(3).clamp(1, 3);
            let mut drafts = [0u32; 3];
            let mut h = pending_h.clone();
            let mut tok_in = t0;
            let dbg = std::env::var("ZK_DBGDRAFT").is_ok();
            for k in 0..chain_k {
                let xemb = self.embed_scaled(tok_in);

                let dpos = if std::env::var("ZK_DPOS_INC").is_ok() { pos + k } else { pos };
                let (dlogits, h_next) = draft.forward(&xemb, &h, dpos, &caches[28], &caches[29]);
                let dt = argmax(&dlogits);
                drafts[k] = dt;
                if dbg {
                    let mut idx: Vec<usize> = (0..dlogits.len()).collect();
                    idx.sort_by(|&a, &b| dlogits[b].partial_cmp(&dlogits[a]).unwrap());
                    eprintln!("draft step{} pos{} in={} top3={:?}", k, pos + k, tok_in,
                        idx[..3].iter().map(|&i| (i as u32, (dlogits[i] * 100.0).round() / 100.0)).collect::<Vec<_>>());
                }
                h = h_next;
                tok_in = dt;
            }
            for k in chain_k..3 {
                drafts[k] = if chain_k > 0 { drafts[chain_k - 1] } else { t0 };
            }
            drafted_total += 3;
            rounds += 1;
            let d4 = [t0, drafts[0], drafts[1], drafts[2]];
            let (logits4, h4) = self.step_batch4_logits(d4, pos, &mut caches, threads);
            let mut accepted = 0usize;
            for i in 0..chain_k {
                if argmax(&logits4[i]) == drafts[i] {
                    accepted += 1;
                } else {
                    break;
                }
            }
            accepted_total += accepted;
            if dbg {
                eprintln!("verify: drafts={:?} targets=[{} {} {}] accepted={}", drafts,
                    argmax(&logits4[0]), argmax(&logits4[1]), argmax(&logits4[2]), accepted);
            }
            ACC_POS.with(|a| {
                let mut a = a.borrow_mut();
                a[accepted] += 1;
            });
            out.push(t0);
            for i in 0..accepted {
                out.push(drafts[i]);
            }
            for c in caches.iter_mut() {
                c.len = pos + 1 + accepted;
            }
            pos = pos + 1 + accepted;
            pending = logits4[accepted].clone();
            pending_h = h4[accepted].clone();
        }
        out.truncate(n_gen);
        if std::env::var("ZK_SPECSTAT").is_ok() {
            eprintln!(
                "mtpstat: rounds={rounds} drafted={drafted_total} accepted={accepted_total} rate={:.2}",
                accepted_total as f64 / drafted_total.max(1) as f64
            );
            ACC_POS.with(|a| {
                let a = a.borrow();
                eprintln!("accpos: 0={} 1={} 2={} 3={}", a[0], a[1], a[2], a[3]);
            });
        }
        out
    }

    pub fn generate_specdec(&self, prompt: &[u32], n_gen: usize, threads: usize) -> Vec<u32> {
        let argmax = |logits: &[f32]| {
            logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i as u32)
                .unwrap()
        };
        let mut caches = self.new_caches();
        let mut ctx: Vec<u32> = prompt.to_vec();
        let mut out: Vec<u32> = Vec::new();
        let mut hidden = Vec::new();
        let mut pos = 0usize;
        while pos + 4 <= prompt.len() {
            hidden = self.step_batch4(
                [prompt[pos], prompt[pos + 1], prompt[pos + 2], prompt[pos + 3]],
                pos,
                &mut caches,
                threads,
            );
            pos += 4;
        }
        while pos < prompt.len() {
            hidden = self.step_hidden(prompt[pos], pos, &mut caches, threads);
            pos += 1;
        }
        let mut pending = vec![0f32; self.cfg.vocab];
        self.logits_into(&hidden, &mut pending, threads);

        let mut accepted_total = 0usize;
        let mut drafted_total = 0usize;
        let mut batches = 0usize;
        let mut singles = 0usize;
        while out.len() < n_gen {
            let t0 = argmax(&pending);

            let mut look: Vec<u32> = Vec::new();
            {
                let mut seq: Vec<u32> = ctx.clone();
                seq.push(t0);
                if seq.len() >= 3 {
                    let a = seq[seq.len() - 2];
                    let b = seq[seq.len() - 1];
                    for i in (0..seq.len() - 2).rev() {
                        if seq[i] == a && seq[i + 1] == b && i + 2 < seq.len() - 1 {
                            for j in 0..3 {
                                if i + 2 + j < seq.len() - 1 {
                                    look.push(seq[i + 2 + j]);
                                }
                            }
                            break;
                        }
                    }
                }
            }
            if look.is_empty() {
                out.push(t0);
                ctx.push(t0);
                pending = self.step(t0, pos, &mut caches, threads);
                pos += 1;
                singles += 1;
                continue;
            }
            let mut drafts = vec![t0];
            drafts.extend_from_slice(&look);
            while drafts.len() < 4 {
                let l = *drafts.last().unwrap();
                drafts.push(l);
            }
            let d4 = [drafts[0], drafts[1], drafts[2], drafts[3]];
            let m = 1 + look.len().min(3);
            drafted_total += m - 1;
            batches += 1;
            let (mut logits4, _h4) = self.step_batch4_logits(d4, pos, &mut caches, threads);

            let mut accepted = 0usize;
            for i in 0..(m - 1) {
                if argmax(&logits4[i]) == drafts[i + 1] {
                    accepted += 1;
                } else {
                    break;
                }
            }
            accepted_total += accepted;

            out.push(t0);
            ctx.push(t0);
            for i in 0..accepted {
                out.push(drafts[i + 1]);
                ctx.push(drafts[i + 1]);
            }

            for c in caches.iter_mut() {
                c.len = pos + 1 + accepted;
            }
            pos = pos + 1 + accepted;
            pending = std::mem::take(&mut logits4[accepted]);
        }
        out.truncate(n_gen);
        if std::env::var("ZK_SPECSTAT").is_ok() {
            eprintln!(
                "specstat: batches={batches} singles={singles} drafted={drafted_total} accepted={accepted_total} rate={:.2}",
                accepted_total as f64 / drafted_total.max(1) as f64
            );
        }
        out
    }

    pub fn forward(&self, tokens: &[u32], threads: usize) -> Vec<f32> {
        let mut caches = self.new_caches();
        let mut logits = Vec::new();
        for (pos, &t) in tokens.iter().enumerate() {
            logits = self.step(t, pos, &mut caches, threads);
        }
        logits
    }

    fn embed_into(&self, embd_raw: &[u8], ty: GgmlType, row_bytes: usize, tok: u32, x: &mut [f32]) {
        let row = &embd_raw[tok as usize * row_bytes..(tok + 1) as usize * row_bytes];
        dequant_row(ty, row, x);
        let scale = (self.cfg.n_embd as f32).sqrt();
        x.iter_mut().for_each(|v| *v *= scale);
    }

    pub fn logits_into(&self, x: &[f32], logits: &mut [f32], threads: usize) {
        let embd = self.store.get("token_embd.weight").unwrap();
        let raw = self.store.raw(embd).unwrap();
        matvec_rows(raw, embd.ty, self.cfg.vocab, self.cfg.n_embd, x, logits, threads);
        let cap = self.cfg.softcap;
        for v in logits.iter_mut() {
            *v = (*v / cap).tanh() * cap;
        }
    }

    fn forward_layer(&self, x: &mut [f32], il: usize, pos: usize, cache: &mut KvCache, threads: usize) {
        thread_local! {
            static DUMP: bool = std::env::var("ZK_DUMP").is_ok();
        }
        macro_rules! dump {
            ($name:expr, $v:expr) => {
                DUMP.with(|d| {
                    if *d {
                        let v: &[f32] = $v;
                        let sum: f32 = v.iter().sum();
                        eprint!("DUMP {}-{} first8:", $name, il);
                        for z in v.iter().take(8) {
                            eprint!(" {:.5}", z);
                        }
                        eprintln!(" sum={:.4}", sum);
                    }
                })
            };
        }
        let cfg = &self.cfg;
        let eps = cfg.norm_eps;
        let n_embd = cfg.n_embd;
        let swa = cfg.swa_pattern[il];
        let hd = if swa { cfg.head_dim_swa } else { cfg.head_dim_full };
        let n_head = cfg.n_head;
        let n_kv = cfg.kv_heads[il];

        let inp = x.to_vec();

        let an = self.f32vec(&format!("blk.{il}.attn_norm.weight"));
        let mut cur = inp.clone();
        rms_norm_inplace(&mut cur, Some(&an), eps);

        let _tt = std::time::Instant::now();
        let q_rows = n_head * hd;
        let mut q = vec![0f32; q_rows];
        let (wq_raw, wq_ty, _) = self.raw(&format!("blk.{il}.attn_q.weight"));
        let (wk_raw0, wk_ty0, _) = self.raw(&format!("blk.{il}.attn_k.weight"));
        let v_name0 = format!("blk.{il}.attn_v.weight");
        let has_v = self.store.has(&v_name0);
        let (wv_raw0, wv_ty0, _) = if has_v { self.raw(&v_name0) } else { (&[][..], wk_ty0, vec![]) };
        let __tm = crate::prof::Timer::start(&crate::prof::ATTN_MATVEC);
        let use_fused = std::env::var("ZK_NO_SIMD").is_err()
            && matches!(wq_ty, GgmlType::Iq2S | GgmlType::Iq3S | GgmlType::Iq3Xxs)
            && matches!(wk_ty0, GgmlType::Iq2S | GgmlType::Iq3S | GgmlType::Iq3Xxs)
            && (!has_v || matches!(wv_ty0, GgmlType::Iq2S | GgmlType::Iq3S | GgmlType::Iq3Xxs))
            && has_v;
        let mut k = if use_fused { vec![0f32; n_kv * hd] } else { Vec::new() };
        let mut v = if use_fused { vec![0f32; n_kv * hd] } else { Vec::new() };
        if use_fused {
            let mut y8k = vec![0u8; n_embd / 256 * 292];
            crate::simd::quantize_q8_k(&cur, &mut y8k);
            let kv_rows = n_kv * hd;
            let total = q_rows + 2 * kv_rows;
            let q_ptr = q.as_mut_ptr() as usize;
            let k_ptr = k.as_mut_ptr() as usize;
            let v_ptr = v.as_mut_ptr() as usize;
            let y8r = &y8k[..];
            let rb = |ty: GgmlType, cols: usize| { let (bs, ts) = ty.block_shape().unwrap(); cols / bs * ts };
            let qrb = rb(wq_ty, n_embd);
            let krb = rb(wk_ty0, n_embd);
            let vrb = rb(wv_ty0, n_embd);
            let qb = wq_raw.as_ptr() as usize;
            let kb = wk_raw0.as_ptr() as usize;
            let vb = wv_raw0.as_ptr() as usize;
            let qr = crate::store::replica_bases_for(qb).cloned();
            let kr = crate::store::replica_bases_for(kb).cloned();
            let vr = crate::store::replica_bases_for(vb).cloned();
            crate::pool::parallel_for_split_node(total, qrb, move |node, t0, t1| {
                let pick = |rep: &Option<Vec<usize>>, mmap: usize| match rep {
                    Some(b) => b[node.min(b.len() - 1)],
                    None => mmap,
                };
                let (qbb, kbb, vbb) = (pick(&qr, qb), pick(&kr, kb), pick(&vr, vb));
                for task in t0..t1 {
                    if task < q_rows {
                        let row = unsafe { std::slice::from_raw_parts((qbb + task * qrb) as *const u8, qrb) };
                        let val = crate::simd::matvec_row_fast(wq_ty, row, n_embd, y8r);
                        unsafe { *(q_ptr as *mut f32).add(task) = val; }
                    } else if task < q_rows + kv_rows {
                        let r = task - q_rows;
                        let row = unsafe { std::slice::from_raw_parts((kbb + r * krb) as *const u8, krb) };
                        let val = crate::simd::matvec_row_fast(wk_ty0, row, n_embd, y8r);
                        unsafe { *(k_ptr as *mut f32).add(r) = val; }
                    } else {
                        let r = task - q_rows - kv_rows;
                        let row = unsafe { std::slice::from_raw_parts((vbb + r * vrb) as *const u8, vrb) };
                        let val = crate::simd::matvec_row_fast(wv_ty0, row, n_embd, y8r);
                        unsafe { *(v_ptr as *mut f32).add(r) = val; }
                    }
                }
            });
        } else {
            matvec_rows(wq_raw, wq_ty, q_rows, n_embd, &cur, &mut q, threads);
        }
        drop(__tm);

        let qn = self.f32vec(&format!("blk.{il}.attn_q_norm.weight"));
        for h in 0..n_head {
            let head = &mut q[h * hd..(h + 1) * hd];
            rms_norm_inplace(head, Some(&qn), eps);
            self.rope(head, pos, swa);
        }

        let mut k = if use_fused {
            k
        } else {
            let mut k = vec![0f32; n_kv * hd];
            let (wk_raw, wk_ty, _) = self.raw(&format!("blk.{il}.attn_k.weight"));
            let __tm = crate::prof::Timer::start(&crate::prof::ATTN_MATVEC);
            matvec_rows(wk_raw, wk_ty, n_kv * hd, n_embd, &cur, &mut k, threads);
            drop(__tm);
            k
        };
        let kn = self.f32vec(&format!("blk.{il}.attn_k_norm.weight"));
        for h in 0..n_kv {
            let head = &mut k[h * hd..(h + 1) * hd];
            rms_norm_inplace(head, Some(&kn), eps);
            self.rope(head, pos, swa);
        }

        let v_name = format!("blk.{il}.attn_v.weight");
        let mut v = if use_fused {
            v
        } else if self.store.has(&v_name) {
            let (wv_raw, wv_ty, _) = self.raw(&v_name);
            let mut v = vec![0f32; n_kv * hd];
            let __tm = crate::prof::Timer::start(&crate::prof::ATTN_MATVEC);
            matvec_rows(wv_raw, wv_ty, n_kv * hd, n_embd, &cur, &mut v, threads);
            drop(__tm);
            v
        } else {
            k.clone()
        };
        for h in 0..n_kv {
            let head = &mut v[h * hd..(h + 1) * hd];
            rms_norm_inplace(head, None, eps);
        }

        if std::env::var("ZK_DUMP").is_ok() && il == 0 {
            eprint!("DUMP Qpos-0 first8:");
            for z in q.iter().take(8) { eprint!(" {:.5}", z); }
            eprintln!(" sum={:.4}", q.iter().sum::<f32>());
            eprint!("DUMP Kpos-0 first8:");
            for z in k.iter().take(8) { eprint!(" {:.5}", z); }
            eprintln!(" sum={:.4}", k.iter().sum::<f32>());
        }
        cache.push(&k, &v);

        let __tm = crate::prof::Timer::start(&crate::prof::ATTN_SERIAL);
        let mut attn_out = vec![0f32; n_head * hd];
        let group = n_head / n_kv;
        {
            let out_ptr = attn_out.as_mut_ptr() as usize;
            let cache = &*cache;
            let q = &q;
            crate::pool::pool().run(n_head, 1, |t0, t1| {
                for h in t0..t1 {
                    let kvh = h / group;
                    let q_head = &q[h * hd..(h + 1) * hd];
                    let mut scores = Vec::with_capacity(cache.len);
                    let t_start = if swa && pos + 1 > cfg.sliding_window { pos + 1 - cfg.sliding_window } else { 0 };
                    if cache.fp16 {
                        for t in t_start..cache.len {
                            let kk = cache.k16_at(kvh, t);
                            let dot: f32 = unsafe { crate::simd::fdot_avx2_f16(q_head, kk) };
                            scores.push((t, dot));
                        }
                    } else {
                        for t in t_start..cache.len {
                            let kk = cache.k_at(kvh, t);
                            let dot: f32 = unsafe { crate::simd::fdot_avx2(q_head, kk) };
                            scores.push((t, dot));
                        }
                    }
                    let max = scores.iter().map(|(_, sc)| *sc).fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0;
                    let mut weights = Vec::with_capacity(scores.len());
                    for (t, sc) in &scores {
                        let e = (sc - max).exp();
                        weights.push((*t, e));
                        sum += e;
                    }
                    let head_slice = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(h * hd), hd) };
                    if cache.fp16 {
                        for (t, w) in weights {
                            let vv = cache.v16_at(kvh, t);
                            unsafe { crate::simd::fsacc_avx2_f16(head_slice, vv, w / sum) };
                        }
                    } else {
                        for (t, w) in weights {
                            let vv = cache.v_at(kvh, t);
                            unsafe { crate::simd::fsacc_avx2(head_slice, vv, w / sum) };
                        }
                    }
                }
            });
        }

        drop(__tm);
        let (wo_raw, wo_ty, _) = self.raw(&format!("blk.{il}.attn_output.weight"));
        let mut proj = vec![0f32; n_embd];
        let __tm2 = crate::prof::Timer::start(&crate::prof::OPROJ);
        matvec_rows(wo_raw, wo_ty, n_embd, n_head * hd, &attn_out, &mut proj, threads);
        drop(__tm2);

        let apn = self.f32vec(&format!("blk.{il}.post_attention_norm.weight"));
        rms_norm_inplace(&mut proj, Some(&apn), eps);
        if let Ok(dir) = std::env::var("ZK_DUMP_BIN") {
            let path = format!("{dir}/proj-{il}-pos{pos}.bin");
            let bytes: Vec<u8> = proj.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(path, bytes).ok();
        }

        if std::env::var("ZK_PROF").is_ok() {
            eprintln!("PROF attn-proj il{} {:?}", il, _tt.elapsed());
        }
        let _tt2 = std::time::Instant::now();
        let skip_attn = std::env::var("ZK_SKIP_ATTN").is_ok();
        let mut attn_res: Vec<f32> = if skip_attn {
            inp.clone()
        } else {
            inp.iter().zip(&proj).map(|(a, b)| a + b).collect()
        };
        dump!("attn_out", &attn_res);

        let has_router = self.store.has(&format!("blk.{il}.ffn_gate_inp.weight"));
        let mut combined = vec![0f32; n_embd];

        if std::env::var("ZK_SKIP_FFN").is_ok() {
            x.copy_from_slice(&attn_res);
            return;
        }
        let fn1 = self.f32vec(&format!("blk.{il}.ffn_norm.weight"));
        let mut mlp_in = attn_res.clone();
        rms_norm_inplace(&mut mlp_in, Some(&fn1), eps);
        let __tm3 = crate::prof::Timer::start(&crate::prof::DENSE_FFN);
        let mlp = self.dense_ffn(&mlp_in, il, threads);
        drop(__tm3);
        let pn1 = self.f32vec(&format!("blk.{il}.post_ffw_norm_1.weight"));
        let mut mlp = mlp;
        rms_norm_inplace(&mut mlp, Some(&pn1), eps);
        dump!("ffn_mlp", &mlp);

        let skip_moe = std::env::var("ZK_SKIP_MOE").is_ok();
        if has_router && !skip_moe {
            let moe_out = self.moe_ffn(&attn_res, il, threads);
            dump!("ffn_moe", &moe_out);
            for i in 0..n_embd {
                combined[i] = mlp[i] + moe_out[i];
            }
        } else {
            combined = mlp;
        }

        let ppn = self.f32vec(&format!("blk.{il}.post_ffw_norm.weight"));
        rms_norm_inplace(&mut combined, Some(&ppn), eps);
        dump!("ffn_post_norm", &combined);
        for i in 0..n_embd {
            attn_res[i] += combined[i];
        }
        dump!("l_out", &attn_res);

        if let Some(t) = self.store.get(&format!("blk.{il}.layer_output_scale.weight")) {
            let raw = self.store.raw(t).unwrap();
            let scale = f32::from_le_bytes(raw[0..4].try_into().unwrap());
            attn_res.iter_mut().for_each(|v| *v *= scale);
        }

        x.copy_from_slice(&attn_res);
    }

    fn rope(&self, head: &mut [f32], pos: usize, swa: bool) {
        let hd = head.len();
        let half = hd / 2;
        for i in 0..half {
            let freq = if swa {
                1.0 / self.cfg.rope_base_swa.powf(2.0 * i as f32 / hd as f32)
            } else {
                let base = 1.0 / self.cfg.rope_base_full.powf(2.0 * i as f32 / hd as f32);
                base / self.rope_freqs.get(i).copied().unwrap_or(1.0)
            };
            let angle = pos as f32 * freq;
            let (s, c) = angle.sin_cos();
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * c - x1 * s;
            head[i + half] = x0 * s + x1 * c;
        }
    }

    fn dense_ffn(&self, x: &[f32], il: usize, threads: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let n_ff = cfg.n_ff;
        let (g_raw, g_ty, _) = self.raw(&format!("blk.{il}.ffn_gate.weight"));
        let (u_raw, u_ty, _) = self.raw(&format!("blk.{il}.ffn_up.weight"));
        let (d_raw, d_ty, _) = self.raw(&format!("blk.{il}.ffn_down.weight"));
        let mut gate = vec![0f32; n_ff];
        let mut up = vec![0f32; n_ff];
        let fused = std::env::var("ZK_NO_SIMD").is_err()
            && matches!(g_ty, GgmlType::Iq2S | GgmlType::Iq3S | GgmlType::Iq3Xxs)
            && g_ty == u_ty;
        if fused {
            let mut y8k = vec![0u8; n_embd / 256 * 292];
            crate::simd::quantize_q8_k(x, &mut y8k);
            let (bs, ts) = g_ty.block_shape().unwrap();
            let rbytes = n_embd / bs * ts;
            let total = 2 * n_ff;
            let gp = gate.as_mut_ptr() as usize;
            let up_p = up.as_mut_ptr() as usize;
            let y8r = &y8k[..];
            let gb = g_raw.as_ptr() as usize;
            let ub = u_raw.as_ptr() as usize;
            let gr = crate::store::replica_bases_for(gb).cloned();
            let ur = crate::store::replica_bases_for(ub).cloned();
            crate::pool::parallel_for_split_node(total, rbytes, move |node, t0, t1| {
                let pick = |rep: &Option<Vec<usize>>, mmap: usize| match rep {
                    Some(b) => b[node.min(b.len() - 1)],
                    None => mmap,
                };
                let (gbb, ubb) = (pick(&gr, gb), pick(&ur, ub));
                for task in t0..t1 {
                    if task < n_ff {
                        let row = unsafe { std::slice::from_raw_parts((gbb + task * rbytes) as *const u8, rbytes) };
                        let val = crate::simd::matvec_row_fast(g_ty, row, n_embd, y8r);
                        unsafe { *(gp as *mut f32).add(task) = val; }
                    } else {
                        let r = task - n_ff;
                        let row = unsafe { std::slice::from_raw_parts((ubb + r * rbytes) as *const u8, rbytes) };
                        let val = crate::simd::matvec_row_fast(u_ty, row, n_embd, y8r);
                        unsafe { *(up_p as *mut f32).add(r) = val; }
                    }
                }
            });
        } else {
            matvec_rows(g_raw, g_ty, n_ff, n_embd, x, &mut gate, threads);
            matvec_rows(u_raw, u_ty, n_ff, n_embd, x, &mut up, threads);
        }
        let mut hidden = vec![0f32; n_ff];
        for i in 0..n_ff {
            hidden[i] = gelu(gate[i]) * up[i];
        }
        let mut out = vec![0f32; n_embd];
        matvec_rows(d_raw, d_ty, n_embd, n_ff, &hidden, &mut out, threads);
        out
    }

    pub fn moe_pub(&self, attn_out: &[f32], il: usize, threads: usize) -> Vec<f32> {
        self.moe_ffn(attn_out, il, threads)
    }
    pub fn moe_batch_pub(&self, attn_outs: &[&[f32]; 4], il: usize, threads: usize) -> [Vec<f32>; 4] {
        self.moe_ffn_batch4(attn_outs, il, threads)
    }

    fn moe_ffn_batch4(&self, attn_outs: &[&[f32]; 4], il: usize, _threads: usize) -> [Vec<f32>; 4] {
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let eps = cfg.norm_eps;
        let inv_sqrt = 1.0 / (n_embd as f32).sqrt();
        let gscale = self.f32vec(&format!("blk.{il}.ffn_gate_inp.scale"));
        let (gr_raw, gr_ty, _) = self.raw(&format!("blk.{il}.ffn_gate_inp.weight"));
        let pn2 = self.f32vec(&format!("blk.{il}.pre_ffw_norm_2.weight"));

        let mut topks: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut weightss: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut xins: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for b in 0..4 {
            let mut rin = attn_outs[b].to_vec();
            rms_norm_inplace(&mut rin, None, eps);
            for i in 0..n_embd {
                rin[i] *= inv_sqrt * gscale[i];
            }
            let mut logits = vec![0f32; cfg.n_expert];
            matvec_rows(gr_raw, gr_ty, cfg.n_expert, n_embd, &rin, &mut logits, 4);
            crate::ops::softmax(&mut logits);
            let mut idx: Vec<usize> = (0..cfg.n_expert).collect();
            idx.sort_by(|a, bb| logits[*bb].partial_cmp(&logits[*a]).unwrap());
            topks[b] = idx[..cfg.n_expert_used].to_vec();
            let wsum: f32 = topks[b].iter().map(|e| logits[*e]).sum();
            weightss[b] = topks[b].iter().map(|e| logits[*e] / wsum).collect();
            let mut xin = attn_outs[b].to_vec();
            rms_norm_inplace(&mut xin, Some(&pn2), eps);
            xins[b] = xin;
        }

        let (gu_raw, gu_ty, gu_dims) = self.raw(&format!("blk.{il}.ffn_gate_up_exps.weight"));
        let (dn_raw, dn_ty, dn_dims) = self.raw(&format!("blk.{il}.ffn_down_exps.weight"));
        let n_ff = cfg.n_ff_exp;
        let k = cfg.n_expert_used;
        let ds_scale = self.f32vec(&format!("blk.{il}.ffn_down_exps.scale"));

        if std::env::var("ZK_DBGMOE").is_ok() {
            eprintln!("DBGMOE batch topk0={:?} w0={:?}", &topks[0], &weightss[0]);
        }

        let mut union: Vec<usize> = Vec::new();
        let mut groups: std::collections::HashMap<usize, Vec<(usize, usize)>> = std::collections::HashMap::new();
        for b in 0..4 {
            for (rank, &e) in topks[b].iter().enumerate() {
                if !groups.contains_key(&e) {
                    union.push(e);
                    groups.insert(e, Vec::new());
                }
                groups.get_mut(&e).unwrap().push((b, rank));
            }
        }
        let nu = union.len();
        if std::env::var("ZK_MOEUNION").is_ok() {
            eprintln!("MOEUNION layer{il} nu={nu} shares={:?}", {
                let mut cnt: Vec<usize> = groups.values().map(|v| v.len()).collect();
                cnt.sort();
                cnt
            });
        }

        let (bs, ts) = gu_ty.block_shape().unwrap();
        let row_bytes = n_embd / bs * ts;
        let exp_stride = gu_dims[0] as usize * gu_dims[1] as usize / bs * ts;
        let (bs2, ts2) = dn_ty.block_shape().unwrap();
        let drow_bytes = n_ff / bs2 * ts2;
        let d_stride = dn_dims[0] as usize * dn_dims[1] as usize / bs2 * ts2;

        let mut y8ks: Vec<Vec<u8>> = (0..4)
            .map(|b| {
                let mut y = vec![0u8; n_embd / 256 * 292];
                crate::simd::quantize_q8_k(&xins[b], &mut y);
                y
            })
            .collect();

        let mut gateup = vec![0f32; 4 * k * 2 * n_ff];
        let gu_ptr = gateup.as_mut_ptr() as usize;
        let total = nu * n_ff;
        let unionr = &union[..];
        let groupsr = &groups;
        let y8ksr = &y8ks[..];

        let guname = format!("blk.{il}.ffn_gate_up_exps.weight");
        let gu_bases: Vec<usize> = unionr
            .iter()
            .map(|&e| {
                let ename = format!("{guname}#e{e}");
                if let Some(o) = self.store.owned.get(&ename) {
                    o.as_ptr() as usize
                } else {
                    unsafe { gu_raw.as_ptr().add(e * exp_stride) as usize }
                }
            })
            .collect();
        let gu_base_len = exp_stride;
        let n_experts_total = 128usize;
        let nnodes = crate::pool::node_pools().pools.len();
        crate::pool::parallel_for_routed(total, row_bytes * 2, |task| {
            crate::numa::expert_owner(unionr[task / n_ff], n_experts_total, nnodes)
        }, |task| {
            {
                let ui = task / n_ff;
                let r = task % n_ff;
                let e = unionr[ui];
                let _ = e;
                let ebase_slice = unsafe {
                    std::slice::from_raw_parts(gu_bases[ui] as *const u8, gu_base_len)
                };
                let rowg = &ebase_slice[r * row_bytes..(r + 1) * row_bytes];
                let rowu = &ebase_slice[(n_ff + r) * row_bytes..(n_ff + r + 1) * row_bytes];
                for &(b, rank) in &groupsr[&e] {
                    let g = crate::simd::matvec_row_fast(gu_ty, rowg, n_embd, &y8ksr[b]);
                    let u = crate::simd::matvec_row_fast(gu_ty, rowu, n_embd, &y8ksr[b]);
                    unsafe {
                        *(gu_ptr as *mut f32).add(b * k * 2 * n_ff + rank * 2 * n_ff + r) = g;
                        *(gu_ptr as *mut f32).add(b * k * 2 * n_ff + rank * 2 * n_ff + n_ff + r) = u;
                    }
                }
            }
        });

        if std::env::var("ZK_DBGMOE").is_ok() {
            eprintln!("DBGMOE batch gateup[0..6]={:?} sum={:.4}", &gateup[..6], gateup.iter().sum::<f32>());
            eprintln!("DBGMOE batch nu={} union={:?}", nu, &union[..nu.min(10)]);
        }

        let yblk = n_ff / 32 * 34;
        let mut y80s = vec![0u8; 4 * k * yblk];
        for b in 0..4 {
            for rank in 0..k {
                let base = b * k * 2 * n_ff + rank * 2 * n_ff;
                let mut hidden = vec![0f32; n_ff];
                for i in 0..n_ff {
                    hidden[i] = gelu(gateup[base + i]) * gateup[base + n_ff + i];
                }
                crate::simd::quantize_q8_0(&hidden, &mut y80s[(b * k + rank) * yblk..(b * k + rank + 1) * yblk]);
            }
        }

        let mut dproj = vec![0f32; 4 * k * n_embd];
        let dp_ptr = dproj.as_mut_ptr() as usize;
        let total2 = nu * n_embd;
        let y80sr = &y80s[..];
        let dnname = format!("blk.{il}.ffn_down_exps.weight");
        let dn_bases: Vec<usize> = unionr
            .iter()
            .map(|&e| {
                let ename = format!("{dnname}#e{e}");
                if let Some(o) = self.store.owned.get(&ename) {
                    o.as_ptr() as usize
                } else {
                    unsafe { dn_raw.as_ptr().add(e * d_stride) as usize }
                }
            })
            .collect();
        crate::pool::parallel_for_routed(total2, drow_bytes, |task| {
            crate::numa::expert_owner(unionr[task / n_embd], 128, nnodes)
        }, |task| {
            {
                let ui = task / n_embd;
                let r = task % n_embd;
                let e = unionr[ui];
                let ebase_slice = unsafe { std::slice::from_raw_parts(dn_bases[ui] as *const u8, d_stride) };
                let row = &ebase_slice[r * drow_bytes..(r + 1) * drow_bytes];
                for &(b, rank) in &groupsr[&e] {
                    let v = crate::simd::matvec_row_fast(dn_ty, row, n_ff, &y80sr[(b * k + rank) * yblk..(b * k + rank + 1) * yblk]);
                    unsafe { *(dp_ptr as *mut f32).add(b * k * n_embd + rank * n_embd + r) = v; }
                }
            }
        });

        if std::env::var("ZK_DBGMOE").is_ok() {
            eprintln!("DBGMOE batch dproj[0..6]={:?} sum={:.4}", &dproj[..6], dproj.iter().sum::<f32>());
            eprintln!("DBGMOE batch y80 len={} nonzero={}", y80s.len(), y80s.iter().filter(|&&v| v != 0).count());
        }

        let mut outs: [Vec<f32>; 4] = [vec![0f32; n_embd], vec![0f32; n_embd], vec![0f32; n_embd], vec![0f32; n_embd]];
        for b in 0..4 {
            for (rank, &e) in topks[b].iter().enumerate() {
                let w = weightss[b][rank];
                let escale = ds_scale.get(e).copied().unwrap_or(1.0);
                let base = b * k * n_embd + rank * n_embd;
                for i in 0..n_embd {
                    outs[b][i] += w * dproj[base + i] * escale;
                }
            }
        }
        let pn = self.f32vec(&format!("blk.{il}.post_ffw_norm_2.weight"));
        for b in 0..4 {
            rms_norm_inplace(&mut outs[b], Some(&pn), eps);
        }
        let _ = &mut y8ks;
        outs
    }

    fn moe_ffn_batch8(&self, attn_outs: &[&[f32]; 8], il: usize, _threads: usize) -> [Vec<f32>; 8] {
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let eps = cfg.norm_eps;
        let inv_sqrt = 1.0 / (n_embd as f32).sqrt();
        let gscale = self.f32vec(&format!("blk.{il}.ffn_gate_inp.scale"));
        let (gr_raw, gr_ty, _) = self.raw(&format!("blk.{il}.ffn_gate_inp.weight"));
        let pn2 = self.f32vec(&format!("blk.{il}.pre_ffw_norm_2.weight"));

        let mut topks: [Vec<usize>; 8] = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut weightss: [Vec<f32>; 8] = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut xins: [Vec<f32>; 8] = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for b in 0..8 {
            let mut rin = attn_outs[b].to_vec();
            rms_norm_inplace(&mut rin, None, eps);
            for i in 0..n_embd {
                rin[i] *= inv_sqrt * gscale[i];
            }
            let mut logits = vec![0f32; cfg.n_expert];
            matvec_rows(gr_raw, gr_ty, cfg.n_expert, n_embd, &rin, &mut logits, 4);
            crate::ops::softmax(&mut logits);
            let mut idx: Vec<usize> = (0..cfg.n_expert).collect();
            idx.sort_by(|a, bb| logits[*bb].partial_cmp(&logits[*a]).unwrap());
            topks[b] = idx[..cfg.n_expert_used].to_vec();
            let wsum: f32 = topks[b].iter().map(|e| logits[*e]).sum();
            weightss[b] = topks[b].iter().map(|e| logits[*e] / wsum).collect();
            let mut xin = attn_outs[b].to_vec();
            rms_norm_inplace(&mut xin, Some(&pn2), eps);
            xins[b] = xin;
        }

        let (gu_raw, gu_ty, gu_dims) = self.raw(&format!("blk.{il}.ffn_gate_up_exps.weight"));
        let (dn_raw, dn_ty, dn_dims) = self.raw(&format!("blk.{il}.ffn_down_exps.weight"));
        let n_ff = cfg.n_ff_exp;
        let k = cfg.n_expert_used;
        let ds_scale = self.f32vec(&format!("blk.{il}.ffn_down_exps.scale"));

        if std::env::var("ZK_DBGMOE").is_ok() {
            eprintln!("DBGMOE batch topk0={:?} w0={:?}", &topks[0], &weightss[0]);
        }

        let mut union: Vec<usize> = Vec::new();
        let mut groups: std::collections::HashMap<usize, Vec<(usize, usize)>> = std::collections::HashMap::new();
        for b in 0..8 {
            for (rank, &e) in topks[b].iter().enumerate() {
                if !groups.contains_key(&e) {
                    union.push(e);
                    groups.insert(e, Vec::new());
                }
                groups.get_mut(&e).unwrap().push((b, rank));
            }
        }
        let nu = union.len();
        if std::env::var("ZK_MOEUNION").is_ok() {
            eprintln!("MOEUNION layer{il} nu={nu} shares={:?}", {
                let mut cnt: Vec<usize> = groups.values().map(|v| v.len()).collect();
                cnt.sort();
                cnt
            });
        }

        let (bs, ts) = gu_ty.block_shape().unwrap();
        let row_bytes = n_embd / bs * ts;
        let exp_stride = gu_dims[0] as usize * gu_dims[1] as usize / bs * ts;
        let (bs2, ts2) = dn_ty.block_shape().unwrap();
        let drow_bytes = n_ff / bs2 * ts2;
        let d_stride = dn_dims[0] as usize * dn_dims[1] as usize / bs2 * ts2;

        let mut y8ks: Vec<Vec<u8>> = (0..8)
            .map(|b| {
                let mut y = vec![0u8; n_embd / 256 * 292];
                crate::simd::quantize_q8_k(&xins[b], &mut y);
                y
            })
            .collect();

        let mut gateup = vec![0f32; 8 * k * 2 * n_ff];
        let gu_ptr = gateup.as_mut_ptr() as usize;
        let total = nu * n_ff;
        let unionr = &union[..];
        let groupsr = &groups;
        let y8ksr = &y8ks[..];

        let guname = format!("blk.{il}.ffn_gate_up_exps.weight");
        let gu_bases: Vec<usize> = unionr
            .iter()
            .map(|&e| {
                let ename = format!("{guname}#e{e}");
                if let Some(o) = self.store.owned.get(&ename) {
                    o.as_ptr() as usize
                } else {
                    unsafe { gu_raw.as_ptr().add(e * exp_stride) as usize }
                }
            })
            .collect();
        let gu_base_len = exp_stride;
        let n_experts_total = 128usize;
        let nnodes = crate::pool::node_pools().pools.len();
        crate::pool::parallel_for_routed(total, row_bytes * 2, |task| {
            crate::numa::expert_owner(unionr[task / n_ff], n_experts_total, nnodes)
        }, |task| {
            {
                let ui = task / n_ff;
                let r = task % n_ff;
                let e = unionr[ui];
                let _ = e;
                let ebase_slice = unsafe {
                    std::slice::from_raw_parts(gu_bases[ui] as *const u8, gu_base_len)
                };
                let rowg = &ebase_slice[r * row_bytes..(r + 1) * row_bytes];
                let rowu = &ebase_slice[(n_ff + r) * row_bytes..(n_ff + r + 1) * row_bytes];
                for &(b, rank) in &groupsr[&e] {
                    let g = crate::simd::matvec_row_fast(gu_ty, rowg, n_embd, &y8ksr[b]);
                    let u = crate::simd::matvec_row_fast(gu_ty, rowu, n_embd, &y8ksr[b]);
                    unsafe {
                        *(gu_ptr as *mut f32).add(b * k * 2 * n_ff + rank * 2 * n_ff + r) = g;
                        *(gu_ptr as *mut f32).add(b * k * 2 * n_ff + rank * 2 * n_ff + n_ff + r) = u;
                    }
                }
            }
        });

        if std::env::var("ZK_DBGMOE").is_ok() {
            eprintln!("DBGMOE batch gateup[0..6]={:?} sum={:.4}", &gateup[..6], gateup.iter().sum::<f32>());
            eprintln!("DBGMOE batch nu={} union={:?}", nu, &union[..nu.min(10)]);
        }

        let yblk = n_ff / 32 * 34;
        let mut y80s = vec![0u8; 8 * k * yblk];
        for b in 0..8 {
            for rank in 0..k {
                let base = b * k * 2 * n_ff + rank * 2 * n_ff;
                let mut hidden = vec![0f32; n_ff];
                for i in 0..n_ff {
                    hidden[i] = gelu(gateup[base + i]) * gateup[base + n_ff + i];
                }
                crate::simd::quantize_q8_0(&hidden, &mut y80s[(b * k + rank) * yblk..(b * k + rank + 1) * yblk]);
            }
        }

        let mut dproj = vec![0f32; 8 * k * n_embd];
        let dp_ptr = dproj.as_mut_ptr() as usize;
        let total2 = nu * n_embd;
        let y80sr = &y80s[..];
        let dnname = format!("blk.{il}.ffn_down_exps.weight");
        let dn_bases: Vec<usize> = unionr
            .iter()
            .map(|&e| {
                let ename = format!("{dnname}#e{e}");
                if let Some(o) = self.store.owned.get(&ename) {
                    o.as_ptr() as usize
                } else {
                    unsafe { dn_raw.as_ptr().add(e * d_stride) as usize }
                }
            })
            .collect();
        crate::pool::parallel_for_routed(total2, drow_bytes, |task| {
            crate::numa::expert_owner(unionr[task / n_embd], 128, nnodes)
        }, |task| {
            {
                let ui = task / n_embd;
                let r = task % n_embd;
                let e = unionr[ui];
                let ebase_slice = unsafe { std::slice::from_raw_parts(dn_bases[ui] as *const u8, d_stride) };
                let row = &ebase_slice[r * drow_bytes..(r + 1) * drow_bytes];
                for &(b, rank) in &groupsr[&e] {
                    let v = crate::simd::matvec_row_fast(dn_ty, row, n_ff, &y80sr[(b * k + rank) * yblk..(b * k + rank + 1) * yblk]);
                    unsafe { *(dp_ptr as *mut f32).add(b * k * n_embd + rank * n_embd + r) = v; }
                }
            }
        });

        if std::env::var("ZK_DBGMOE").is_ok() {
            eprintln!("DBGMOE batch dproj[0..6]={:?} sum={:.4}", &dproj[..6], dproj.iter().sum::<f32>());
            eprintln!("DBGMOE batch y80 len={} nonzero={}", y80s.len(), y80s.iter().filter(|&&v| v != 0).count());
        }

        let mut outs: [Vec<f32>; 8] = [vec![0f32; n_embd], vec![0f32; n_embd], vec![0f32; n_embd], vec![0f32; n_embd], vec![0f32; n_embd], vec![0f32; n_embd], vec![0f32; n_embd], vec![0f32; n_embd]];
        for b in 0..8 {
            for (rank, &e) in topks[b].iter().enumerate() {
                let w = weightss[b][rank];
                let escale = ds_scale.get(e).copied().unwrap_or(1.0);
                let base = b * k * n_embd + rank * n_embd;
                for i in 0..n_embd {
                    outs[b][i] += w * dproj[base + i] * escale;
                }
            }
        }
        let pn = self.f32vec(&format!("blk.{il}.post_ffw_norm_2.weight"));
        for b in 0..8 {
            rms_norm_inplace(&mut outs[b], Some(&pn), eps);
        }
        let _ = &mut y8ks;
        outs
    }

    fn moe_ffn(&self, attn_out: &[f32], il: usize, threads: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let eps = cfg.norm_eps;

        let mut rin = attn_out.to_vec();
        rms_norm_inplace(&mut rin, None, eps);
        let inv_sqrt = 1.0 / (n_embd as f32).sqrt();
        let gscale = self.f32vec(&format!("blk.{il}.ffn_gate_inp.scale"));
        for i in 0..n_embd {
            rin[i] *= inv_sqrt * gscale[i];
        }
        let (gr_raw, gr_ty, _) = self.raw(&format!("blk.{il}.ffn_gate_inp.weight"));
        let mut logits = vec![0f32; cfg.n_expert];
        matvec_rows(gr_raw, gr_ty, cfg.n_expert, n_embd, &rin, &mut logits, threads);
        if std::env::var("ZK_DUMP").is_ok() && il == 0 {
            eprint!("DUMP ffn_moe_logits-0 first8:");
            for v in logits.iter().take(8) { eprint!(" {:.5}", v); }
            eprintln!(" sum={:.4}", logits.iter().sum::<f32>());
        }

        crate::ops::softmax(&mut logits);
        let mut idx: Vec<usize> = (0..cfg.n_expert).collect();
        idx.sort_by(|a, b| logits[*b].partial_cmp(&logits[*a]).unwrap());
        let topk: Vec<usize> = idx[..cfg.n_expert_used].to_vec();
        let wsum: f32 = topk.iter().map(|e| logits[*e]).sum();
        let weights: Vec<f32> = topk.iter().map(|e| logits[*e] / wsum).collect();
        if std::env::var("ZK_DUMP").is_ok() && il == 0 {
            eprint!("DUMP ffn_moe_weights-0 idx:");
            for (k, e) in topk.iter().enumerate() { eprint!(" {}={:.4}", e, weights[k]); }
            eprintln!();
        }

        if std::env::var("ZK_DBGMOE").is_ok() {
            eprintln!("DBGMOE single topk={:?} w={:?}", &topk, &weights);
        }
        let pn2 = self.f32vec(&format!("blk.{il}.pre_ffw_norm_2.weight"));
        let mut xin = attn_out.to_vec();
        rms_norm_inplace(&mut xin, Some(&pn2), eps);

        let (gu_raw, gu_ty, gu_dims) = self.raw(&format!("blk.{il}.ffn_gate_up_exps.weight"));
        let (dn_raw, dn_ty, dn_dims) = self.raw(&format!("blk.{il}.ffn_down_exps.weight"));
        let n_ff = cfg.n_ff_exp;

        let mut out = vec![0f32; n_embd];
        let mut y8k_cache: Option<Vec<u8>> = None;
        let ds_scale = self.f32vec(&format!("blk.{il}.ffn_down_exps.scale"));

        let use_simd = gu_ty == GgmlType::Iq3Xxs && dn_ty == GgmlType::Iq4Nl && std::env::var("ZK_NO_SIMD").is_err();
        if use_simd {
            let (bs, ts) = gu_ty.block_shape().unwrap();
            let row_bytes = n_embd / bs * ts;
            let exp_stride = gu_dims[0] as usize * gu_dims[1] as usize / bs * ts;
            let (bs2, ts2) = dn_ty.block_shape().unwrap();
            let drow_bytes = n_ff / bs2 * ts2;
            let d_stride = dn_dims[0] as usize * dn_dims[1] as usize / bs2 * ts2;
            let k = topk.len();
            let mut y8k = vec![0u8; n_embd / 256 * 292];
            crate::simd::quantize_q8_k(&xin, &mut y8k);

            let mut gateup = vec![0f32; k * 2 * n_ff];
            let gu_ptr = gateup.as_mut_ptr() as usize;
            let total = k * n_ff;
            let y8kr = &y8k[..];
            let topkr = &topk[..];
            let __tm4 = crate::prof::Timer::start(&crate::prof::MOE_PASS1);
            let guname1 = format!("blk.{il}.ffn_gate_up_exps.weight");
            let gu_bases: Vec<usize> = topk
                .iter()
                .map(|&e| {
                    let ename = format!("{guname1}#e{e}");
                    if let Some(o) = self.store.owned.get(&ename) {
                        o.as_ptr() as usize
                    } else {
                        unsafe { gu_raw.as_ptr().add(e * exp_stride) as usize }
                    }
                })
                .collect();
            let nnodes1 = crate::pool::node_pools().pools.len();
            let moeseq = std::env::var("ZK_MOESEQ").is_ok();
            if moeseq {
                for ei in 0..k {
                    let eb = gu_bases[ei];
                    crate::pool::parallel_for(n_ff, row_bytes * 2, |r0, r1| {
                        for r in r0..r1 {
                            let ebase_slice = unsafe { std::slice::from_raw_parts(eb as *const u8, exp_stride) };
                            let row = &ebase_slice[r * row_bytes..(r + 1) * row_bytes];
                            let g = crate::simd::matvec_row_fast(gu_ty, row, n_embd, y8kr);
                            let rowu = &ebase_slice[(n_ff + r) * row_bytes..(n_ff + r + 1) * row_bytes];
                            let u = crate::simd::matvec_row_fast(gu_ty, rowu, n_embd, y8kr);
                            unsafe {
                                *(gu_ptr as *mut f32).add(ei * 2 * n_ff + r) = g;
                                *(gu_ptr as *mut f32).add(ei * 2 * n_ff + n_ff + r) = u;
                            }
                        }
                    });
                }
            } else {
            crate::pool::parallel_for_routed(total, row_bytes * 2, |task| {
                crate::numa::expert_owner(topkr[task / n_ff], 128, nnodes1)
            }, |task| {
                {
                    let ei = task / n_ff;
                    let r = task % n_ff;
                    let ebase_slice = unsafe { std::slice::from_raw_parts(gu_bases[ei] as *const u8, exp_stride) };
                    let row = &ebase_slice[r * row_bytes..(r + 1) * row_bytes];
                    let g = crate::simd::matvec_row_fast(gu_ty, row, n_embd, y8kr);
                    let rowu = &ebase_slice[(n_ff + r) * row_bytes..(n_ff + r + 1) * row_bytes];
                    let u = crate::simd::matvec_row_fast(gu_ty, rowu, n_embd, y8kr);
                    unsafe {
                        *(gu_ptr as *mut f32).add(ei * 2 * n_ff + r) = g;
                        *(gu_ptr as *mut f32).add(ei * 2 * n_ff + n_ff + r) = u;
                    }
                }
            });
            }
            drop(__tm4);
            if std::env::var("ZK_DBGMOE").is_ok() {
                eprintln!("DBGMOE single gateup[0..6]={:?} sum={:.4}", &gateup[..6], gateup.iter().sum::<f32>());
            }

            let __tm5 = crate::prof::Timer::start(&crate::prof::MOE_HIDDEN);
            let mut y80s = vec![0u8; k * (n_ff / 32 * 34)];
            for ei in 0..k {
                let mut hidden = vec![0f32; n_ff];
                for i in 0..n_ff {
                    hidden[i] = gelu(gateup[ei * 2 * n_ff + i]) * gateup[ei * 2 * n_ff + n_ff + i];
                }
                crate::simd::quantize_q8_0(&hidden, &mut y80s[ei * (n_ff / 32 * 34)..(ei + 1) * (n_ff / 32 * 34)]);
            }

            let mut dproj = vec![0f32; k * n_embd];
            let dp_ptr = dproj.as_mut_ptr() as usize;
            let total2 = k * n_embd;
            let y80sr = &y80s[..];
            let topkr2 = &topk[..];
            let yblk = n_ff / 32 * 34;
            drop(__tm5);
            let __tm6 = crate::prof::Timer::start(&crate::prof::MOE_PASS2);
            let dnname1 = format!("blk.{il}.ffn_down_exps.weight");
            let dn_bases: Vec<usize> = topk
                .iter()
                .map(|&e| {
                    let ename = format!("{dnname1}#e{e}");
                    if let Some(o) = self.store.owned.get(&ename) {
                        o.as_ptr() as usize
                    } else {
                        unsafe { dn_raw.as_ptr().add(e * d_stride) as usize }
                    }
                })
                .collect();
            let _ = topkr2;
            if moeseq {
                for ei in 0..k {
                    let eb = dn_bases[ei];
                    let yq = &y80sr[ei * yblk..(ei + 1) * yblk];
                    crate::pool::parallel_for(n_embd, drow_bytes, |r0, r1| {
                        for r in r0..r1 {
                            let ebase_slice = unsafe { std::slice::from_raw_parts(eb as *const u8, d_stride) };
                            let row = &ebase_slice[r * drow_bytes..(r + 1) * drow_bytes];
                            let v = crate::simd::matvec_row_fast(dn_ty, row, n_ff, yq);
                            unsafe { *(dp_ptr as *mut f32).add(ei * n_embd + r) = v; }
                        }
                    });
                }
            } else {
            crate::pool::parallel_for_routed(total2, drow_bytes, |task| {
                crate::numa::expert_owner(topkr2[task / n_embd], 128, nnodes1)
            }, |task| {
                {
                    let ei = task / n_embd;
                    let r = task % n_embd;
                    let ebase_slice = unsafe { std::slice::from_raw_parts(dn_bases[ei] as *const u8, d_stride) };
                    let row = &ebase_slice[r * drow_bytes..(r + 1) * drow_bytes];
                    let v = crate::simd::matvec_row_fast(dn_ty, row, n_ff, &y80sr[ei * yblk..(ei + 1) * yblk]);
                    unsafe { *(dp_ptr as *mut f32).add(task) = v; }
                }
            });
            }
            drop(__tm6);
            if std::env::var("ZK_DBGMOE").is_ok() {
                eprintln!("DBGMOE single dproj[0..6]={:?} sum={:.4}", &dproj[..6], dproj.iter().sum::<f32>());
            }
            for (rank, &e) in topk.iter().enumerate() {
                let w = weights[rank];
                let escale = ds_scale.get(e).copied().unwrap_or(1.0);
                for i in 0..n_embd {
                    out[i] += w * dproj[rank * n_embd + i] * escale;
                }
            }
        } else {
        for (rank, &e) in topk.iter().enumerate() {

            let (bs, ts) = gu_ty.block_shape().unwrap();
            let row_bytes = n_embd / bs * ts;
            let exp_stride = gu_dims[0] as usize * gu_dims[1] as usize / bs * ts;
            let ebase = e * exp_stride;
            let mut hidden = vec![0f32; n_ff];
            let mut scratch = vec![0f32; n_embd];
            let mut gatev = vec![0f32; n_ff];
            let mut upv = vec![0f32; n_ff];
            if gu_ty == GgmlType::Iq3Xxs && std::env::var("ZK_NO_SIMD").is_err() {
                let y8k = y8k_cache.get_or_insert_with(|| {
                    let mut y = vec![0u8; n_embd / 256 * 292];
                    crate::simd::quantize_q8_k(&xin, &mut y);
                    y
                });

                let gv_ptr = gatev.as_mut_ptr() as usize;
                let uv_ptr = upv.as_mut_ptr() as usize;
                let chunk = n_ff.div_ceil(threads);
                std::thread::scope(|sc| {
                    for t in 0..threads {
                        let r0 = t * chunk;
                        let r1 = (r0 + chunk).min(n_ff);
                        if r0 >= r1 { break; }
                        let gu_raw = &gu_raw;
                        let y8k = &*y8k;
                        sc.spawn(move || {
                            for r in r0..r1 {
                                let row = &gu_raw[ebase + r * row_bytes..ebase + (r + 1) * row_bytes];
                                let g = crate::simd::matvec_row_fast(gu_ty, row, n_embd, y8k);
                                unsafe { *(gv_ptr as *mut f32).add(r) = g; }
                                let rowu = &gu_raw[ebase + (n_ff + r) * row_bytes..ebase + (n_ff + r + 1) * row_bytes];
                                let u = crate::simd::matvec_row_fast(gu_ty, rowu, n_embd, y8k);
                                unsafe { *(uv_ptr as *mut f32).add(r) = u; }
                            }
                        });
                    }
                });
            } else {
                for r in 0..n_ff {
                    let row = &gu_raw[ebase + r * row_bytes..ebase + (r + 1) * row_bytes];
                    dequant_row(gu_ty, row, &mut scratch);
                    gatev[r] = scratch.iter().zip(&xin).map(|(a, b)| a * b).sum::<f32>();
                }
                for r in 0..n_ff {
                    let row = &gu_raw[ebase + (n_ff + r) * row_bytes..ebase + (n_ff + r + 1) * row_bytes];
                    dequant_row(gu_ty, row, &mut scratch);
                    upv[r] = scratch.iter().zip(&xin).map(|(a, b)| a * b).sum::<f32>();
                }
            }
            for i in 0..n_ff {
                hidden[i] = gelu(gatev[i]) * upv[i];
            }

            let (bs2, ts2) = dn_ty.block_shape().unwrap();
            let drow_bytes = n_ff / bs2 * ts2;
            let d_stride = dn_dims[0] as usize * dn_dims[1] as usize / bs2 * ts2;
            let dbase = e * d_stride;
            let mut dscratch = vec![0f32; n_ff];
            let mut dproj = vec![0f32; n_embd];
            if dn_ty == GgmlType::Iq4Nl && std::env::var("ZK_NO_SIMD").is_err() {
                let mut y80 = vec![0u8; n_ff / 32 * 34];
                crate::simd::quantize_q8_0(&hidden, &mut y80);
                let dp_ptr = dproj.as_mut_ptr() as usize;
                let chunk = n_embd.div_ceil(threads);
                std::thread::scope(|sc| {
                    for t in 0..threads {
                        let r0 = t * chunk;
                        let r1 = (r0 + chunk).min(n_embd);
                        if r0 >= r1 { break; }
                        let dn_raw = &dn_raw;
                        let y80 = &y80;
                        sc.spawn(move || {
                            for r in r0..r1 {
                                let row = &dn_raw[dbase + r * drow_bytes..dbase + (r + 1) * drow_bytes];
                                let v = crate::simd::matvec_row_fast(dn_ty, row, n_ff, y80);
                                unsafe { *(dp_ptr as *mut f32).add(r) = v; }
                            }
                        });
                    }
                });
            } else {
                for r in 0..n_embd {
                    let row = &dn_raw[dbase + r * drow_bytes..dbase + (r + 1) * drow_bytes];
                    dequant_row(dn_ty, row, &mut dscratch);
                    dproj[r] = dscratch.iter().zip(&hidden).map(|(a, b)| a * b).sum::<f32>();
                }
            }
            let w = weights[rank];
            let escale = ds_scale.get(e).copied().unwrap_or(1.0);
            for i in 0..n_embd {
                out[i] += w * dproj[i] * escale;
            }
        }

        }
        let pn = self.f32vec(&format!("blk.{il}.post_ffw_norm_2.weight"));
        rms_norm_inplace(&mut out, Some(&pn), eps);
        out
    }
}

fn fp16_round(x: f32) -> f32 {
    half::f16::from_f32(x).to_f32()
}

pub struct KvCache {
    pub n_kv: usize,
    pub hd: usize,
    pub k: Vec<f32>,
    pub v: Vec<f32>,

    pub k16: Vec<u16>,
    pub v16: Vec<u16>,
    pub fp16: bool,
    pub len: usize,

    pub window: usize,
}

impl KvCache {
    pub fn new(n_kv: usize, hd: usize) -> Self {
        Self::new_windowed(n_kv, hd, 0)
    }
    pub fn new_windowed(n_kv: usize, hd: usize, window: usize) -> Self {
        Self {
            n_kv,
            hd,
            k: Vec::new(),
            v: Vec::new(),
            k16: Vec::new(),
            v16: Vec::new(),
            fp16: std::env::var("ZK_FP16KV").is_ok(),
            len: 0,
            window,
        }
    }
    #[inline]
    fn phys(&self, pos: usize) -> usize {

        if self.window > 0 { pos % (self.window + 16) } else { pos }
    }
    pub fn push(&mut self, k: &[f32], v: &[f32]) {
        let stride = self.n_kv * self.hd;
        let off = self.phys(self.len) * stride;
        if !self.fp16 && self.k.len() < off + stride {
            self.k.resize(off + stride, 0.0);
            self.v.resize(off + stride, 0.0);
        }
        if self.fp16 {
            if self.k16.len() < off + stride {
                self.k16.resize(off + stride, 0);
                self.v16.resize(off + stride, 0);
            }
            unsafe {
                crate::simd::f32_to_f16_batch(k, &mut self.k16[off..off + stride]);
                crate::simd::f32_to_f16_batch(v, &mut self.v16[off..off + stride]);
            }
        } else {
            self.k[off..off + stride].copy_from_slice(k);
            self.v[off..off + stride].copy_from_slice(v);
        }
        self.len += 1;
    }
    pub fn k_at(&self, head: usize, pos: usize) -> &[f32] {
        let off = self.phys(pos) * self.n_kv * self.hd + head * self.hd;
        &self.k[off..off + self.hd]
    }
    pub fn v_at(&self, head: usize, pos: usize) -> &[f32] {
        let off = self.phys(pos) * self.n_kv * self.hd + head * self.hd;
        &self.v[off..off + self.hd]
    }
    pub fn k16_at(&self, head: usize, pos: usize) -> &[u16] {
        let off = self.phys(pos) * self.n_kv * self.hd + head * self.hd;
        &self.k16[off..off + self.hd]
    }
    pub fn v16_at(&self, head: usize, pos: usize) -> &[u16] {
        let off = self.phys(pos) * self.n_kv * self.hd + head * self.hd;
        &self.v16[off..off + self.hd]
    }
}
