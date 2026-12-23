
use crate::store::WeightStore;
use zirkon_gguf::GgmlType;

pub fn dump_vec(name: &str, v: &[f32]) {
    if std::env::var("ZK_DUMP").is_err() {
        return;
    }
    std::fs::create_dir_all("zkdump").ok();
    let path = format!("zkdump/{name}.f32");
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(path, bytes).ok();
}

pub fn cbd(name: &str, il: usize, v: &[f32]) {
    if std::env::var("ZK_CBD").is_err() {
        return;
    }
    let n = v.len();
    let sa: f32 = v.iter().map(|x| x.abs()).sum();
    let mx = v.iter().map(|x| x.abs()).fold(0f32, f32::max);
    eprintln!(
        "CBD {name}[{il}] n={n} meanabs={:.6} maxabs={:.4} first=[{:.5},{:.5},{:.5},{:.5}]",
        sa / n.max(1) as f32,
        mx,
        v.first().copied().unwrap_or(0.0),
        v.get(1).copied().unwrap_or(0.0),
        v.get(2).copied().unwrap_or(0.0),
        v.get(3).copied().unwrap_or(0.0)
    );
}

pub struct GlmConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub d_conv: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub expert_ff: usize,
    pub dense_ff: usize,
    pub n_dense_lead: usize,
    pub vocab: usize,
    pub clamp_exp: Vec<f32>,
    pub clamp_shexp: Vec<f32>,
    pub hc: usize,
    pub hc_mix_dim: usize,
    pub sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub mla_head: usize,
    pub qk_dim: usize,
    pub v_dim: usize,
    pub idx_head: usize,
    pub idx_dim: usize,
    pub kpool: usize,
    pub top_k: usize,
    pub gate_lower_bound: f32,
    pub expert_scale: f32,
    pub rms_eps: f32,
    pub norm_eps: f32,
}

impl GlmConfig {
    pub fn from_store(store: &WeightStore) -> Self {
        let g = &store.gguf;
        let meta_u32 = |k: &str, dflt: u32| g.meta_u32(k).unwrap_or(dflt);
        let meta_f32 = |k: &str, dflt: f32| {
            g.metadata.iter().find(|(kk, _)| kk == k).and_then(|(_, v)| match v {
                zirkon_gguf::Value::F32(x) => Some(*x),
                zirkon_gguf::Value::F64(x) => Some(*x as f32),
                _ => None,
            }).unwrap_or(dflt)
        };
        let meta_f32_arr = |k: &str, n: usize, dflt: f32| {
            g.metadata.iter().find(|(kk, _)| kk == k).and_then(|(_, v)| {
                if let zirkon_gguf::Value::Arr(a) = v {
                    let out: Vec<f32> = a.iter().map(|x| match x {
                        zirkon_gguf::Value::F32(f) => *f,
                        zirkon_gguf::Value::F64(f) => *f as f32,
                        _ => 0.0,
                    }).collect();
                    Some(out)
                } else { None }
            }).unwrap_or_else(|| vec![dflt; n])
        };

        let n_layer_all = meta_u32("glm5-next.block_count", 46) as usize;
        let nextn = meta_u32("glm5-next.nextn_predict_layers", 1) as usize;
        let n_layer = n_layer_all - nextn;
        Self {
            n_layer,
            n_embd: meta_u32("glm5-next.embedding_length", 4096) as usize,
            n_head: meta_u32("glm5-next.attention.head_count", 64) as usize,
            head_dim: meta_u32("glm5-next.kda.head_dim", 128) as usize,
            d_conv: meta_u32("glm5-next.ssm.conv_kernel", 4) as usize,
            n_expert: meta_u32("glm5-next.expert_count", 288) as usize,
            n_expert_used: meta_u32("glm5-next.expert_used_count", 8) as usize,
            expert_ff: meta_u32("glm5-next.expert_feed_forward_length", 2048) as usize,
            dense_ff: meta_u32("glm5-next.feed_forward_length", 12288) as usize,
            n_dense_lead: meta_u32("glm5-next.leading_dense_block_count", 3) as usize,
            vocab: meta_u32("glm5-next.vocab_size", 154880) as usize,
            hc: meta_u32("glm5-next.hyper_connection.count", 4) as usize,
            hc_mix_dim: 24,
            sinkhorn_iters: meta_u32("glm5-next.hyper_connection.sinkhorn_iterations", 20) as usize,
            hc_eps: meta_f32("glm5-next.hyper_connection.epsilon", 1e-6),
            q_lora: meta_u32("glm5-next.attention.q_lora_rank", 1536) as usize,
            kv_lora: meta_u32("glm5-next.attention.kv_lora_rank", 512) as usize,
            mla_head: 64,
            qk_dim: 256,
            v_dim: 256,
            idx_head: meta_u32("glm5-next.attention.indexer.head_count", 32) as usize,
            idx_dim: meta_u32("glm5-next.attention.indexer.key_length", 128) as usize,
            kpool: meta_u32("glm5-next.attention.indexer.kpool", 4) as usize,
            top_k: meta_u32("glm5-next.attention.indexer.top_k", 2048) as usize,
            gate_lower_bound: meta_f32("glm5-next.kda.gate_lower_bound", -5.0),
            expert_scale: meta_f32("glm5-next.expert_weights_scale", 2.5),
            rms_eps: meta_f32("glm5-next.attention.layer_norm_rms_epsilon", 1e-5),
            clamp_exp: meta_f32_arr("glm5-next.swiglu_clamp_exp", n_layer_all, 0.0),
            clamp_shexp: meta_f32_arr("glm5-next.swiglu_clamp_shexp", n_layer_all, 0.0),
            norm_eps: 1e-6,
        }
    }

    pub fn is_dsa(&self, il: usize) -> bool {
        il % 4 == 3
    }
    pub fn d_inner(&self) -> usize {
        self.n_head * self.head_dim
    }
}

pub struct GlmState {

    pub conv_q: Vec<Vec<f32>>,
    pub conv_k: Vec<Vec<f32>>,
    pub conv_v: Vec<Vec<f32>>,
    pub ssm: Vec<Vec<f32>>,
    pub pos: usize,

    pub h_nextn: Vec<f32>,

    pub scan_inputs: Vec<Vec<KdaScanInput>>,

    pub capture_scan_inputs: bool,

    pub batch_xns: Vec<Vec<f32>>,
}

#[derive(Clone, Default)]
pub struct KdaScanInput {
    pub qp: Vec<f32>,
    pub kp: Vec<f32>,
    pub vp: Vec<f32>,
    pub g1pre: Vec<f32>,
    pub beta_pre: Vec<f32>,
}

impl GlmState {
    pub fn new(cfg: &GlmConfig) -> Self {
        let d_inner = cfg.d_inner();
        let mut conv_q = Vec::new();
        let mut conv_k = Vec::new();
        let mut conv_v = Vec::new();
        let mut ssm = Vec::new();
        for il in 0..cfg.n_layer {
            if cfg.is_dsa(il) {
                conv_q.push(Vec::new());
                conv_k.push(Vec::new());
                conv_v.push(Vec::new());
                ssm.push(Vec::new());
            } else {
                conv_q.push(vec![0f32; (cfg.d_conv - 1) * d_inner]);
                conv_k.push(vec![0f32; (cfg.d_conv - 1) * d_inner]);
                conv_v.push(vec![0f32; (cfg.d_conv - 1) * d_inner]);

                ssm.push(vec![0f32; cfg.n_head * cfg.head_dim * cfg.head_dim]);
            }
        }
        Self {
            conv_q,
            conv_k,
            conv_v,
            ssm,
            pos: 0,
            h_nextn: vec![0f32; cfg.n_embd],
            scan_inputs: (0..cfg.n_layer).map(|_| Vec::new()).collect(),
            capture_scan_inputs: false,
            batch_xns: Vec::new(),
        }
    }
}

pub fn postnorm_h() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("ZK_PRENORM_H").is_ok())
}

pub fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0f32 / (ss + eps).sqrt();
    x.iter().zip(w).map(|(a, b)| a * inv * b).collect()
}

pub fn rms_norm_now(x: &[f32], eps: f32) -> Vec<f32> {
    let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0f32 / (ss + eps).sqrt();
    x.iter().map(|a| a * inv).collect()
}

pub fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter().zip(w).zip(b).map(|((v, ww), bb)| (v - mean) * inv * ww + bb).collect()
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

#[inline(always)]
fn rowpf(ptr: *const u8) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr as *const i8, std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ptr;
    }
}

fn swiglu_clamp(g: f32, u: f32, limit: f32) -> f32 {
    if limit > 1e-6 {
        let gc = g.min(limit);
        let uc = u.clamp(-limit, limit);
        (gc / (1.0 + (-gc).exp())) * uc
    } else {
        silu(g) * u
    }
}

pub fn hc_pre(
    streams: &[Vec<f32>],
    hc_fn_out: &[f32],
    scale: &[f32],
    base: &[f32],
    hc: usize,
    eps: f32,
    sinkhorn_iters: usize,
) -> (Vec<f32>, Vec<f32>, Vec<Vec<f32>>) {
    let n_embd = streams[0].len();
    let mut pre = vec![0f32; hc];
    let mut post = vec![0f32; hc];
    for h in 0..hc {
        pre[h] = sigmoid(hc_fn_out[h] * scale[0] + base[h]) + eps;
        post[h] = sigmoid(hc_fn_out[hc + h] * scale[1] + base[hc + h]) * 2.0;
    }

    let mut comb = vec![vec![0f32; hc]; hc];
    for dst in 0..hc {
        for src in 0..hc {
            comb[dst][src] = hc_fn_out[2 * hc + dst + src * hc] * scale[2] + base[2 * hc + dst + src * hc];
        }
    }

    for src in 0..hc {
        let mut mx = f32::NEG_INFINITY;
        for dst in 0..hc {
            mx = mx.max(comb[dst][src]);
        }
        let mut sum = 0f32;
        for dst in 0..hc {
            comb[dst][src] = (comb[dst][src] - mx).exp();
            sum += comb[dst][src];
        }
        for dst in 0..hc {
            comb[dst][src] = comb[dst][src] / sum + eps;
        }
    }

    let norm_cols = |comb: &mut Vec<Vec<f32>>| {
        for dst in 0..hc {
            let mut rs = 0f32;
            for src in 0..hc {
                rs += comb[dst][src];
            }
            rs += eps;
            for src in 0..hc {
                comb[dst][src] /= rs;
            }
        }
    };
    let norm_rows = |comb: &mut Vec<Vec<f32>>| {
        for src in 0..hc {
            let mut cs = 0f32;
            for dst in 0..hc {
                cs += comb[dst][src];
            }
            cs += eps;
            for dst in 0..hc {
                comb[dst][src] /= cs;
            }
        }
    };
    norm_cols(&mut comb);
    for _ in 1..sinkhorn_iters {
        norm_rows(&mut comb);
        norm_cols(&mut comb);
    }

    let mut cur = vec![0f32; n_embd];
    for h in 0..hc {
        crate::ops::fma_scaled(&mut cur, &streams[h], pre[h]);
    }
    (cur, post, comb)
}

pub fn hc_post(sublayer_out: &[f32], streams: &[Vec<f32>], post: &[f32], comb: &[Vec<f32>], hc: usize) -> Vec<Vec<f32>> {
    let n_embd = sublayer_out.len();
    let mut out = vec![vec![0f32; n_embd]; hc];
    for dst in 0..hc {

        crate::ops::mul_scale_into(&mut out[dst], sublayer_out, post[dst]);
        for src in 0..hc {
            crate::ops::fma_scaled(&mut out[dst], &streams[src], comb[dst][src]);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub static PROF_NS: [std::sync::atomic::AtomicU64; 16] = [
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
];
pub const PROF_NAMES: [&str; 16] = ["embed", "hc_attn", "kda", "dsa", "hc_ffn", "dense_ffn", "moe_ffn", "output_head", "hc_post", "rest", "", "", "", "", "", ""];

pub static PROF_DETAIL_NS: [std::sync::atomic::AtomicU64; 16] = [
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
];
pub const PROF_DETAIL_NAMES: [&str; 16] = [
    "hc_mm", "kda_mm", "kda_scan", "kda_serial",
    "dsa_mm", "dsa_core", "dense_mm", "dense_hidden",
    "moe_router", "moe_expert_mm", "moe_hidden", "moe_shared_mm",
    "act_quant", "", "", "",
];

macro_rules! prof {
    ($slot:expr, $e:expr) => {{
        let __t = std::time::Instant::now();
        let __r = $e;
        crate::glm::PROF_NS[$slot].fetch_add(__t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        __r
    }};
}
pub(crate) use prof;

macro_rules! prof_detail {
    ($slot:expr, $e:expr) => {{
        let __t = std::time::Instant::now();
        let __r = $e;
        crate::glm::PROF_DETAIL_NS[$slot].fetch_add(__t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        __r
    }};
}
pub(crate) use prof_detail;

pub fn prof_reset() {
    use std::sync::atomic::Ordering;
    for v in PROF_NS.iter().chain(PROF_DETAIL_NS.iter()) {
        v.store(0, Ordering::Relaxed);
    }
}

pub fn prof_report() {
    use std::sync::atomic::Ordering;
    let ms = |v: &std::sync::atomic::AtomicU64| v.load(Ordering::Relaxed) as f64 / 1e6;
    let total: u64 = PROF_NS[..10].iter().map(|a| a.load(Ordering::Relaxed)).sum();
    eprintln!("ZK_PROF top-level (nested detail below is not additive):");
    for (i, nm) in PROF_NAMES.iter().enumerate().take(10) {
        let v = ms(&PROF_NS[i]);
        if v == 0.0 { continue; }
        eprintln!("  {:12} {:9.1}ms ({:4.1}%)", nm, v, v / (total as f64 / 1e6).max(1e-9) * 100.0);
    }
    eprintln!("ZK_PROF detail:");
    for (i, nm) in PROF_DETAIL_NAMES.iter().enumerate() {
        if nm.is_empty() { continue; }
        let v = ms(&PROF_DETAIL_NS[i]);
        if v != 0.0 {
            eprintln!("  {:15} {:9.1}ms", nm, v);
        }
    }
}

pub fn kda_step(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    n_head: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    kda_step_range(state, q, k, v, g, beta, n_head, head_dim, out, 0, n_head)
}

#[allow(clippy::too_many_arguments)]
pub fn kda_step_range(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    n_head: usize,
    head_dim: usize,
    out: &mut [f32],
    h0: usize,
    h1: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && head_dim % 16 == 0 && head_dim <= 256 {
        unsafe {
            kda_step_avx2_range(state, q, k, v, g, beta, n_head, head_dim, out, h0, h1);
        }
        return;
    }
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    for h in h0..h1 {
        let s = &mut state[h * head_dim * head_dim..(h + 1) * head_dim * head_dim];
        let qv = &q[h * head_dim..(h + 1) * head_dim];
        let kv = &k[h * head_dim..(h + 1) * head_dim];
        let vv = &v[h * head_dim..(h + 1) * head_dim];
        let gv = &g[h * head_dim..(h + 1) * head_dim];
        let b = beta[h];

        for i in 0..head_dim {
            let d = gv[i].exp();
            if d != 1.0 {
                for j in 0..head_dim {
                    s[j * head_dim + i] *= d;
                }
            }
        }

        let mut err = vec![0f32; head_dim];
        for j in 0..head_dim {
            let row = &s[j * head_dim..(j + 1) * head_dim];
            let mut sum = 0f32;
            for i in 0..head_dim {
                sum += row[i] * kv[i];
            }
            err[j] = (vv[j] - sum) * b;
        }
        for j in 0..head_dim {
            let e = err[j];
            if e != 0.0 {
                let row = &mut s[j * head_dim..(j + 1) * head_dim];
                for i in 0..head_dim {
                    row[i] += e * kv[i];
                }
            }
        }

        let o = &mut out[h * head_dim..(h + 1) * head_dim];
        for j in 0..head_dim {
            let row = &s[j * head_dim..(j + 1) * head_dim];
            let mut sum = 0f32;
            for i in 0..head_dim {
                sum += row[i] * qv[i];
            }
            o[j] = sum * scale;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn kda_step_threaded(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    n_head: usize,
    head_dim: usize,
    out: &mut [f32],
    threads: usize,
) {
    if threads <= 1 || n_head < 4 {
        kda_step(state, q, k, v, g, beta, n_head, head_dim, out);
        return;
    }
    let hd = head_dim;
    let per_state = hd * hd;
    let per_io = hd;

    let state_ptr = state.as_mut_ptr() as usize;
    let out_ptr = out.as_mut_ptr() as usize;
    let (q, k, v, g, beta) = (q, k, v, g, beta);
    crate::pool::parallel_for(n_head, (per_state * 4 * 2) / 4, move |h0, h1| {

        let full_state = unsafe {
            std::slice::from_raw_parts_mut(state_ptr as *mut f32, n_head * per_state)
        };
        let full_out = unsafe {
            std::slice::from_raw_parts_mut(out_ptr as *mut f32, n_head * per_io)
        };
        kda_step_range(full_state, q, k, v, g, beta, n_head, hd, full_out, h0, h1);
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn kda_step_avx2_range(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    n_head: usize,
    head_dim: usize,
    out: &mut [f32],
    h0: usize,
    h1: usize,
) {
    use std::arch::x86_64::*;
    let _ = n_head;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let hd = head_dim;
    for h in h0..h1 {
        let s = state[h * hd * hd..(h + 1) * hd * hd].as_mut_ptr();
        let qv = q[h * hd..(h + 1) * hd].as_ptr();
        let kv = k[h * hd..(h + 1) * hd].as_ptr();
        let vv = v[h * hd..(h + 1) * hd].as_ptr();
        let gv = &g[h * hd..(h + 1) * hd];
        let b = *beta.get(h).unwrap_or(&0.0);

        let mut decay = [0f32; 256];
        for i in 0..hd {
            decay[i] = gv[i].exp();
        }

        let mut err = [0f32; 256];
        for j in 0..hd {
            let row = s.add(j * hd);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = acc0;
            let mut i = 0usize;
            while i + 16 <= hd {
                let d0 = _mm256_loadu_ps(decay.as_ptr().add(i));
                let d1 = _mm256_loadu_ps(decay.as_ptr().add(i + 8));
                let r0 = _mm256_mul_ps(_mm256_loadu_ps(row.add(i)), d0);
                let r1 = _mm256_mul_ps(_mm256_loadu_ps(row.add(i + 8)), d1);
                _mm256_storeu_ps(row.add(i), r0);
                _mm256_storeu_ps(row.add(i + 8), r1);
                acc0 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(kv.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(r1, _mm256_loadu_ps(kv.add(i + 8)), acc1);
                i += 16;
            }
            while i < hd {

                let rn = *row.add(i) * decay[i];
                *row.add(i) = rn;
                let mut tmp = [0f32; 8];
                _mm256_storeu_ps(tmp.as_mut_ptr(), acc0);
                acc0 = _mm256_set1_ps(tmp.iter().sum::<f32>() + rn * *kv.add(i));
                i += 1;
            }
            let acc = _mm256_add_ps(acc0, acc1);
            let mut tmp = [0f32; 8];
            _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
            let dot: f32 = tmp.iter().sum();
            err[j] = (*vv.add(j) - dot) * b;
        }

        let op = out[h * hd..(h + 1) * hd].as_mut_ptr();
        for j in 0..hd {
            let row = s.add(j * hd);
            let e = _mm256_set1_ps(err[j]);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = acc0;
            let mut i = 0usize;
            while i + 16 <= hd {
                let r0 = _mm256_fmadd_ps(e, _mm256_loadu_ps(kv.add(i)), _mm256_loadu_ps(row.add(i)));
                let r1 = _mm256_fmadd_ps(e, _mm256_loadu_ps(kv.add(i + 8)), _mm256_loadu_ps(row.add(i + 8)));
                _mm256_storeu_ps(row.add(i), r0);
                _mm256_storeu_ps(row.add(i + 8), r1);
                acc0 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(qv.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(r1, _mm256_loadu_ps(qv.add(i + 8)), acc1);
                i += 16;
            }
            let acc = _mm256_add_ps(acc0, acc1);
            let mut tmp = [0f32; 8];
            _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
            let dot: f32 = tmp.iter().sum();
            *op.add(j) = dot * scale;
        }
    }
}

pub fn conv1d_step(state: &mut [f32], x: &[f32], weight: &[f32], d_conv: usize) -> Vec<f32> {
    let d_inner = x.len();
    let n_hist = d_conv - 1;

    let mut out = vec![0f32; d_inner];
    for c in 0..d_inner {
        let mut acc = weight[c * d_conv + (d_conv - 1)] * x[c];
        for t in 0..n_hist {
            acc += weight[c * d_conv + t] * state[c * n_hist + t];
        }
        out[c] = silu(acc);
    }

    for c in 0..d_inner {
        for t in 0..n_hist - 1 {
            state[c * n_hist + t] = state[c * n_hist + t + 1];
        }
        state[c * n_hist + n_hist - 1] = x[c];
    }
    out
}

pub fn l2_norm_head(x: &mut [f32], head_dim: usize, eps: f32) {
    for h in 0..x.len() / head_dim {
        let v = &mut x[h * head_dim..(h + 1) * head_dim];
        let ss: f32 = v.iter().map(|a| a * a).sum();
        let inv = 1.0 / (ss + eps).sqrt();
        for a in v.iter_mut() {
            *a *= inv;
        }
    }
}

pub fn type_supported(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Iq2Xxs
            | GgmlType::Iq3Xxs
            | GgmlType::Iq2S
            | GgmlType::Iq3S
            | GgmlType::Q5K
            | GgmlType::Iq4Nl
            | GgmlType::Q8_0
            | GgmlType::Q6K
            | GgmlType::Q4K
            | GgmlType::F32
            | GgmlType::F16
            | GgmlType::Bf16
    )
}

use crate::model::matvec_rows_pub;
use zirkon_gguf::TensorInfo;

pub struct Glm<'a> {
    pub store: &'a WeightStore,
    pub cfg: GlmConfig,
}

pub struct DsaCache {
    pub latents: Vec<Vec<f32>>,

    pub ik: Vec<Vec<f32>>,
    pub ig: Vec<Vec<f32>>,
    pub pooled: Vec<Vec<f32>>,
}

impl DsaCache {
    pub fn new() -> Self {
        DsaCache { latents: Vec::new(), ik: Vec::new(), ig: Vec::new(), pooled: Vec::new() }
    }
}

struct DsaBatchPrep {
    q_full: Vec<f32>,
    kvl: Vec<f32>,
    iq: Vec<f32>,
    ik: Vec<f32>,
    ig: Vec<f32>,
    w: Vec<f32>,
}

static CFG_NLAYER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
fn self_cfg_nlayer() -> usize {
    CFG_NLAYER.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(target_os = "linux"))]
fn mmap_file_ro(_path: &str) -> Option<&'static [u8]> {
    None
}

#[cfg(target_os = "linux")]
fn mmap_file_ro(path: &str) -> Option<&'static [u8]> {
    use std::os::unix::io::AsRawFd;
    let f = std::fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len() as usize;
    if len == 0 {
        return None;
    }
    let pop = if std::env::var("ZK_NO_POPULATE").is_err() {
        libc::MAP_POPULATE
    } else {
        0
    };
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_SHARED | pop,
            f.as_raw_fd(),
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return None;
    }
    unsafe {
        libc::madvise(p, len, libc::MADV_HUGEPAGE);
    }
    Some(unsafe { std::slice::from_raw_parts(p as *const u8, len) })
}

#[cfg(not(target_os = "linux"))]
fn mmap_file_ro_huge(_path: &str) -> Option<&'static [u8]> {
    None
}

#[cfg(target_os = "linux")]
fn mmap_file_ro_huge(path: &str) -> Option<&'static [u8]> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len() as usize;
    if len == 0 {
        return None;
    }
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return None;
    }
    unsafe {
        libc::madvise(p, len, libc::MADV_HUGEPAGE);
    }
    let slice = unsafe { std::slice::from_raw_parts_mut(p as *mut u8, len) };
    let mut off = 0usize;
    while off < len {
        match f.read(&mut slice[off..]) {
            Ok(0) => break,
            Ok(n) => off += n,
            Err(_) => return None,
        }
    }
    Some(unsafe { std::slice::from_raw_parts(p as *const u8, len) })
}

impl<'a> Glm<'a> {
    pub fn new(store: &'a WeightStore) -> Self {
        let cfg = GlmConfig::from_store(store);
        Self { store, cfg }
    }

    pub fn tinfo_pub(&self, name: &str) -> &TensorInfo {
        self.tinfo(name)
    }

    pub fn mm_batch_pub(&self, name: &str, xs: &[&[f32]], rows: usize, cols: usize) -> Vec<Vec<f32>> {
        self.mm_batch(name, xs, rows, cols)
    }

    fn tinfo(&self, name: &str) -> &TensorInfo {
        self.store.get(name).unwrap_or_else(|| panic!("missing tensor {name}"))
    }

    fn mm(&self, name: &str, x: &[f32], rows: usize, cols: usize, threads: usize) -> Vec<f32> {
        let t = self.tinfo(name);
        let raw = self.store.raw(t).unwrap();
        let mut out = vec![0f32; rows];
        matvec_rows_pub(raw, t.ty, rows, cols, x, &mut out, threads);
        out
    }

    fn f32w(&self, name: &str) -> Vec<f32> {
        let t = self.tinfo(name);
        let raw = self.store.raw(t).unwrap();
        assert!(t.ty == GgmlType::F32, "f32w {name}: type {:?}", t.ty);
        unsafe {
            std::slice::from_raw_parts(raw.as_ptr() as *const f32, raw.len() / 4).to_vec()
        }
    }

    fn embed(&self, tok: u32) -> Vec<f32> {
        let t = self.tinfo("token_embd.weight");
        let raw = self.store.raw(t).unwrap();
        let n_embd = self.cfg.n_embd;
        let (bs, ts) = t.ty.block_shape().unwrap();
        let row_bytes = n_embd / bs * ts;
        let row = &raw[tok as usize * row_bytes..(tok as usize + 1) * row_bytes];
        let mut x = vec![0f32; n_embd];
        crate::dequant::dequant_row(t.ty, row, &mut x);
        x
    }

    pub fn step(
        &self,
        tok: u32,
        state: &mut GlmState,
        dsa: &mut [DsaCache],
        streams: &mut [Vec<f32>],
        threads: usize,
    ) -> Vec<f32> {
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;

        let x = prof!(0, self.embed(tok));
        dump_vec(&format!("step{}_embed", state.pos), &x);
        for s in streams.iter_mut() {
            *s = x.clone();
        }

        for il in 0..cfg.n_layer {

            let (cur, post, comb) = prof!(1, self.hc_mix(streams, il, "attn", threads));
            let attn_norm = self.f32w(&format!("blk.{il}.attn_norm.weight"));
            let xin = rms_norm(&cur, &attn_norm, cfg.rms_eps);
            let attn_out = if cfg.is_dsa(il) {
                prof!(3, self.dsa_step(&xin, il, dsa, threads))
            } else {
                prof!(2, self.kda_step_layer(&xin, il, state, threads))
            };
            let ns = hc_post(&attn_out, streams, &post, &comb, cfg.hc);
            for (d, v) in streams.iter_mut().zip(ns) { *d = v; }

            let (cur, post, comb) = prof!(4, self.hc_mix(streams, il, "ffn", threads));
            let ffn_norm = self.f32w(&format!("blk.{il}.ffn_norm.weight"));
            let xin = rms_norm(&cur, &ffn_norm, cfg.rms_eps);
            let ffn_out = if il < cfg.n_dense_lead {
                prof!(5, self.dense_ffn(&xin, il, threads))
            } else {
                prof!(6, self.moe_ffn(&xin, il, threads))
            };
            let ns = hc_post(&ffn_out, streams, &post, &comb, cfg.hc);
            for (d, v) in streams.iter_mut().zip(ns) { *d = v; }
        }

        let mut x = vec![0f32; n_embd];
        for s in streams.iter() {
            for i in 0..n_embd {
                x[i] += s[i];
            }
        }
        for v in x.iter_mut() {
            *v /= cfg.hc as f32;
        }
        dump_vec(&format!("step{}_final_hidden", state.pos), &x);
        let onorm = self.f32w("output_norm.weight");
        let xn = rms_norm(&x, &onorm, cfg.rms_eps);
        dump_vec(&format!("step{}_normed", state.pos), &xn);
        let logits = prof!(7, self.mm("output.weight", &xn, cfg.vocab, n_embd, threads));
        state.h_nextn = if postnorm_h() { xn.clone() } else { x };
        state.pos += 1;
        logits
    }

    fn hc_mix(&self, streams: &[Vec<f32>], il: usize, kind: &str, threads: usize) -> (Vec<f32>, Vec<f32>, Vec<Vec<f32>>) {
        let cfg = &self.cfg;
        let flat: Vec<f32> = streams.iter().flatten().copied().collect();
        let flatn = rms_norm_now(&flat, cfg.rms_eps);
        let mixes = self.mm(&format!("blk.{il}.hc_{kind}_fn.weight"), &flatn, cfg.hc_mix_dim, cfg.hc * cfg.n_embd, threads);
        let scale = self.f32w(&format!("blk.{il}.hc_{kind}_scale.weight"));
        let base = self.f32w(&format!("blk.{il}.hc_{kind}_base.weight"));
        hc_pre(streams, &mixes, &scale, &base, cfg.hc, cfg.hc_eps, cfg.sinkhorn_iters)
    }

    fn hc_mix_batch(&self, streams_k: &[Vec<Vec<f32>>], il: usize, kind: &str) -> Vec<(Vec<f32>, Vec<f32>, Vec<Vec<f32>>)> {
        let cfg = &self.cfg;
        let flatns: Vec<Vec<f32>> = streams_k
            .iter()
            .map(|streams| {
                let flat: Vec<f32> = streams.iter().flatten().copied().collect();
                rms_norm_now(&flat, cfg.rms_eps)
            })
            .collect();
        let xrefs: Vec<&[f32]> = flatns.iter().map(|v| &v[..]).collect();
        let mixes_b = prof_detail!(0, self.mm_batch(&format!("blk.{il}.hc_{kind}_fn.weight"), &xrefs, cfg.hc_mix_dim, cfg.hc * cfg.n_embd));
        let scale = self.f32w(&format!("blk.{il}.hc_{kind}_scale.weight"));
        let base = self.f32w(&format!("blk.{il}.hc_{kind}_base.weight"));
        streams_k
            .iter()
            .zip(mixes_b.iter())
            .map(|(streams, mixes)| hc_pre(streams, mixes, &scale, &base, cfg.hc, cfg.hc_eps, cfg.sinkhorn_iters))
            .collect()
    }

    fn dense_ffn(&self, x: &[f32], il: usize, threads: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let gate = self.mm(&format!("blk.{il}.ffn_gate.weight"), x, cfg.dense_ff, cfg.n_embd, threads);
        let up = self.mm(&format!("blk.{il}.ffn_up.weight"), x, cfg.dense_ff, cfg.n_embd, threads);

        let lim = cfg.clamp_shexp.get(il).copied().unwrap_or(0.0);
        let mut hidden = vec![0f32; cfg.dense_ff];
        for i in 0..cfg.dense_ff {
            hidden[i] = swiglu_clamp(gate[i], up[i], lim);
        }
        self.mm(&format!("blk.{il}.ffn_down.weight"), &hidden, cfg.n_embd, cfg.dense_ff, threads)
    }

    pub fn topk_override(default: usize) -> usize {
    static VAL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let v = *VAL.get_or_init(|| {
        std::env::var("ZK_TOPK").ok().and_then(|v| v.parse().ok()).unwrap_or(default).max(1)
    });
    v.min(default).max(1)
}

fn moe_ffn(&self, x: &[f32], il: usize, threads: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let logits = self.mm(&format!("blk.{il}.ffn_gate_inp.weight"), x, cfg.n_expert, cfg.n_embd, threads);
        let bias = self.f32w(&format!("blk.{il}.exp_probs_b.bias"));
        let probs: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
        let mut sel: Vec<usize> = (0..cfg.n_expert).collect();
        sel.sort_by(|&a, &b| (probs[b] + bias[b]).partial_cmp(&(probs[a] + bias[a])).unwrap());
        let topk = &sel[..Self::topk_override(cfg.n_expert_used)];
        let wsum: f32 = topk.iter().map(|&e| probs[e]).sum();
        let weights: Vec<f32> = topk.iter().map(|&e| probs[e] / wsum * cfg.expert_scale).collect();

        let n_ff = cfg.expert_ff;
        let mut out = vec![0f32; cfg.n_embd];

        let k_act = topk.len();
        let gate_nm = format!("blk.{il}.ffn_gate_exps.weight");
        let up_nm = format!("blk.{il}.ffn_up_exps.weight");
        let down_nm = format!("blk.{il}.ffn_down_exps.weight");
        let lim = cfg.clamp_exp.get(il).copied().unwrap_or(0.0);
        let mut partials = vec![0f32; k_act * cfg.n_embd];
        let use_wide = k_act > 1 && threads > 1 && std::env::var("ZK_NO_EXPERT_PAR").is_err();
        if use_wide {
            let __wp = std::env::var("ZK_WIDE_PROF").is_ok();
            let __t0 = std::time::Instant::now();

            let mut hidden = vec![0f32; k_act * n_ff];
            let hptr = hidden.as_mut_ptr() as usize;

            let nchunk1 = ((threads * 3) / k_act).max(1).min(8);
            let rows_per1 = (n_ff + nchunk1 - 1) / nchunk1;
            let items1 = k_act * nchunk1;

            let mut y8x = vec![0u8; cfg.n_embd / 256 * 292];
            crate::simd::quantize_q8_k(x, &mut y8x);
            let y8x_ref = &y8x;
            crate::pool::parallel_for(items1, rows_per1 * 2048, move |s0, s1| {
                for item in s0..s1 {
                    let slot = item / nchunk1;
                    let ch = item % nchunk1;
                    let r0 = ch * rows_per1;
                    let r1 = (r0 + rows_per1).min(n_ff);
                    if r0 >= n_ff {
                        continue;
                    }
                    let e = topk[slot];
                    let hid = unsafe {
                        std::slice::from_raw_parts_mut((hptr as *mut f32).add(slot * n_ff), n_ff)
                    };
                    self.expert_gate_up_rows(&gate_nm, &up_nm, e, y8x_ref, x, r0, r1, hid, lim);
                }
            });
            if __wp { eprintln!("wideprof il{il} phase1: {:?}", __t0.elapsed()); }
            let __t1 = std::time::Instant::now();

            let mut y8h = vec![0u8; k_act * (n_ff / 256 * 292)];
            {
                let hqp = y8h.as_mut_ptr() as usize;
                crate::pool::parallel_for(k_act, n_ff / 256 * 292, |s0, s1| {
                    for slot in s0..s1 {
                        let src = &hidden[slot * n_ff..(slot + 1) * n_ff];
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut((hqp as *mut u8).add(slot * (n_ff / 256 * 292)), n_ff / 256 * 292)
                        };
                        crate::simd::quantize_q8_k(src, dst);
                    }
                });
            }

            let nchunk2 = ((threads * 3) / k_act).max(1).min(8);
            let rows_per2 = (cfg.n_embd + nchunk2 - 1) / nchunk2;
            let items2 = k_act * nchunk2;
            let pptr = partials.as_mut_ptr() as usize;
            crate::pool::parallel_for(items2, rows_per2 * 1024, move |s0, s1| {
                for item in s0..s1 {
                    let slot = item / nchunk2;
                    let ch = item % nchunk2;
                    let r0 = ch * rows_per2;
                    let r1 = (r0 + rows_per2).min(cfg.n_embd);
                    if r0 >= cfg.n_embd {
                        continue;
                    }
                    let e = topk[slot];
                    let w = weights[slot];
                    let y8h_slot = &y8h[slot * (n_ff / 256 * 292)..(slot + 1) * (n_ff / 256 * 292)];
                    let pbuf = unsafe {
                        std::slice::from_raw_parts_mut((pptr as *mut f32).add(slot * cfg.n_embd), cfg.n_embd)
                    };
                    let hf32_slot = &hidden[slot * n_ff..(slot + 1) * n_ff];
                    self.expert_down_rows(&down_nm, e, y8h_slot, hf32_slot, r0, r1, w, pbuf);
                }
            });
            if __wp { eprintln!("wideprof il{il} hquant: {:?}", __t1.elapsed()); }
            let __t2 = std::time::Instant::now();
            for slot in 0..k_act {
                for i in 0..cfg.n_embd {
                    out[i] += partials[slot * cfg.n_embd + i];
                }
            }
            if __wp { eprintln!("wideprof il{il} phase2+red: {:?}", __t2.elapsed()); }
        } else {
            for (rank, &e) in topk.iter().enumerate() {
                let gate = self.mm_expert(&gate_nm, e, x, n_ff, cfg.n_embd, threads);
                let up = self.mm_expert(&up_nm, e, x, n_ff, cfg.n_embd, threads);
                let mut hidden = vec![0f32; n_ff];
                for i in 0..n_ff {
                    hidden[i] = swiglu_clamp(gate[i], up[i], lim);
                }
                let down = self.mm_expert(&down_nm, e, &hidden, cfg.n_embd, n_ff, threads);
                let w = weights[rank];
                crate::obs::moe_obs_record(il, e, w, &down);
                for i in 0..cfg.n_embd {
                    out[i] += w * down[i];
                }
            }
        }

        let sg = self.mm(&format!("blk.{il}.ffn_gate_shexp.weight"), x, n_ff, cfg.n_embd, threads);
        let su = self.mm(&format!("blk.{il}.ffn_up_shexp.weight"), x, n_ff, cfg.n_embd, threads);
        let slim = cfg.clamp_shexp.get(il).copied().unwrap_or(0.0);
        let mut sh = vec![0f32; n_ff];
        for i in 0..n_ff {
            sh[i] = swiglu_clamp(sg[i], su[i], slim);
        }
        let sd = self.mm(&format!("blk.{il}.ffn_down_shexp.weight"), &sh, cfg.n_embd, n_ff, threads);
        for i in 0..cfg.n_embd {
            out[i] += sd[i];
        }
        out
    }

    fn mm_expert(&self, name: &str, e: usize, x: &[f32], rows: usize, cols: usize, threads: usize) -> Vec<f32> {
        let t = self.tinfo(name);
        let raw = self.store.raw(t).unwrap();
        let (bs, ts) = t.ty.block_shape().unwrap();
        let per = rows * (cols / bs * ts);
        let eraw = &raw[e * per..(e + 1) * per];
        let mut out = vec![0f32; rows];
        matvec_rows_pub(eraw, t.ty, rows, cols, x, &mut out, threads);
        out
    }

    fn mm_expert_serial(&self, name: &str, e: usize, x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let t = self.tinfo(name);
        let raw = self.store.raw(t).unwrap();
        let (bs, ts) = t.ty.block_shape().unwrap();
        let per = rows * (cols / bs * ts);
        let eraw = &raw[e * per..(e + 1) * per];
        let mut out = vec![0f32; rows];
        crate::model::matvec_rows_q8k_serial(eraw, t.ty, rows, cols, x, &mut out);
        out
    }

    fn dot_row_safe(&self, ty: zirkon_gguf::GgmlType, row_raw: &[u8], cols: usize, y8: &[u8], xf32: &[f32]) -> f32 {
        use zirkon_gguf::GgmlType as T;
        let fast = matches!(ty, T::Iq3Xxs | T::Iq2S | T::Iq3S | T::Q5K | T::Iq2Xxs | T::Q4K | T::Q6K | T::Iq4Xs | T::Q2K);
        if fast {
            return crate::simd::matvec_row_fast(ty, row_raw, cols, y8);
        }
        let mut scratch = vec![0f32; cols];
        crate::dequant::dequant_row(ty, row_raw, &mut scratch);
        scratch.iter().zip(xf32.iter()).map(|(a, b)| a * b).sum::<f32>()
    }

    #[allow(clippy::too_many_arguments)]
    fn expert_gate_up_rows(
        &self,
        gate_nm: &str,
        up_nm: &str,
        e: usize,
        y8x: &[u8],
        _x: &[f32],
        r0: usize,
        r1: usize,
        hid: &mut [f32],
        lim: f32,
    ) {
        let gt = self.tinfo(gate_nm);
        let ut = self.tinfo(up_nm);
        let graw_full = self.store.raw(gt).unwrap();
        let uraw_full = self.store.raw(ut).unwrap();
        let n_ff = hid.len();
        let cols = gt.dims[0] as usize;
        let (bs, ts) = gt.ty.block_shape().unwrap();
        let row_bytes = cols / bs * ts;
        let per = n_ff * row_bytes;
        let graw = &graw_full[e * per..(e + 1) * per];
        let uraw = &uraw_full[e * per..(e + 1) * per];
        for r in r0..r1 {
            let gr = &graw[r * row_bytes..(r + 1) * row_bytes];
            let ur = &uraw[r * row_bytes..(r + 1) * row_bytes];
            let g = self.dot_row_safe(gt.ty, gr, cols, y8x, _x);
            let u = self.dot_row_safe(ut.ty, ur, cols, y8x, _x);
            hid[r] = swiglu_clamp(g, u, lim);
        }
    }

    fn expert_down_rows(
        &self,
        down_nm: &str,
        e: usize,
        y8h: &[u8],
        xf32: &[f32],
        r0: usize,
        r1: usize,
        w: f32,
        pbuf: &mut [f32],
    ) {
        let dt = self.tinfo(down_nm);
        let draw_full = self.store.raw(dt).unwrap();
        let rows_total = dt.dims[1] as usize;
        let cols = dt.dims[0] as usize;
        let (bs, ts) = dt.ty.block_shape().unwrap();
        let row_bytes = cols / bs * ts;
        let per = rows_total * row_bytes;
        let draw = &draw_full[e * per..(e + 1) * per];
        for r in r0..r1 {
            let dr = &draw[r * row_bytes..(r + 1) * row_bytes];
            let d = self.dot_row_safe(dt.ty, dr, cols, y8h, xf32);
            pbuf[r] = w * d;
        }
    }

    fn mm_head(&self, name: &str, h: usize, x: &[f32], rows: usize, cols: usize, threads: usize) -> Vec<f32> {
        let t = self.tinfo(name);
        let raw = self.store.raw(t).unwrap();
        let (bs, ts) = t.ty.block_shape().unwrap();
        let per = rows * (cols / bs * ts);
        let hraw = &raw[h * per..(h + 1) * per];
        let mut out = vec![0f32; rows];
        matvec_rows_pub(hraw, t.ty, rows, cols, x, &mut out, threads);
        out
    }

    fn kda_step_layer(&self, x: &[f32], il: usize, state: &mut GlmState, threads: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let d_inner = cfg.d_inner();
        let hd = cfg.head_dim;
        let nh = cfg.n_head;

        let q_proj = self.mm(&format!("blk.{il}.attn_q.weight"), x, d_inner, cfg.n_embd, threads);
        let k_proj = self.mm(&format!("blk.{il}.attn_k.weight"), x, d_inner, cfg.n_embd, threads);
        let v_proj = self.mm(&format!("blk.{il}.attn_v.weight"), x, d_inner, cfg.n_embd, threads);

        let cw_q = self.f32w(&format!("blk.{il}.ssm_conv1d_q.weight"));
        let cw_k = self.f32w(&format!("blk.{il}.ssm_conv1d_k.weight"));
        let cw_v = self.f32w(&format!("blk.{il}.ssm_conv1d_v.weight"));
        let mut q = conv1d_step(&mut state.conv_q[il], &q_proj, &cw_q, cfg.d_conv);
        let mut k = conv1d_step(&mut state.conv_k[il], &k_proj, &cw_k, cfg.d_conv);
        let v = conv1d_step(&mut state.conv_v[il], &v_proj, &cw_v, cfg.d_conv);
        cbd("kda_q_conv", il, &q);
        cbd("kda_k_conv", il, &k);
        cbd("kda_v_conv", il, &v);

        let fa = self.mm(&format!("blk.{il}.ssm_f_a.weight"), x, hd, cfg.n_embd, threads);
        let mut g1 = self.mm(&format!("blk.{il}.ssm_f_b.weight"), &fa, d_inner, hd, threads);
        let dtb = self.f32w(&format!("blk.{il}.ssm_dt.bias"));
        let ssm_a = self.f32w(&format!("blk.{il}.ssm_a"));
        for i in 0..d_inner {
            g1[i] += dtb[i];
        }
        for h in 0..nh {
            let a = ssm_a[h];
            for i in 0..hd {
                let idx = h * hd + i;
                g1[idx] = sigmoid(-(g1[idx] * a)) * cfg.gate_lower_bound;
            }
        }

        let mut beta = self.mm(&format!("blk.{il}.ssm_beta.weight"), x, nh, cfg.n_embd, threads);
        for b in beta.iter_mut() {
            *b = sigmoid(*b);
        }

        cbd("kda_g1", il, &g1);
        cbd("kda_beta", il, &beta);
        l2_norm_head(&mut q, hd, 1e-6);
        l2_norm_head(&mut k, hd, 1e-6);

        let mut scan_out = vec![0f32; d_inner];
        kda_step_threaded(&mut state.ssm[il], &q, &k, &v, &g1, &beta, nh, hd, &mut scan_out, threads);
        cbd("kda_scan_out", il, &scan_out);

        let ga = self.mm(&format!("blk.{il}.ssm_g_a.weight"), x, hd, cfg.n_embd, threads);
        let g2 = self.mm(&format!("blk.{il}.ssm_g_b.weight"), &ga, d_inner, hd, threads);
        let onorm = self.f32w(&format!("blk.{il}.ssm_norm.weight"));
        let mut gated = vec![0f32; d_inner];
        for h in 0..nh {
            let seg = &scan_out[h * hd..(h + 1) * hd];
            let n = rms_norm(seg, &onorm, cfg.rms_eps);
            for i in 0..hd {
                let idx = h * hd + i;
                gated[idx] = n[i] * sigmoid(g2[idx]);
            }
        }

        self.mm(&format!("blk.{il}.attn_output.weight"), &gated, cfg.n_embd, d_inner, threads)
    }

    fn dsa_prepare_batch(&self, xs: &[Vec<f32>], il: usize) -> Vec<DsaBatchPrep> {
        let cfg = &self.cfg;
        let xrefs: Vec<&[f32]> = xs.iter().map(|v| &v[..]).collect();

        let idx_d = cfg.idx_dim;
        let idx_h = cfg.idx_head;
        let fused_a = prof_detail!(4, self.mm_batch_fused(&[
            (&format!("blk.{il}.attn_q_a.weight"), cfg.q_lora),
            (&format!("blk.{il}.attn_kv_a_mqa.weight"), cfg.kv_lora),
            (&format!("blk.{il}.indexer.attn_k.weight"), idx_d),
            (&format!("blk.{il}.indexer_compressor_gate.weight"), idx_d),
            (&format!("blk.{il}.indexer.proj.weight"), idx_h),
        ], &xrefs, cfg.n_embd));
        let mut ai = fused_a.into_iter();
        let qas = ai.next().unwrap();
        let kvs = ai.next().unwrap();
        let ikraws = ai.next().unwrap();
        let igs = ai.next().unwrap();
        let mut ws = ai.next().unwrap();
        let qa_norm = self.f32w(&format!("blk.{il}.attn_q_a_norm.weight"));
        let qrs: Vec<Vec<f32>> = qas.iter().map(|qa| rms_norm(qa, &qa_norm, cfg.rms_eps)).collect();
        let qrrefs: Vec<&[f32]> = qrs.iter().map(|v| &v[..]).collect();
        let kv_norm = self.f32w(&format!("blk.{il}.attn_kv_a_norm.weight"));
        let kvls: Vec<Vec<f32>> = kvs.iter().map(|kv| rms_norm(kv, &kv_norm, cfg.rms_eps)).collect();
        let fused_b = prof_detail!(4, self.mm_batch_fused(&[
            (&format!("blk.{il}.attn_q_b.weight"), cfg.mla_head * cfg.qk_dim),
            (&format!("blk.{il}.indexer.attn_q_b.weight"), idx_d * idx_h),
        ], &qrrefs, cfg.q_lora));
        let mut bi = fused_b.into_iter();
        let qfulls = bi.next().unwrap();
        let iqs = bi.next().unwrap();
        let kn_w = self.f32w(&format!("blk.{il}.indexer.k_norm.weight"));
        let kn_b = self.f32w(&format!("blk.{il}.indexer.k_norm.bias"));
        let iks: Vec<Vec<f32>> = ikraws.iter().map(|v| layer_norm(v, &kn_w, &kn_b, cfg.norm_eps)).collect();
        let wscale = 1.0 / ((idx_d * idx_h) as f32).sqrt();
        for w in ws.iter_mut().flat_map(|v| v.iter_mut()) {
            *w *= wscale;
        }

        (0..xs.len())
            .map(|i| DsaBatchPrep {
                q_full: qfulls[i].clone(),
                kvl: kvls[i].clone(),
                iq: iqs[i].clone(),
                ik: iks[i].clone(),
                ig: igs[i].clone(),
                w: ws[i].clone(),
            })
            .collect()
    }

    fn dsa_append(&self, il: usize, cache: &mut DsaCache, prep: &DsaBatchPrep) {
        let cfg = &self.cfg;
        cache.latents.push(prep.kvl.clone());
        cache.ik.push(prep.ik.clone());
        cache.ig.push(prep.ig.clone());
        let pos = cache.ik.len() - 1;
        let kpool = cfg.kpool;
        if (pos + 1) % kpool == 0 {
            let idx_d = cfg.idx_dim;
            let ape = self.f32w(&format!("blk.{il}.indexer_compressor_ape.weight"));
            let mut pooled = vec![0f32; idx_d];
            for c in 0..idx_d {
                let mut lg = [0f32; 8];
                for t in 0..kpool {
                    lg[t] = cache.ig[pos + 1 - kpool + t][c] + ape[c + t * idx_d];
                }
                let mx = lg[..kpool].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                for t in 0..kpool {
                    lg[t] = (lg[t] - mx).exp();
                    sum += lg[t];
                }
                for t in 0..kpool {
                    pooled[c] += (lg[t] / sum) * cache.ik[pos + 1 - kpool + t][c];
                }
            }
            cache.pooled.push(pooled);
        }
    }

    fn dsa_core_one(&self, prep: &DsaBatchPrep, qabs: &[Vec<f32>], cache: &DsaCache, end_len: usize) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let nh = cfg.mla_head;
        let latent = cfg.kv_lora;
        let idx_d = cfg.idx_dim;
        let idx_h = cfg.idx_head;
        let kpool = cfg.kpool;
        let n_pool = end_len / kpool;
        let n_top = cfg.top_k / kpool;
        let mut scores = Vec::with_capacity(n_pool);
        for pooled in cache.pooled.iter().take(n_pool) {
            let mut acc = 0f32;
            for h in 0..idx_h {
                let qh = &prep.iq[h * idx_d..(h + 1) * idx_d];
                let dot = unsafe { crate::simd::fdot_avx2(qh, pooled) };
                acc += dot.max(0.0) * prep.w[h];
            }
            scores.push(acc);
        }
        let mut selected = vec![false; end_len];
        if n_pool <= n_top {
            for v in selected.iter_mut() {
                *v = true;
            }
        } else {
            let mut order: Vec<usize> = (0..n_pool).collect();
            order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
            for &p in order.iter().take(n_top) {
                for t in 0..kpool {
                    let pp = p * kpool + t;
                    if pp < end_len {
                        selected[pp] = true;
                    }
                }
            }
        }
        let tail_start = n_pool * kpool;
        for pp in tail_start..end_len {
            selected[pp] = true;
        }

        let scale = 1.0 / (cfg.qk_dim as f32).sqrt();
        let mut olats = Vec::with_capacity(nh);
        for (h, q_abs) in qabs.iter().enumerate() {
            let _ = h;
            let mut idxs: Vec<usize> = Vec::with_capacity(end_len);
            let mut scores_a = Vec::with_capacity(end_len);
            for (p, lat) in cache.latents.iter().take(end_len).enumerate() {
                if !selected[p] {
                    continue;
                }
                let sc = unsafe { crate::simd::fdot_avx2(q_abs, lat) };
                idxs.push(p);
                scores_a.push(sc * scale);
            }
            crate::ops::softmax(&mut scores_a);
            let mut olat = vec![0f32; latent];
            for (si, &p) in idxs.iter().enumerate() {
                let wgt = scores_a[si];
                let lat = &cache.latents[p];
                unsafe {
                    use std::arch::x86_64::*;
                    let wv = _mm256_set1_ps(wgt);
                    let mut i = 0usize;
                    while i + 8 <= latent {
                        let ov = _mm256_loadu_ps(olat.as_ptr().add(i));
                        let lv = _mm256_loadu_ps(lat.as_ptr().add(i));
                        _mm256_storeu_ps(olat.as_mut_ptr().add(i), _mm256_fmadd_ps(wv, lv, ov));
                        i += 8;
                    }
                    while i < latent {
                        olat[i] += wgt * lat[i];
                        i += 1;
                    }
                }
            }
            olats.push(olat);
        }
        olats
    }

    fn dsa_finish_batch(&self, preps: &[DsaBatchPrep], il: usize, caches: &[&DsaCache], end_lens: &[usize]) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let nh = cfg.mla_head;
        let qk = cfg.qk_dim;
        let latent = cfg.kv_lora;
        let vd = cfg.v_dim;
        let k_batch = preps.len();

        let qrefs_full: Vec<&[f32]> = preps.iter().map(|p| &p.q_full[..]).collect();
        let kb_all = prof_detail!(4, self.mm_heads_fused(&format!("blk.{il}.attn_k_b.weight"), &qrefs_full, nh, latent, qk));
        let mut qabs: Vec<Vec<Vec<f32>>> = preps.iter().map(|_| (0..nh).map(|_| Vec::new()).collect()).collect();
        for (i, fused) in kb_all.into_iter().enumerate() {
            for h in 0..nh {
                qabs[i][h] = fused[h * latent..(h + 1) * latent].to_vec();
            }
        }

        let mut olats: Vec<Vec<Vec<f32>>> = (0..k_batch).map(|_| Vec::new()).collect();
        {
            let optr = olats.as_mut_ptr() as usize;
            let preps = &preps;
            let qabs = &qabs;
            let caches = &caches;
            let end_lens = &end_lens;
            crate::pool::parallel_for(k_batch, 1, move |s0, s1| {
                for i in s0..s1 {
                    let r = prof_detail!(5, self.dsa_core_one(&preps[i], &qabs[i], caches[i], end_lens[i]));
                    unsafe { *((optr as *mut Vec<Vec<f32>>).add(i)) = r };
                }
            });
        }

        let ocat: Vec<Vec<f32>> = olats.iter().map(|lane| {
            let mut v = Vec::with_capacity(nh * vd);
            for h in 0..nh {
                v.extend_from_slice(&lane[h]);
            }
            v
        }).collect();
        let orefs_full: Vec<&[f32]> = ocat.iter().map(|v| &v[..]).collect();
        let vb_all = prof_detail!(4, self.mm_heads_fused(&format!("blk.{il}.attn_v_b.weight"), &orefs_full, nh, vd, latent));
        let concs: Vec<Vec<f32>> = vb_all;
        let crefs: Vec<&[f32]> = concs.iter().map(|v| &v[..]).collect();
        prof_detail!(4, self.mm_batch(&format!("blk.{il}.attn_output.weight"), &crefs, cfg.n_embd, nh * vd))
    }

    fn dsa_step(&self, x: &[f32], il: usize, dsa: &mut [DsaCache], threads: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let nh = cfg.mla_head;
        let qk = cfg.qk_dim;
        let latent = cfg.kv_lora;
        let vd = cfg.v_dim;

        let qa = self.mm(&format!("blk.{il}.attn_q_a.weight"), x, cfg.q_lora, cfg.n_embd, threads);
        let qa_norm = self.f32w(&format!("blk.{il}.attn_q_a_norm.weight"));
        let qr = rms_norm(&qa, &qa_norm, cfg.rms_eps);
        let q_full = self.mm(&format!("blk.{il}.attn_q_b.weight"), &qr, nh * qk, cfg.q_lora, threads);

        let kv = self.mm(&format!("blk.{il}.attn_kv_a_mqa.weight"), x, latent, cfg.n_embd, threads);
        let kv_norm = self.f32w(&format!("blk.{il}.attn_kv_a_norm.weight"));
        let kvl = rms_norm(&kv, &kv_norm, cfg.rms_eps);

        let cache = &mut dsa[il];
        cache.latents.push(kvl);

        let idx_d = cfg.idx_dim;
        let idx_h = cfg.idx_head;
        let iq = self.mm(&format!("blk.{il}.indexer.attn_q_b.weight"), &qr, idx_d * idx_h, cfg.q_lora, threads);
        let ik_raw = self.mm(&format!("blk.{il}.indexer.attn_k.weight"), x, idx_d, cfg.n_embd, threads);
        let kn_w = self.f32w(&format!("blk.{il}.indexer.k_norm.weight"));
        let kn_b = self.f32w(&format!("blk.{il}.indexer.k_norm.bias"));
        let ik = layer_norm(&ik_raw, &kn_w, &kn_b, cfg.norm_eps);
        let ig = self.mm(&format!("blk.{il}.indexer_compressor_gate.weight"), x, idx_d, cfg.n_embd, threads);
        cache.ik.push(ik);
        cache.ig.push(ig);

        let pos = cache.ik.len() - 1;
        let kpool = cfg.kpool;
        if (pos + 1) % kpool == 0 {

            let ape = self.f32w(&format!("blk.{il}.indexer_compressor_ape.weight"));
            let mut pooled = vec![0f32; idx_d];

            for c in 0..idx_d {
                let mut lg = [0f32; 8];
                for t in 0..kpool {

                    lg[t] = cache.ig[pos + 1 - kpool + t][c] + ape[c + t * idx_d];
                }
                let mx = lg[..kpool].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                for t in 0..kpool {
                    lg[t] = (lg[t] - mx).exp();
                    sum += lg[t];
                }
                for t in 0..kpool {
                    pooled[c] += (lg[t] / sum) * cache.ik[pos + 1 - kpool + t][c];
                }
            }
            cache.pooled.push(pooled);
        }

        let mut w = self.mm(&format!("blk.{il}.indexer.proj.weight"), x, idx_h, cfg.n_embd, threads);
        let wscale = 1.0 / ((idx_d * idx_h) as f32).sqrt();
        for v in w.iter_mut() {
            *v *= wscale;
        }
        let n_pool = cache.pooled.len();
        let n_top = cfg.top_k / kpool;
        let scores: Vec<f32> = if n_pool > 0 {
            let mut sc = Vec::with_capacity(n_pool);
            for pooled in cache.pooled.iter() {
                let mut acc = 0f32;
                for h in 0..idx_h {
                    let qh = &iq[h * idx_d..(h + 1) * idx_d];
                    let mut dot = 0f32;
                    for i in 0..idx_d {
                        dot += qh[i] * pooled[i];
                    }
                    acc += dot.max(0.0) * w[h];
                }
                sc.push(acc);
            }
            sc
        } else {
            Vec::new()
        };

        let mut selected: Vec<bool>;
        let n_pos = cache.latents.len();
        if n_pool <= n_top {

            selected = vec![true; n_pos];
        } else {
            selected = vec![false; n_pos];
            let mut order: Vec<usize> = (0..n_pool).collect();
            order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
            for &p in order.iter().take(n_top) {
                for t in 0..kpool {
                    let pp = p * kpool + t;
                    if pp < n_pos {
                        selected[pp] = true;
                    }
                }
            }
        }

        let tail_start = n_pool * kpool;
        for pp in tail_start..n_pos {
            selected[pp] = true;
        }

        let scale = 1.0 / (qk as f32).sqrt();
        let mut conc = vec![0f32; nh * vd];
        for h in 0..nh {
            let q_abs = self.mm_head(
                &format!("blk.{il}.attn_k_b.weight"),
                h,
                &q_full[h * qk..(h + 1) * qk],
                latent,
                qk,
                threads,
            );
            let mut idxs: Vec<usize> = Vec::with_capacity(n_pos);
            let mut scores_a = Vec::with_capacity(n_pos);
            for (p, lat) in cache.latents.iter().enumerate() {
                if !selected[p] {
                    continue;
                }
                let mut sc = 0f32;
                for i in 0..latent {
                    sc += q_abs[i] * lat[i];
                }
                idxs.push(p);
                scores_a.push(sc * scale);
            }
            crate::ops::softmax(&mut scores_a);
            let mut olat = vec![0f32; latent];
            for (si, &p) in idxs.iter().enumerate() {
                let wgt = scores_a[si];
                let lat = &cache.latents[p];
                for i in 0..latent {
                    olat[i] += wgt * lat[i];
                }
            }
            let vexp = self.mm_head(&format!("blk.{il}.attn_v_b.weight"), h, &olat, vd, latent, threads);
            conc[h * vd..(h + 1) * vd].copy_from_slice(&vexp);
        }

        self.mm(&format!("blk.{il}.attn_output.weight"), &conc, cfg.n_embd, nh * vd, threads)
    }

    fn dsa_attn_dense(&self, x: &[f32], il: usize, cache: &mut DsaCache, threads: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let nh = cfg.mla_head;
        let qk = cfg.qk_dim;
        let latent = cfg.kv_lora;
        let vd = cfg.v_dim;

        let qa = self.mm(&format!("blk.{il}.attn_q_a.weight"), x, cfg.q_lora, cfg.n_embd, threads);
        let qa_norm = self.f32w(&format!("blk.{il}.attn_q_a_norm.weight"));
        let qr = rms_norm(&qa, &qa_norm, cfg.rms_eps);
        let q_full = self.mm(&format!("blk.{il}.attn_q_b.weight"), &qr, nh * qk, cfg.q_lora, threads);

        let kv = self.mm(&format!("blk.{il}.attn_kv_a_mqa.weight"), x, latent, cfg.n_embd, threads);
        let kv_norm = self.f32w(&format!("blk.{il}.attn_kv_a_norm.weight"));
        let kvl = rms_norm(&kv, &kv_norm, cfg.rms_eps);
        cache.latents.push(kvl);

        let scale = 1.0 / (qk as f32).sqrt();
        let mut conc = vec![0f32; nh * vd];
        for h in 0..nh {
            let q_abs = self.mm_head(
                &format!("blk.{il}.attn_k_b.weight"),
                h,
                &q_full[h * qk..(h + 1) * qk],
                latent,
                qk,
                threads,
            );
            let mut scores_a: Vec<f32> = cache
                .latents
                .iter()
                .map(|lat| q_abs.iter().zip(lat).map(|(a, b)| a * b).sum::<f32>() * scale)
                .collect();
            crate::ops::softmax(&mut scores_a);
            let mut olat = vec![0f32; latent];
            for (wgt, lat) in scores_a.iter().zip(cache.latents.iter()) {
                for i in 0..latent {
                    olat[i] += wgt * lat[i];
                }
            }
            let vexp = self.mm_head(&format!("blk.{il}.attn_v_b.weight"), h, &olat, vd, latent, threads);
            conc[h * vd..(h + 1) * vd].copy_from_slice(&vexp);
        }
        self.mm(&format!("blk.{il}.attn_output.weight"), &conc, cfg.n_embd, nh * vd, threads)
    }

    pub fn mtp_step(&self, tok: u32, h: &[f32], cache: &mut DsaCache, threads: usize) -> (Vec<f32>, Vec<f32>) {
        let cfg = &self.cfg;
        let il = cfg.n_layer;
        let embd = self.embed(tok);
        let en_w = self.f32w(&format!("blk.{il}.nextn.enorm.weight"));
        let hn_w = self.f32w(&format!("blk.{il}.nextn.hnorm.weight"));
        let e_norm = rms_norm(&embd, &en_w, cfg.rms_eps);
        let h_norm = rms_norm(h, &hn_w, cfg.rms_eps);
        let mut cat = Vec::with_capacity(2 * cfg.n_embd);
        cat.extend_from_slice(&e_norm);
        cat.extend_from_slice(&h_norm);
        let mut cur = self.mm(&format!("blk.{il}.nextn.eh_proj.weight"), &cat, cfg.n_embd, 2 * cfg.n_embd, threads);
        let inp_sa = cur.clone();

        let an_w = self.f32w(&format!("blk.{il}.attn_norm.weight"));
        let xin = rms_norm(&cur, &an_w, cfg.rms_eps);
        cur = self.dsa_attn_dense(&xin, il, cache, threads);

        let ffn_inp: Vec<f32> = cur.iter().zip(&inp_sa).map(|(a, b)| a + b).collect();
        let fn_w = self.f32w(&format!("blk.{il}.ffn_norm.weight"));
        let xin = rms_norm(&ffn_inp, &fn_w, cfg.rms_eps);
        let ffn_out = self.moe_ffn(&xin, il, threads);
        let mut cur2: Vec<f32> = ffn_out.iter().zip(&ffn_inp).map(|(a, b)| a + b).collect();

        let shn = self.f32w(&format!("blk.{il}.nextn.shared_head_norm.weight"));
        cur2 = rms_norm(&cur2, &shn, cfg.rms_eps);
        let h_next = cur2.clone();
        let logits = self.mm("output.weight", &cur2, cfg.vocab, cfg.n_embd, threads);
        (logits, h_next)
    }

    pub fn mtp_cache_feed(&self, tok: u32, h: &[f32], cache: &mut DsaCache, threads: usize) {
        let cfg = &self.cfg;
        let il = cfg.n_layer;
        let embd = self.embed(tok);
        let en_w = self.f32w(&format!("blk.{il}.nextn.enorm.weight"));
        let hn_w = self.f32w(&format!("blk.{il}.nextn.hnorm.weight"));
        let e_norm = rms_norm(&embd, &en_w, cfg.rms_eps);
        let h_norm = rms_norm(h, &hn_w, cfg.rms_eps);
        let mut cat = Vec::with_capacity(2 * cfg.n_embd);
        cat.extend_from_slice(&e_norm);
        cat.extend_from_slice(&h_norm);
        let cur = self.mm(&format!("blk.{il}.nextn.eh_proj.weight"), &cat, cfg.n_embd, 2 * cfg.n_embd, threads);
        let an_w = self.f32w(&format!("blk.{il}.attn_norm.weight"));
        let xin = rms_norm(&cur, &an_w, cfg.rms_eps);
        let kv = self.mm(&format!("blk.{il}.attn_kv_a_mqa.weight"), &xin, cfg.kv_lora, cfg.n_embd, threads);
        let kv_norm = self.f32w(&format!("blk.{il}.attn_kv_a_norm.weight"));
        cache.latents.push(rms_norm(&kv, &kv_norm, cfg.rms_eps));
    }

}

impl<'a> Glm<'a> {

    fn mm_batch(&self, name: &str, xs: &[&[f32]], rows: usize, cols: usize) -> Vec<Vec<f32>> {
        let t = self.tinfo(name);
        let raw = self.store.raw(t).unwrap();
        self.mm_batch_raw(raw, t.ty, xs, rows, cols)
    }

    fn mm_batch_fused_multi(&self, specs: &[(&str, usize, &[&[f32]], usize)]) -> Vec<Vec<Vec<f32>>> {

        let mut metas: Vec<(usize, zirkon_gguf::GgmlType, usize, usize, bool, Vec<Vec<u8>>, Vec<Vec<u8>>)> = Vec::new();
        for (name, rows, xs, cols) in specs {
            let t = self.tinfo(name);
            let raw = self.store.raw(t).unwrap();
            let (bs, ts) = t.ty.block_shape().unwrap();
            let q8k = matches!(t.ty, zirkon_gguf::GgmlType::Iq3Xxs | zirkon_gguf::GgmlType::Iq2S | zirkon_gguf::GgmlType::Iq3S | zirkon_gguf::GgmlType::Q5K | zirkon_gguf::GgmlType::Iq2Xxs | zirkon_gguf::GgmlType::Q4K | zirkon_gguf::GgmlType::Q6K | zirkon_gguf::GgmlType::Iq4Xs | zirkon_gguf::GgmlType::Q2K);
            let q8k_len = cols / 256 * 292;
            let q80_len = cols / 32 * 34;
            let mut y8ks = Vec::new();
            let mut y80s = Vec::new();
            for x in xs.iter() {
                let mut a = vec![0u8; q8k_len];
                let mut b = vec![0u8; q80_len];
                crate::simd::quantize_q8_k(x, &mut a);
                crate::simd::quantize_q8_0(x, &mut b);
                y8ks.push(a);
                y80s.push(b);
            }
            metas.push((raw.as_ptr() as usize, t.ty, *rows, cols / bs * ts, q8k, y8ks, y80s));
        }
        let mut outs: Vec<Vec<Vec<f32>>> = specs.iter().map(|(_, rows, _, _)| (0..specs[0].2.len()).map(|_| vec![0f32; *rows]).collect()).collect();

        let k = metas[0].5.len();
        let mut items: Vec<(usize, usize)> = Vec::new();
        for (ti, m) in metas.iter().enumerate() {
            for r in 0..m.2 {
                items.push((ti, r));
            }
        }
        let mp = metas.as_ptr() as usize;
        let op = outs.as_mut_ptr() as usize;
        let ip = items.as_ptr() as usize;
        crate::pool::parallel_for(items.len(), 2048 * k.max(1), move |s0, s1| {
            for ii in s0..s1 {
                let (ti, r) = unsafe { *(ip as *const (usize, usize)).add(ii) };
                let m = unsafe { &*(mp as *const (usize, zirkon_gguf::GgmlType, usize, usize, bool, Vec<Vec<u8>>, Vec<Vec<u8>>)).add(ti) };
                let (rawp, ty, rows, row_bytes, q8k, y8ks, y80s) = m;
                let _ = rows;
                let cols = if *q8k { y8ks[0].len() / 292 * 256 } else { y80s[0].len() / 34 * 32 };
                let rb = unsafe { std::slice::from_raw_parts((rawp + r * row_bytes) as *const u8, *row_bytes) };
                let outv = unsafe { &mut *(op as *mut Vec<Vec<f32>>).add(ti) };
                if *q8k {
                    let mut u0 = 0;
                    while u0 < k {
                        let g = (k - u0).min(4);
                        let mut yus: [&[u8]; 4] = [&[]; 4];
                        for gi in 0..g {
                            yus[gi] = &y8ks[u0 + gi][..];
                        }
                        let mut buf = [0f32; 4];
                        crate::model::row_dot_shared(*ty, rb, cols, &yus[..g], &mut buf[..g]);
                        for gi in 0..g {
                            let outl = unsafe { &mut *(outv.as_mut_ptr()).add(u0 + gi) };
                            unsafe { *(outl.as_mut_ptr() as *mut f32).add(r) = buf[gi] };
                        }
                        u0 += g;
                    }
                } else {
                    match ty {
                        zirkon_gguf::GgmlType::Q8_0 => {
                            let mut u0 = 0;
                            while u0 < k {
                                let g = (k - u0).min(4);
                                macro_rules! grpq {
                                    ($b:expr) => {{
                                        let mut yr: [&[u8]; $b] = [&[]; $b];
                                        for gi in 0..$b {
                                            yr[gi] = &y80s[u0 + gi][..];
                                        }
                                        let mut o = [0f32; $b];
                                        unsafe { crate::simd::vec_dot_q8_0_q8_batchn::<$b>(rb, &yr, cols, &mut o) };
                                        for gi in 0..$b {
                                            let outl = unsafe { &mut *(outv.as_mut_ptr()).add(u0 + gi) };
                                            unsafe { *(outl.as_mut_ptr() as *mut f32).add(r) = o[gi] };
                                        }
                                    }};
                                }
                                match g {
                                    1 => grpq!(1),
                                    2 => grpq!(2),
                                    3 => grpq!(3),
                                    _ => grpq!(4),
                                }
                                u0 += g;
                            }
                        }
                        zirkon_gguf::GgmlType::Iq4Nl => {
                            let mut u0 = 0;
                            while u0 < k {
                                if k - u0 >= 4 {
                                    let yr: [&[u8]; 4] = [&y80s[u0], &y80s[u0 + 1], &y80s[u0 + 2], &y80s[u0 + 3]];
                                    let mut o = [0f32; 4];
                                    unsafe { crate::simd::vec_dot_iq4nl_q8_0_batch4(rb, &yr, cols, &mut o) };
                                    for gi in 0..4 {
                                        let outl = unsafe { &mut *(outv.as_mut_ptr()).add(u0 + gi) };
                                        unsafe { *(outl.as_mut_ptr() as *mut f32).add(r) = o[gi] };
                                    }
                                    u0 += 4;
                                } else {
                                    let v = unsafe { crate::simd::vec_dot_iq4nl_q8_0(rb, &y80s[u0], cols) };
                                    let outl = unsafe { &mut *(outv.as_mut_ptr()).add(u0) };
                                    unsafe { *(outl.as_mut_ptr() as *mut f32).add(r) = v };
                                    u0 += 1;
                                }
                            }
                        }
                        other => panic!("fused_multi: unsupported type {other:?}"),
                    }
                }
            }
        });
        outs
    }

    fn mm_batch_fused(&self, specs: &[(&str, usize)], xs: &[&[f32]], cols: usize) -> Vec<Vec<Vec<f32>>> {
        let k = xs.len();
        let q8k_len = cols / 256 * 292;
        let q80_len = cols / 32 * 34;
        let mut y8k = vec![0u8; k * q8k_len];
        let mut y80 = vec![0u8; k * q80_len];
        for i in 0..k {
            crate::simd::quantize_q8_k(xs[i], &mut y8k[i * q8k_len..(i + 1) * q8k_len]);
            crate::simd::quantize_q8_0(xs[i], &mut y80[i * q80_len..(i + 1) * q80_len]);
        }
        let mut metas: Vec<(usize, zirkon_gguf::GgmlType, usize, usize, bool)> = Vec::new();
        let mut raws: Vec<&[u8]> = Vec::new();
        for (name, rows) in specs {
            let t = self.tinfo(name);
            let raw = self.store.raw(t).unwrap();
            let (bs, ts) = t.ty.block_shape().unwrap();
            let q8k = matches!(t.ty, zirkon_gguf::GgmlType::Iq3Xxs | zirkon_gguf::GgmlType::Iq2S | zirkon_gguf::GgmlType::Iq3S | zirkon_gguf::GgmlType::Q5K | zirkon_gguf::GgmlType::Iq2Xxs | zirkon_gguf::GgmlType::Q4K | zirkon_gguf::GgmlType::Q6K | zirkon_gguf::GgmlType::Iq4Xs | zirkon_gguf::GgmlType::Q2K);
            raws.push(raw);
            metas.push((raw.as_ptr() as usize, t.ty, *rows, cols / bs * ts, q8k));
        }
        let mut outs: Vec<Vec<Vec<f32>>> = specs.iter().map(|(_, rows)| (0..k).map(|_| vec![0f32; *rows]).collect()).collect();

        let mut items: Vec<(usize, usize)> = Vec::new();
        for (ti, m) in metas.iter().enumerate() {
            for r in 0..m.2 {
                items.push((ti, r));
            }
        }
        let mp = metas.as_ptr() as usize;
        let ykp = y8k.as_ptr() as usize;
        let y0p = y80.as_ptr() as usize;
        let op = outs.as_mut_ptr() as usize;
        let ip = items.as_ptr() as usize;
        crate::pool::parallel_for(items.len(), cols * 2 * k.max(1), move |s0, s1| {
            for ii in s0..s1 {
                let (ti, r) = unsafe { *(ip as *const (usize, usize)).add(ii) };
                let m = unsafe { &*(mp as *const (usize, zirkon_gguf::GgmlType, usize, usize, bool)).add(ti) };
                let (rawp, ty, rows, row_bytes, q8k) = *m;
                let _ = rows;
                let rb = unsafe { std::slice::from_raw_parts((rawp + r * row_bytes) as *const u8, row_bytes) };
                let outv = unsafe { &mut *(op as *mut Vec<Vec<f32>>).add(ti) };
                if q8k {

                    let mut u0 = 0;
                    while u0 < k {
                        let g = (k - u0).min(4);
                        let mut yus: [&[u8]; 4] = [&[]; 4];
                        for gi in 0..g {
                            yus[gi] = unsafe { std::slice::from_raw_parts((ykp + (u0 + gi) * q8k_len) as *const u8, q8k_len) };
                        }
                        let mut buf = [0f32; 4];
                        crate::model::row_dot_shared(ty, rb, cols, &yus[..g], &mut buf[..g]);
                        for gi in 0..g {
                            let outl = unsafe { &mut *(outv.as_mut_ptr()).add(u0 + gi) };
                            unsafe { *(outl.as_mut_ptr() as *mut f32).add(r) = buf[gi] };
                        }
                        u0 += g;
                    }
                } else {
                    match ty {
                        zirkon_gguf::GgmlType::Q8_0 => {

                            let mut u0 = 0;
                            while u0 < k {
                                let g = (k - u0).min(4);
                                macro_rules! grpq {
                                    ($b:expr) => {{
                                        let mut yr: [&[u8]; $b] = [&[]; $b];
                                        for gi in 0..$b {
                                            yr[gi] = unsafe { std::slice::from_raw_parts((y0p + (u0 + gi) * q80_len) as *const u8, q80_len) };
                                        }
                                        let mut o = [0f32; $b];
                                        unsafe { crate::simd::vec_dot_q8_0_q8_batchn::<$b>(rb, &yr, cols, &mut o) };
                                        for gi in 0..$b {
                                            let outl = unsafe { &mut *(outv.as_mut_ptr()).add(u0 + gi) };
                                            unsafe { *(outl.as_mut_ptr() as *mut f32).add(r) = o[gi] };
                                        }
                                    }};
                                }
                                match g {
                                    1 => grpq!(1),
                                    2 => grpq!(2),
                                    3 => grpq!(3),
                                    _ => grpq!(4),
                                }
                                u0 += g;
                            }
                        }
                        zirkon_gguf::GgmlType::Iq4Nl => {
                            let mut u0 = 0;
                            while u0 < k {
                                if k - u0 >= 4 {
                                    let yr: [&[u8]; 4] = [
                                        unsafe { std::slice::from_raw_parts((y0p + u0 * q80_len) as *const u8, q80_len) },
                                        unsafe { std::slice::from_raw_parts((y0p + (u0 + 1) * q80_len) as *const u8, q80_len) },
                                        unsafe { std::slice::from_raw_parts((y0p + (u0 + 2) * q80_len) as *const u8, q80_len) },
                                        unsafe { std::slice::from_raw_parts((y0p + (u0 + 3) * q80_len) as *const u8, q80_len) },
                                    ];
                                    let mut o = [0f32; 4];
                                    unsafe { crate::simd::vec_dot_iq4nl_q8_0_batch4(rb, &yr, cols, &mut o) };
                                    for gi in 0..4 {
                                        let outl = unsafe { &mut *(outv.as_mut_ptr()).add(u0 + gi) };
                                        unsafe { *(outl.as_mut_ptr() as *mut f32).add(r) = o[gi] };
                                    }
                                    u0 += 4;
                                } else {
                                    let y8 = unsafe { std::slice::from_raw_parts((y0p + u0 * q80_len) as *const u8, q80_len) };
                                    let v = unsafe { crate::simd::vec_dot_iq4nl_q8_0(rb, y8, cols) };
                                    let outl = unsafe { &mut *(outv.as_mut_ptr()).add(u0) };
                                    unsafe { *(outl.as_mut_ptr() as *mut f32).add(r) = v };
                                    u0 += 1;
                                }
                            }
                        }
                        other => panic!("fused: unsupported type {other:?}"),
                    }
                }
            }
        });
        outs
    }

    fn mm_batch_raw(&self, raw: &[u8], ty: zirkon_gguf::GgmlType, xs: &[&[f32]], rows: usize, cols: usize) -> Vec<Vec<f32>> {

        let k = xs.len();
        match k {
            1 => {
                let x1: [&[f32]; 1] = [xs[0]];
                let mut outs: Vec<Vec<f32>> = vec![vec![0f32; rows]];
                let mut oarr: [&mut [f32]; 1] = [&mut outs[0]];
                crate::model::matvec_rows_batchn::<1>(raw, ty, rows, cols, &x1, &mut oarr);
                outs
            }
            2 => {
                let x2: [&[f32]; 2] = [xs[0], xs[1]];
                let mut outs: Vec<Vec<f32>> = vec![vec![0f32; rows], vec![0f32; rows]];
                let (oa, ob) = outs.split_at_mut(1);
                let mut oarr: [&mut [f32]; 2] = [&mut oa[0], &mut ob[0]];
                crate::model::matvec_rows_batchn::<2>(raw, ty, rows, cols, &x2, &mut oarr);
                outs
            }
            3 => {
                let x3: [&[f32]; 3] = [xs[0], xs[1], xs[2]];
                let mut outs: Vec<Vec<f32>> = vec![vec![0f32; rows], vec![0f32; rows], vec![0f32; rows]];
                let (oa, rest) = outs.split_at_mut(1);
                let (ob, oc) = rest.split_at_mut(1);
                let mut oarr: [&mut [f32]; 3] = [&mut oa[0], &mut ob[0], &mut oc[0]];
                crate::model::matvec_rows_batchn::<3>(raw, ty, rows, cols, &x3, &mut oarr);
                outs
            }
            5 => {
                let x5: [&[f32]; 5] = [xs[0], xs[1], xs[2], xs[3], xs[4]];
                let mut outs: Vec<Vec<f32>> = (0..5).map(|_| vec![0f32; rows]).collect();
                {
                    let (oa, rest) = outs.split_at_mut(1);
                    let (ob, rest) = rest.split_at_mut(1);
                    let (oc, rest) = rest.split_at_mut(1);
                    let (od, oe) = rest.split_at_mut(1);
                    let mut oarr: [&mut [f32]; 5] = [&mut oa[0], &mut ob[0], &mut oc[0], &mut od[0], &mut oe[0]];
                    crate::model::matvec_rows_batchn::<5>(raw, ty, rows, cols, &x5, &mut oarr);
                }
                outs
            }
            9..=16 => {

                let mut xa: Vec<&[f32]> = xs.to_vec();
                while xa.len() < 16 {
                    xa.push(xs[k - 1]);
                }
                let x16: [&[f32]; 16] = xa[..16].try_into().unwrap();
                let mut outs: Vec<Vec<f32>> = (0..16).map(|_| vec![0f32; rows]).collect();
                {
                    let ovec: Vec<&mut [f32]> = outs.iter_mut().map(|o| &mut o[..]).collect();
                    let mut oarr: [&mut [f32]; 16] = ovec.try_into().unwrap();
                    crate::model::matvec_rows_batchn::<16>(raw, ty, rows, cols, &x16, &mut oarr);
                }
                outs.truncate(k);
                outs
            }
            17..=32 => {
                let mut xa: Vec<&[f32]> = xs.to_vec();
                while xa.len() < 32 {
                    xa.push(xs[k - 1]);
                }
                let x32: [&[f32]; 32] = xa[..32].try_into().unwrap();
                let mut outs: Vec<Vec<f32>> = (0..32).map(|_| vec![0f32; rows]).collect();
                {
                    let ovec: Vec<&mut [f32]> = outs.iter_mut().map(|o| &mut o[..]).collect();
                    let mut oarr: [&mut [f32]; 32] = ovec.try_into().unwrap();
                    crate::model::matvec_rows_batchn::<32>(raw, ty, rows, cols, &x32, &mut oarr);
                }
                outs.truncate(k);
                outs
            }
            6 | 7 | 8 => {

                let mut xarr2: Vec<&[f32]> = xs.to_vec();
                while xarr2.len() < 8 {
                    xarr2.push(xs[k - 1]);
                }
                let x8: [&[f32]; 8] = [xarr2[0], xarr2[1], xarr2[2], xarr2[3], xarr2[4], xarr2[5], xarr2[6], xarr2[7]];
                let mut outs: Vec<Vec<f32>> = (0..8).map(|_| vec![0f32; rows]).collect();
                {
                    let ovec: Vec<&mut [f32]> = outs.iter_mut().map(|o| &mut o[..]).collect();
                    let mut oarr: [&mut [f32]; 8] = ovec.try_into().unwrap();
                    crate::model::matvec_rows_batchn::<8>(raw, ty, rows, cols, &x8, &mut oarr);
                }
                outs.truncate(k);
                outs
            }
            _ => {
                let x4: [&[f32]; 4] = [xs[0], xs[1], xs[2], xs[3]];
                let mut outs: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; rows]).collect();
                {
                    let (oa, rest) = outs.split_at_mut(1);
                    let (ob, rest) = rest.split_at_mut(1);
                    let (oc, od) = rest.split_at_mut(1);
                    let mut oarr: [&mut [f32]; 4] = [&mut oa[0], &mut ob[0], &mut oc[0], &mut od[0]];
                    crate::model::matvec_rows_batchn::<4>(raw, ty, rows, cols, &x4, &mut oarr);
                }
                outs.truncate(k);
                outs
            }
        }
    }

    fn iq2st_tensor(&self, nm: &str) -> Option<&'static [u8]> {
        static CACHE: std::sync::OnceLock<std::collections::HashMap<String, &'static [u8]>> = std::sync::OnceLock::new();
        static STORE_PTR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        STORE_PTR.store(self.store as *const _ as usize, std::sync::atomic::Ordering::Relaxed);
        CFG_NLAYER.store(self.cfg.n_layer, std::sync::atomic::Ordering::Relaxed);
        let m = CACHE.get_or_init(|| {
            let store = unsafe { &*(STORE_PTR.load(std::sync::atomic::Ordering::Relaxed) as *const crate::store::WeightStore) };
            let nl = self_cfg_nlayer();
            let t0 = std::time::Instant::now();
            let mut jobs = Vec::new();
            let kinds = ["ffn_down_exps.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight"];
            for il in 0..nl {
                for kind in kinds {
                    let n = format!("blk.{il}.{kind}");
                    if let Some(t) = store.get(&n) {
                        let ok = match t.ty {
                            zirkon_gguf::GgmlType::Iq2S => true,
                            zirkon_gguf::GgmlType::Iq2Xxs => std::env::var("ZK_NO_IQ2XT").is_err(),
                            _ => false,
                        };
                        if ok {
                            jobs.push((n, t.clone()));
                        }
                    }
                }
            }

            let prio = |n: &str| -> usize {
                if n.contains("down") { 0 } else if n.contains("up") { 1 } else { 2 }
            };
            jobs.sort_by_key(|(n, _)| prio(n));
            let budget: usize = std::env::var("ZK_IQ2ST_MAX_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            if budget > 0 {
                let mut acc = 0usize;
                jobs.retain(|(_, t)| {
                    let cols = t.dims[0] as usize;
                    let src_blk = if t.ty == zirkon_gguf::GgmlType::Iq2S { 82usize } else { 66usize };
                    let rows_total = 1;
                    let _ = rows_total;
                    let elems: usize = t.dims.iter().map(|&d| d as usize).product();
                    let rows = elems / cols;
                    let bytes = rows * (cols / 256 * crate::iq2dot::IQ2ST_BLK);
                    if acc + bytes / 1 < budget * (1usize << 30) {
                        acc += bytes;
                        true
                    } else {
                        false
                    }
                });
                eprintln!("iq2st budget {}GB -> {} tensors (~{}GB)", budget, jobs.len(), acc / (1usize << 30));
            }
            let dir = std::env::var("ZK_IQ2ST_DIR").unwrap_or_else(|_| "/tmp/iq2stcache".to_string());
            std::fs::create_dir_all(&dir).ok();
            let mut out: std::collections::HashMap<String, &'static [u8]> = std::collections::HashMap::new();
            let mut pending = Vec::new();
            for (n, t) in &jobs {
                let cols = t.dims[0] as usize;
                let src_blk = if t.ty == zirkon_gguf::GgmlType::Iq2S { 82usize } else { 66usize };
                let rows_total = store.raw(t).expect("expert raw").len() / (cols / 256 * src_blk);
                let want = rows_total * (cols / 256 * crate::iq2dot::IQ2ST_BLK);
                let path = format!("{}/{}.iq2st", dir, n.replace('.', "_"));
                let mut hit = false;
                if let Ok(meta) = std::fs::metadata(&path) {
                    if meta.len() as usize == want {
                        if let Some(sl) = (if std::env::var("ZK_HUGE_CACHE").is_ok() { mmap_file_ro_huge(&path) } else { mmap_file_ro(&path) }) {
                            out.insert(n.clone(), sl);
                            hit = true;
                        }
                    }
                }
                if !hit {
                    pending.push((n.clone(), t.clone(), path));
                }
            }
            for (n, t, path) in pending {
                let raw = store.raw(&t).expect("expert tensor raw");
                let cols = t.dims[0] as usize;
                let src_blk = if t.ty == zirkon_gguf::GgmlType::Iq2S { 82usize } else { 66usize };
                let rb_src = cols / 256 * src_blk;
                let rb_dst = cols / 256 * crate::iq2dot::IQ2ST_BLK;
                let rows_total = raw.len() / rb_src;
                let mut dst = vec![0u8; rows_total * rb_dst];
                let sp = raw.as_ptr() as usize;
                let dp = dst.as_mut_ptr() as usize;
                let is2s = t.ty == zirkon_gguf::GgmlType::Iq2S;
                crate::pool::parallel_for(rows_total, rb_src, move |s0, s1| {
                    for r in s0..s1 {
                        let s = unsafe { std::slice::from_raw_parts((sp + r * rb_src) as *const u8, rb_src) };
                        let d = unsafe { std::slice::from_raw_parts_mut((dp as *mut u8).add(r * rb_dst), rb_dst) };
                        if is2s {
                            crate::iq2dot::transcode_iq2s_row(s, d, cols);
                        } else {
                            crate::iq2dot::transcode_iq2xxs_row(s, d, cols);
                        }
                    }
                });
                let tmp = format!("{}.tmp{}", path, std::process::id());
                if std::fs::write(&tmp, &dst).is_ok() {
                    let _ = std::fs::rename(&tmp, &path);
                }
                drop(dst);
                if let Some(sl) = (if std::env::var("ZK_HUGE_CACHE").is_ok() { mmap_file_ro_huge(&path) } else { mmap_file_ro(&path) }) {
                    out.insert(n, sl);
                }
            }
            eprintln!("iq2st cache: {} tensors ready in {:.1}s", out.len(), t0.elapsed().as_secs_f64());
            out
        });
        m.get(nm).copied()
    }

    fn iq2st_down(&self, il: usize) -> Option<&'static [u8]> {
        self.iq2st_tensor(&format!("blk.{il}.ffn_down_exps.weight"))
    }

    fn moe_experts_wide(
        &self,
        union: &[usize],
        sel_per: &[(Vec<usize>, Vec<f32>)],
        xs: &[Vec<f32>],
        outs: &mut [Vec<f32>],
        il: usize,
        lim: f32,
        threads: usize,
    ) {
        let cfg = &self.cfg;
        let n_ff = cfg.expert_ff;
        let k_batch = xs.len();
        let nu = union.len();
        let gate_nm = format!("blk.{il}.ffn_gate_exps.weight");
        let up_nm = format!("blk.{il}.ffn_up_exps.weight");
        let down_nm = format!("blk.{il}.ffn_down_exps.weight");
        let gt = self.tinfo(&gate_nm);
        let ut = self.tinfo(&up_nm);
        let dt = self.tinfo(&down_nm);
        let graw_full = self.store.raw(gt).unwrap();
        let uraw_full = self.store.raw(ut).unwrap();
        let draw_full = self.store.raw(dt).unwrap();
        let cols_g = gt.dims[0] as usize;
        let (bsg, tsg) = gt.ty.block_shape().unwrap();
        let row_bytes_g = cols_g / bsg * tsg;
        let per_g = n_ff * row_bytes_g;
        let rows_d = dt.dims[1] as usize;
        let cols_d = dt.dims[0] as usize;
        let (_, tsd) = dt.ty.block_shape().unwrap();
        let row_bytes_d = cols_d / bsg * tsd;
        let per_d = rows_d * row_bytes_d;
        let users_per: Vec<Vec<usize>> = union
            .iter()
            .map(|&e| (0..k_batch).filter(|&i| sel_per[i].0.contains(&e)).collect())
            .collect();
        let y8x_len = cols_g / 256 * 292;
        let mut y8x = vec![0u8; k_batch * y8x_len];
        for i in 0..k_batch {
            crate::simd::quantize_q8_k(&xs[i], &mut y8x[i * y8x_len..(i + 1) * y8x_len]);
        }
        let mut hidden = vec![0f32; nu * k_batch * n_ff];
        let nchunk1 = ((threads * 3) / nu.max(1)).max(1).min(8);
        let rows_per1 = (n_ff + nchunk1 - 1) / nchunk1;
        let items1 = nu * nchunk1;
        let hptr = hidden.as_mut_ptr() as usize;
        let y8xp = y8x.as_ptr() as usize;
        let gtr = self.iq2st_tensor(&gate_nm);
        let utr = self.iq2st_tensor(&up_nm);
        let use_tr = gtr.is_some() && utr.is_some() && std::env::var("ZK_NO_IQ2ST").is_err();
        let row_bytes_g = if use_tr { cols_g / 256 * crate::iq2dot::IQ2ST_BLK } else { row_bytes_g };
        let per_g = n_ff * row_bytes_g;
        {
            let graw = if use_tr { gtr.unwrap().as_ptr() as usize } else { graw_full.as_ptr() as usize };
            let uraw = if use_tr { utr.unwrap().as_ptr() as usize } else { uraw_full.as_ptr() as usize };
            let users_ref = &users_per;
            let union_ref = union;
            let y8xlen = y8x_len;
            crate::pool::parallel_for(items1, rows_per1 * 2048, move |s0, s1| {
                for item in s0..s1 {
                    let upos = item / nchunk1;
                    let ch = item % nchunk1;
                    let r0 = ch * rows_per1;
                    let r1 = (r0 + rows_per1).min(n_ff);
                    if r0 >= n_ff {
                        continue;
                    }
                    let e = union_ref[upos];
                    let gbase = (graw + e * per_g) as *const u8;
                    let ubase = (uraw + e * per_g) as *const u8;
                    let users1 = &users_ref[upos];
                    if !use_tr && users1.len() > 1 && matches!(gt.ty, zirkon_gguf::GgmlType::Iq2Xxs | zirkon_gguf::GgmlType::Iq3Xxs | zirkon_gguf::GgmlType::Q4K | zirkon_gguf::GgmlType::Q5K | zirkon_gguf::GgmlType::Q6K) {

                        let y8us: Vec<&[u8]> = users1
                            .iter()
                            .map(|&u| unsafe { std::slice::from_raw_parts((y8xp + u * y8xlen) as *const u8, y8xlen) })
                            .collect();
                        let mut gbuf = vec![0f32; users1.len()];
                        let mut ubuf = vec![0f32; users1.len()];
                        for r in r0..r1 {
                            let gr = unsafe { std::slice::from_raw_parts(gbase.add(r * row_bytes_g), row_bytes_g) };
                            let ur = unsafe { std::slice::from_raw_parts(ubase.add(r * row_bytes_g), row_bytes_g) };
                            crate::model::row_dot_shared(gt.ty, gr, cols_g, &y8us, &mut gbuf);
                            crate::model::row_dot_shared(ut.ty, ur, cols_g, &y8us, &mut ubuf);
                            for (ui, &u) in users1.iter().enumerate() {
                                let hid = unsafe {
                                    std::slice::from_raw_parts_mut((hptr as *mut f32).add((upos * k_batch + u) * n_ff), n_ff)
                                };
                                hid[r] = swiglu_clamp(gbuf[ui], ubuf[ui], lim);
                            }
                        }
                    } else if use_tr && users1.len() > 1 && users1.len() <= 8 {

                        let y8ptrs: Vec<*const u8> = users1
                            .iter()
                            .map(|&u| (y8xp + u * y8xlen) as *const u8)
                            .collect();
                        let mut gbuf = vec![0f32; users1.len()];
                        let mut ubuf = vec![0f32; users1.len()];
                        for r in r0..r1 {
                            if r + 2 < r1 {
                                rowpf(unsafe { gbase.add((r + 2) * row_bytes_g) });
                                rowpf(unsafe { ubase.add((r + 2) * row_bytes_g) });
                            }
                            let gr = unsafe { std::slice::from_raw_parts(gbase.add(r * row_bytes_g), row_bytes_g) };
                            let ur = unsafe { std::slice::from_raw_parts(ubase.add(r * row_bytes_g), row_bytes_g) };
                            unsafe {
                                crate::iq2dot::vec_dot_iq2st_q8k_vbmi_batchn(gr, &y8ptrs, cols_g, &mut gbuf);
                                crate::iq2dot::vec_dot_iq2st_q8k_vbmi_batchn(ur, &y8ptrs, cols_g, &mut ubuf);
                            }
                            for (ui, &u) in users1.iter().enumerate() {
                                let hid = unsafe {
                                    std::slice::from_raw_parts_mut((hptr as *mut f32).add((upos * k_batch + u) * n_ff), n_ff)
                                };
                                hid[r] = swiglu_clamp(gbuf[ui], ubuf[ui], lim);
                            }
                        }
                    } else {
                    for &u in &users_ref[upos] {
                        let y8 = unsafe {
                            std::slice::from_raw_parts((y8xp + u * y8xlen) as *const u8, y8xlen)
                        };
                        let hid = unsafe {
                            std::slice::from_raw_parts_mut((hptr as *mut f32).add((upos * k_batch + u) * n_ff), n_ff)
                        };
                        for r in r0..r1 {
                            if r + 2 < r1 {
                                rowpf(unsafe { gbase.add((r + 2) * row_bytes_g) });
                                rowpf(unsafe { ubase.add((r + 2) * row_bytes_g) });
                            }
                            let gr = unsafe { std::slice::from_raw_parts(gbase.add(r * row_bytes_g), row_bytes_g) };
                            let ur = unsafe { std::slice::from_raw_parts(ubase.add(r * row_bytes_g), row_bytes_g) };
                            let (g, uu) = if use_tr {
                                unsafe {
                                    (crate::iq2dot::vec_dot_iq2st_q8k_vbmi(gr, y8, cols_g),
                                     crate::iq2dot::vec_dot_iq2st_q8k_vbmi(ur, y8, cols_g))
                                }
                            } else {
                                (crate::simd::matvec_row_fast(gt.ty, gr, cols_g, y8),
                                 crate::simd::matvec_row_fast(ut.ty, ur, cols_g, y8))
                            };
                            hid[r] = swiglu_clamp(g, uu, lim);
                        }
                    }
                    }
                }
            });
        }
        let y8h_len = n_ff / 256 * 292;
        let mut y8h = vec![0u8; nu * k_batch * y8h_len];
        {
            let hqp = y8h.as_mut_ptr() as usize;
            let hp = hidden.as_ptr() as usize;
            let users_ref = &users_per;
            crate::pool::parallel_for(nu * k_batch, y8h_len.max(1), move |s0, s1| {
                for idx in s0..s1 {
                    let upos = idx / k_batch;
                    let u = idx % k_batch;
                    if !users_ref[upos].contains(&u) {
                        continue;
                    }
                    let src = unsafe {
                        std::slice::from_raw_parts((hp as *const f32).add((upos * k_batch + u) * n_ff), n_ff)
                    };
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((hqp as *mut u8).add((upos * k_batch + u) * y8h_len), y8h_len)
                    };
                    crate::simd::quantize_q8_k(src, dst);
                }
            });
        }
        let n_embd = cfg.n_embd;
        let mut partials = vec![0f32; nu * k_batch * n_embd];
        let nchunk2 = ((threads * 3) / nu.max(1)).max(1).min(8);
        let rows_per2 = (n_embd + nchunk2 - 1) / nchunk2;
        let items2 = nu * nchunk2;
        let pptr = partials.as_mut_ptr() as usize;
        let iq2st = if dt.ty == zirkon_gguf::GgmlType::Iq2S && std::env::var("ZK_NO_IQ2ST").is_err() {
            self.iq2st_down(il)
        } else {
            None
        };
        let row_bytes_d = if iq2st.is_some() { cols_d / 256 * crate::iq2dot::IQ2ST_BLK } else { row_bytes_d };
        let per_d = rows_d * row_bytes_d;
        {
            let draw = iq2st.map(|b| b.as_ptr() as usize).unwrap_or(draw_full.as_ptr() as usize);
            let y8hp = y8h.as_ptr() as usize;
            let users_ref = &users_per;
            let union_ref = union;
            crate::pool::parallel_for(items2, rows_per2 * 1024, move |s0, s1| {
                for item in s0..s1 {
                    let upos = item / nchunk2;
                    let ch = item % nchunk2;
                    let r0 = ch * rows_per2;
                    let r1 = (r0 + rows_per2).min(n_embd);
                    if r0 >= n_embd {
                        continue;
                    }
                    let e = union_ref[upos];
                    let dbase = (draw + e * per_d) as *const u8;
                    let users2 = &users_ref[upos];
                    if iq2st.is_some() && users2.len() > 1 {

                        let yptrs: Vec<usize> = users2
                            .iter()
                            .map(|&u| (y8hp + (upos * k_batch + u) * y8h_len) as usize)
                            .collect();
                        let pbs: Vec<usize> = users2
                            .iter()
                            .map(|&u| (pptr + (upos * k_batch + u) * n_embd * 4) as usize)
                            .collect();
                        let nu2 = users2.len();
                        let has_vbmi = crate::iq2dot::has_vbmi_iq2();

                        let mut groups: Vec<Vec<*const u8>> = Vec::new();
                        {
                            let mut u0 = 0;
                            while u0 < nu2 {
                                let g = (nu2 - u0).min(8);
                                groups.push((0..g).map(|gi| yptrs[u0 + gi] as *const u8).collect());
                                u0 += g;
                            }
                        }
                        for r in r0..r1 {
                            if r + 2 < r1 {
                                rowpf(unsafe { dbase.add((r + 2) * row_bytes_d) });
                            }
                            let dr = unsafe { std::slice::from_raw_parts(dbase.add(r * row_bytes_d), row_bytes_d) };
                            let mut u0 = 0;
                            for yg in &groups {
                                let g = yg.len();
                                let mut obuf = [0f32; 8];
                                if has_vbmi {
                                    unsafe { crate::iq2dot::vec_dot_iq2st_q8k_vbmi_batchn(dr, &yg, cols_d, &mut obuf[..g]) };
                                } else {
                                    for (gi, yp) in yg.iter().enumerate() {
                                        let y8 = unsafe { std::slice::from_raw_parts(*yp, y8h_len) };
                                        obuf[gi] = unsafe { crate::iq2dot::vec_dot_iq2st_q8k_vbmi(dr, y8, cols_d) };
                                    }
                                }
                                for gi in 0..g {
                                    unsafe { *(pbs[u0 + gi] as *mut f32).add(r) = obuf[gi] };
                                }
                                u0 += g;
                            }
                        }
                    } else if users2.len() > 1 && matches!(dt.ty, zirkon_gguf::GgmlType::Iq2Xxs | zirkon_gguf::GgmlType::Iq3Xxs | zirkon_gguf::GgmlType::Q4K | zirkon_gguf::GgmlType::Q5K | zirkon_gguf::GgmlType::Q6K) {
                        let y8us: Vec<&[u8]> = users2
                            .iter()
                            .map(|&u| unsafe {
                                std::slice::from_raw_parts((y8hp + (upos * k_batch + u) * y8h_len) as *const u8, y8h_len)
                            })
                            .collect();
                        let mut dbuf = vec![0f32; users2.len()];
                        for r in r0..r1 {
                            let dr = unsafe { std::slice::from_raw_parts(dbase.add(r * row_bytes_d), row_bytes_d) };
                            crate::model::row_dot_shared(dt.ty, dr, cols_d, &y8us, &mut dbuf);
                            for (ui, &u) in users2.iter().enumerate() {
                                let pb = unsafe {
                                    std::slice::from_raw_parts_mut((pptr as *mut f32).add((upos * k_batch + u) * n_embd), n_embd)
                                };
                                pb[r] = dbuf[ui];
                            }
                        }
                    } else {
                    for &u in &users_ref[upos] {
                        let y8 = unsafe {
                            std::slice::from_raw_parts((y8hp + (upos * k_batch + u) * y8h_len) as *const u8, y8h_len)
                        };
                        let pb = unsafe {
                            std::slice::from_raw_parts_mut((pptr as *mut f32).add((upos * k_batch + u) * n_embd), n_embd)
                        };
                        for r in r0..r1 {
                            let dr = unsafe { std::slice::from_raw_parts(dbase.add(r * row_bytes_d), row_bytes_d) };
                            pb[r] = if iq2st.is_some() {
                                unsafe { crate::iq2dot::vec_dot_iq2st_q8k_vbmi(dr, y8, cols_d) }
                            } else {
                                crate::simd::matvec_row_fast(dt.ty, dr, cols_d, y8)
                            };
                        }
                    }
                    }
                }
            });
        }

        let mut by_lane: Vec<Vec<(f32, usize)>> = (0..k_batch).map(|_| Vec::new()).collect();
        for (upos, &e) in union.iter().enumerate() {
            for &tok_i in &users_per[upos] {
                let rank = sel_per[tok_i].0.iter().position(|&x| x == e).unwrap();
                let w = sel_per[tok_i].1[rank];
                let off = (upos * k_batch + tok_i) * n_embd;
                crate::obs::moe_obs_record(il, e, w, &partials[off..off + n_embd]);
                by_lane[tok_i].push((w, off));
            }
        }

        let colchunks = if k_batch >= 8 { 1 } else { 4 };
        let cclen = (n_embd + colchunks - 1) / colchunks;
        let mut litems: Vec<(usize, usize, usize)> = Vec::new();
        for lane in 0..k_batch {
            for cc in 0..colchunks {
                litems.push((lane, cc * cclen, ((cc + 1) * cclen).min(n_embd)));
            }
        }
        let blp = by_lane.as_ptr() as usize;
        let partp = partials.as_ptr() as usize;
        let optr = outs.as_mut_ptr() as usize;
        let lip = litems.as_ptr() as usize;
        crate::pool::parallel_for(litems.len(), 4096, move |s0, s1| {
            for ii in s0..s1 {
                let (lane, j0, j1) = unsafe { *(lip as *const (usize, usize, usize)).add(ii) };
                let lpairs = unsafe { &*(blp as *const Vec<(f32, usize)>).add(lane) };
                let outl = unsafe { &mut *(optr as *mut Vec<f32>).add(lane) };
                let ob = unsafe { std::slice::from_raw_parts_mut(outl.as_mut_ptr(), n_embd) };
                for &(w, off) in lpairs.iter() {
                    let pb = unsafe { std::slice::from_raw_parts((partp + (off + j0) * 4) as *const f32, j1 - j0) };
                    for (t, &v) in pb.iter().enumerate() {
                        ob[j0 + t] += w * v;
                    }
                }
            }
        });
    }

    fn mm_expert_batch(&self, name: &str, e: usize, xs: &[&[f32]], rows: usize, cols: usize) -> Vec<Vec<f32>> {
        let t = self.tinfo(name);
        let raw = self.store.raw(t).unwrap();
        let (bs, ts) = t.ty.block_shape().unwrap();
        let per = rows * (cols / bs * ts);
        let eraw = &raw[e * per..(e + 1) * per];
        self.mm_batch_raw(eraw, t.ty, xs, rows, cols)
    }

    fn mm_head_batch(&self, name: &str, h: usize, xs: &[&[f32]], rows: usize, cols: usize) -> Vec<Vec<f32>> {
        let t = self.tinfo(name);
        let raw = self.store.raw(t).unwrap();
        let (bs, ts) = t.ty.block_shape().unwrap();
        let per = rows * (cols / bs * ts);
        let hraw = &raw[h * per..(h + 1) * per];
        self.mm_batch_raw(hraw, t.ty, xs, rows, cols)
    }

    fn mm_heads_fused(&self, name: &str, xs_full: &[&[f32]], nhead: usize, rows: usize, cols: usize) -> Vec<Vec<f32>> {
        let t = self.tinfo(name);
        let raw = self.store.raw(t).unwrap();
        let (bs, ts) = t.ty.block_shape().unwrap();
        let row_bytes = cols / bs * ts;
        let per = rows * row_bytes;
        let k = xs_full.len();
        let q8k = matches!(t.ty, zirkon_gguf::GgmlType::Iq3Xxs | zirkon_gguf::GgmlType::Iq2S | zirkon_gguf::GgmlType::Iq3S | zirkon_gguf::GgmlType::Q5K | zirkon_gguf::GgmlType::Iq2Xxs | zirkon_gguf::GgmlType::Q4K | zirkon_gguf::GgmlType::Q6K | zirkon_gguf::GgmlType::Iq4Xs | zirkon_gguf::GgmlType::Q2K);

        let y8_len = if q8k { cols / 256 * 292 } else { cols / 32 * 34 };
        let mut y8s = vec![0u8; k * nhead * y8_len];
        for i in 0..k {
            for h in 0..nhead {
                let xslice = &xs_full[i][h * cols..(h + 1) * cols];
                let dst = &mut y8s[(i * nhead + h) * y8_len..(i * nhead + h + 1) * y8_len];
                if q8k {
                    crate::simd::quantize_q8_k(xslice, dst);
                } else {
                    crate::simd::quantize_q8_0(xslice, dst);
                }
            }
        }
        let mut outs = vec![0f32; k * nhead * rows];
        let basep = raw.as_ptr() as usize;
        let y8p = y8s.as_ptr() as usize;
        let op = outs.as_mut_ptr() as usize;

        crate::pool::parallel_for(nhead * rows, row_bytes * k.max(1), move |s0, s1| {
            for item in s0..s1 {
                let h = item / rows;
                let r = item % rows;
                let hbase = (basep + h * per) as *const u8;
                let rb = unsafe { std::slice::from_raw_parts(hbase.add(r * row_bytes), row_bytes) };
                let mut u0 = 0;
                while u0 < k {
                    let g = (k - u0).min(4);
                    let mut yus: [&[u8]; 4] = [&[]; 4];
                    for gi in 0..g {
                        yus[gi] = unsafe { std::slice::from_raw_parts((y8p + ((u0 + gi) * nhead + h) * y8_len) as *const u8, y8_len) };
                    }
                    if q8k {
                        let mut buf = [0f32; 4];
                        crate::model::row_dot_shared(t.ty, rb, cols, &yus[..g], &mut buf[..g]);
                        for gi in 0..g {
                            unsafe {
                                *(op as *mut f32).add(((u0 + gi) * nhead + h) * rows + r) = buf[gi];
                            }
                        }
                    } else {
                        for gi in 0..g {
                            let v = crate::simd::matvec_row_fast(t.ty, rb, cols, yus[gi]);
                            unsafe {
                                *(op as *mut f32).add(((u0 + gi) * nhead + h) * rows + r) = v;
                            }
                        }
                    }
                    u0 += g;
                }
            }
        });
        let mut outv: Vec<Vec<f32>> = Vec::with_capacity(k);
        for i in 0..k {
            let mut v = vec![0f32; nhead * rows];
            v.copy_from_slice(&outs[i * nhead * rows..(i + 1) * nhead * rows]);
            outv.push(v);
        }
        outv
    }

    pub fn step_batch(
        &self,
        toks: &[u32],
        state: &mut GlmState,
        dsa: &mut [DsaCache],
        threads: usize,
    ) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let k_batch = toks.len();
        assert!(k_batch >= 1 && k_batch <= 8);
        let mut streams_k: Vec<Vec<Vec<f32>>> = Vec::with_capacity(k_batch);
        for &t in toks {
            let x = prof!(0, self.embed(t));
            let ss: Vec<Vec<f32>> = (0..cfg.hc).map(|_| x.clone()).collect();
            streams_k.push(ss);
        }

        for il in 0..cfg.n_layer {

            let hcs = prof!(1, self.hc_mix_batch(&streams_k, il, "attn"));
            let an = self.f32w(&format!("blk.{il}.attn_norm.weight"));
            let mut xins: Vec<Vec<f32>> = Vec::with_capacity(k_batch);
            let mut posts = Vec::with_capacity(k_batch);
            let mut combs = Vec::with_capacity(k_batch);
            for (cur, post, comb) in hcs {
                xins.push(rms_norm(&cur, &an, cfg.rms_eps));
                posts.push(post);
                combs.push(comb);
            }
            let attn_outs: Vec<Vec<f32>> = if cfg.is_dsa(il) {
                prof!(3, self.dsa_step_batch(&xins, il, dsa, threads))
            } else {
                prof!(2, self.kda_step_batch(&xins, il, state, threads))
            };
            for i in 0..k_batch {
                let ns = prof!(8, hc_post(&attn_outs[i], &streams_k[i], &posts[i], &combs[i], cfg.hc));
                for (d, v) in streams_k[i].iter_mut().zip(ns) {
                    *d = v;
                }
            }

            let hcs2 = prof!(4, self.hc_mix_batch(&streams_k, il, "ffn"));
            let fnw = self.f32w(&format!("blk.{il}.ffn_norm.weight"));
            let mut xins2: Vec<Vec<f32>> = Vec::with_capacity(k_batch);
            let mut posts2 = Vec::with_capacity(k_batch);
            let mut combs2 = Vec::with_capacity(k_batch);
            for (cur, post, comb) in hcs2 {
                xins2.push(rms_norm(&cur, &fnw, cfg.rms_eps));
                posts2.push(post);
                combs2.push(comb);
            }
            let ffn_outs: Vec<Vec<f32>> = if il < cfg.n_dense_lead {
                prof!(5, self.dense_ffn_batch(&xins2, il, threads))
            } else {
                prof!(6, self.moe_ffn_batch(&xins2, il, threads))
            };
            for i in 0..k_batch {
                let ns = prof!(8, hc_post(&ffn_outs[i], &streams_k[i], &posts2[i], &combs2[i], cfg.hc));
                for (d, v) in streams_k[i].iter_mut().zip(ns) {
                    *d = v;
                }
            }
        }

        let onorm = self.f32w("output_norm.weight");
        state.batch_xns.clear();
        let mut xns: Vec<Vec<f32>> = Vec::with_capacity(k_batch);
        for i in 0..k_batch {
            let mut x = vec![0f32; n_embd];
            for s in streams_k[i].iter() {
                for j in 0..n_embd {
                    x[j] += s[j];
                }
            }
            for v in x.iter_mut() {
                *v /= cfg.hc as f32;
            }
            let xn = rms_norm(&x, &onorm, cfg.rms_eps);
            state.batch_xns.push(if postnorm_h() { xn.clone() } else { x });
            xns.push(xn);
        }
        state.h_nextn = state.batch_xns[k_batch - 1].clone();
        state.pos += k_batch;
        let xrefs: Vec<&[f32]> = xns.iter().map(|v| &v[..]).collect();
        prof!(7, self.mm_batch("output.weight", &xrefs, cfg.vocab, n_embd))
    }

    fn dense_ffn_batch(&self, xs: &[Vec<f32>], il: usize, threads: usize) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let xrefs: Vec<&[f32]> = xs.iter().map(|v| &v[..]).collect();
        let gates = prof_detail!(6, self.mm_batch(&format!("blk.{il}.ffn_gate.weight"), &xrefs, cfg.dense_ff, cfg.n_embd));
        let ups = prof_detail!(6, self.mm_batch(&format!("blk.{il}.ffn_up.weight"), &xrefs, cfg.dense_ff, cfg.n_embd));
        let slim = cfg.clamp_shexp.get(il).copied().unwrap_or(0.0);
        let mut hids: Vec<Vec<f32>> = Vec::with_capacity(xs.len());
        for i in 0..xs.len() {
            let mut h = vec![0f32; cfg.dense_ff];
            prof_detail!(7, {
                for j in 0..cfg.dense_ff {
                    h[j] = swiglu_clamp(gates[i][j], ups[i][j], slim);
                }
            });
            hids.push(h);
        }
        let hrefs: Vec<&[f32]> = hids.iter().map(|v| &v[..]).collect();
        let _ = threads;
        prof_detail!(6, self.mm_batch(&format!("blk.{il}.ffn_down.weight"), &hrefs, cfg.n_embd, cfg.dense_ff))
    }

    fn moe_ffn_batch(&self, xs: &[Vec<f32>], il: usize, threads: usize) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let k_batch = xs.len();
        let xrefs: Vec<&[f32]> = xs.iter().map(|v| &v[..]).collect();
        let logits_b = prof_detail!(8, self.mm_batch(&format!("blk.{il}.ffn_gate_inp.weight"), &xrefs, cfg.n_expert, cfg.n_embd));
        let bias = self.f32w(&format!("blk.{il}.exp_probs_b.bias"));
        let mut sel_per: Vec<(Vec<usize>, Vec<f32>)> = Vec::with_capacity(k_batch);
        for i in 0..k_batch {
            let probs: Vec<f32> = logits_b[i].iter().map(|&v| sigmoid(v)).collect();
            let mut sel: Vec<usize> = (0..cfg.n_expert).collect();
            sel.sort_by(|&a, &b| (probs[b] + bias[b]).partial_cmp(&(probs[a] + bias[a])).unwrap());
            let topk = sel[..Self::topk_override(cfg.n_expert_used)].to_vec();
            let wsum: f32 = topk.iter().map(|&e| probs[e]).sum();
            let ws: Vec<f32> = topk.iter().map(|&e| probs[e] / wsum * cfg.expert_scale).collect();
            sel_per.push((topk, ws));
        }
        let mut union: Vec<usize> = Vec::new();
        for (topk, _) in &sel_per {
            for &e in topk {
                if !union.contains(&e) {
                    union.push(e);
                }
            }
        }
        let n_ff = cfg.expert_ff;
        let mut outs: Vec<Vec<f32>> = (0..k_batch).map(|_| vec![0f32; cfg.n_embd]).collect();
        let lim = cfg.clamp_exp.get(il).copied().unwrap_or(0.0);
        if std::env::var("ZK_MOE_STATS").is_ok() && k_batch > 1 {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static UNION_SUM: AtomicUsize = AtomicUsize::new(0);
            static IDEAL_SUM: AtomicUsize = AtomicUsize::new(0);
            static CALLS: AtomicUsize = AtomicUsize::new(0);
            UNION_SUM.fetch_add(union.len(), Ordering::Relaxed);
            IDEAL_SUM.fetch_add(k_batch * cfg.n_expert_used, Ordering::Relaxed);
            let n = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
            if n % 200 == 0 {
                let us = UNION_SUM.load(Ordering::Relaxed) as f64;
                let is_ = IDEAL_SUM.load(Ordering::Relaxed) as f64;
                eprintln!("MOE_STATS union/ideal = {:.3} ({} calls) - traffic ratio vs sequential", us / is_, n);
            }
        }
        let use_wide = std::env::var("ZK_NO_EXPERT_PAR").is_err() && threads > 1;
        if use_wide {
            self.moe_experts_wide(&union, &sel_per, xs, &mut outs, il, lim, threads);
        } else {
        for &e in &union {
            let users: Vec<usize> = (0..k_batch).filter(|&i| sel_per[i].0.contains(&e)).collect();
            if users.is_empty() {
                continue;
            }
            let xu: Vec<&[f32]> = users.iter().map(|&i| &xs[i][..]).collect();
            let gates = prof_detail!(9, self.mm_expert_batch(&format!("blk.{il}.ffn_gate_exps.weight"), e, &xu, n_ff, cfg.n_embd));
            let ups = prof_detail!(9, self.mm_expert_batch(&format!("blk.{il}.ffn_up_exps.weight"), e, &xu, n_ff, cfg.n_embd));
            let mut hids: Vec<Vec<f32>> = Vec::with_capacity(users.len());
            for u in 0..users.len() {
                let mut h = vec![0f32; n_ff];
                for j in 0..n_ff {
                    h[j] = swiglu_clamp(gates[u][j], ups[u][j], lim);
                }
                hids.push(h);
            }
            let hrefs: Vec<&[f32]> = hids.iter().map(|v| &v[..]).collect();
            let downs = prof_detail!(9, self.mm_expert_batch(&format!("blk.{il}.ffn_down_exps.weight"), e, &hrefs, cfg.n_embd, n_ff));
            for (u, &tok_i) in users.iter().enumerate() {
                let rank = sel_per[tok_i].0.iter().position(|&x| x == e).unwrap();
                let w = sel_per[tok_i].1[rank];
                crate::obs::moe_obs_record(il, e, w, &downs[u]);
                for j in 0..cfg.n_embd {
                    outs[tok_i][j] += w * downs[u][j];
                }
            }
        }
        }
        let sg = prof_detail!(11, self.mm_batch(&format!("blk.{il}.ffn_gate_shexp.weight"), &xrefs, n_ff, cfg.n_embd));
        let su = prof_detail!(11, self.mm_batch(&format!("blk.{il}.ffn_up_shexp.weight"), &xrefs, n_ff, cfg.n_embd));
        let slim = cfg.clamp_shexp.get(il).copied().unwrap_or(0.0);
        let mut shs: Vec<Vec<f32>> = Vec::with_capacity(k_batch);
        for i in 0..k_batch {
            let mut sh = vec![0f32; n_ff];
            for j in 0..n_ff {
                sh[j] = swiglu_clamp(sg[i][j], su[i][j], slim);
            }
            shs.push(sh);
        }
        let shrefs: Vec<&[f32]> = shs.iter().map(|v| &v[..]).collect();
        let sds = prof_detail!(11, self.mm_batch(&format!("blk.{il}.ffn_down_shexp.weight"), &shrefs, cfg.n_embd, n_ff));
        for i in 0..k_batch {
            for j in 0..cfg.n_embd {
                outs[i][j] += sds[i][j];
            }
        }
        outs
    }

    fn kda_step_batch(&self, xs: &[Vec<f32>], il: usize, state: &mut GlmState, threads: usize) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let d_inner = cfg.d_inner();
        let hd = cfg.head_dim;
        let nh = cfg.n_head;
        let k_batch = xs.len();
        let xrefs: Vec<&[f32]> = xs.iter().map(|v| &v[..]).collect();

        let fused = prof_detail!(1, self.mm_batch_fused(&[
            (&format!("blk.{il}.attn_q.weight"), d_inner),
            (&format!("blk.{il}.attn_k.weight"), d_inner),
            (&format!("blk.{il}.attn_v.weight"), d_inner),
            (&format!("blk.{il}.ssm_f_a.weight"), hd),
            (&format!("blk.{il}.ssm_beta.weight"), nh),
            (&format!("blk.{il}.ssm_g_a.weight"), hd),
        ], &xrefs, cfg.n_embd));
        let mut fi = fused.into_iter();
        let qps = fi.next().unwrap();
        let kps = fi.next().unwrap();
        let vps = fi.next().unwrap();
        let fas = fi.next().unwrap();
        let betas = fi.next().unwrap();
        let gas = fi.next().unwrap();
        let farefs: Vec<&[f32]> = fas.iter().map(|v| &v[..]).collect();
        let garefs: Vec<&[f32]> = gas.iter().map(|v| &v[..]).collect();
        let fused2 = prof_detail!(1, self.mm_batch_fused_multi(&[
            (&format!("blk.{il}.ssm_f_b.weight"), d_inner, &farefs, hd),
            (&format!("blk.{il}.ssm_g_b.weight"), d_inner, &garefs, hd),
        ]));
        let mut f2i = fused2.into_iter();
        let g1s = f2i.next().unwrap();
        let g2s = f2i.next().unwrap();

        let cw_q = self.f32w(&format!("blk.{il}.ssm_conv1d_q.weight"));
        let cw_k = self.f32w(&format!("blk.{il}.ssm_conv1d_k.weight"));
        let cw_v = self.f32w(&format!("blk.{il}.ssm_conv1d_v.weight"));
        let dtb = self.f32w(&format!("blk.{il}.ssm_dt.bias"));
        let ssm_a = self.f32w(&format!("blk.{il}.ssm_a"));
        let onorm = self.f32w(&format!("blk.{il}.ssm_norm.weight"));

        if state.capture_scan_inputs {
            let si = &mut state.scan_inputs[il];
            si.clear();
            for i in 0..k_batch {
                si.push(KdaScanInput {
                    qp: qps[i].clone(),
                    kp: kps[i].clone(),
                    vp: vps[i].clone(),
                    g1pre: g1s[i].clone(),
                    beta_pre: betas[i].clone(),
                });
            }
        }
        let mut gateds: Vec<Vec<f32>> = Vec::with_capacity(k_batch);
        for i in 0..k_batch {
            let mut q = conv1d_step(&mut state.conv_q[il], &qps[i], &cw_q, cfg.d_conv);
            let mut kk = conv1d_step(&mut state.conv_k[il], &kps[i], &cw_k, cfg.d_conv);
            let v = conv1d_step(&mut state.conv_v[il], &vps[i], &cw_v, cfg.d_conv);
            let mut g1 = g1s[i].clone();
            for j in 0..d_inner {
                g1[j] += dtb[j];
            }
            for h in 0..nh {
                let a = ssm_a[h];
                for j in 0..hd {
                    let idx = h * hd + j;
                    g1[idx] = sigmoid(-(g1[idx] * a)) * cfg.gate_lower_bound;
                }
            }
            let mut beta = betas[i].clone();
            for b in beta.iter_mut() {
                *b = sigmoid(*b);
            }
            l2_norm_head(&mut q, hd, 1e-6);
            l2_norm_head(&mut kk, hd, 1e-6);
            let mut scan_out = vec![0f32; d_inner];
            prof_detail!(2, kda_step_threaded(&mut state.ssm[il], &q, &kk, &v, &g1, &beta, nh, hd, &mut scan_out, threads));
            let g2 = &g2s[i];
            let mut gated = vec![0f32; d_inner];
            for h in 0..nh {
                let seg = &scan_out[h * hd..(h + 1) * hd];
                let n = rms_norm(seg, &onorm, cfg.rms_eps);
                for j in 0..hd {
                    let idx = h * hd + j;
                    gated[idx] = n[j] * sigmoid(g2[idx]);
                }
            }
            gateds.push(gated);
        }
        let grefs: Vec<&[f32]> = gateds.iter().map(|v| &v[..]).collect();
        self.mm_batch(&format!("blk.{il}.attn_output.weight"), &grefs, cfg.n_embd, d_inner)
    }

    fn dsa_step_batch(&self, xs: &[Vec<f32>], il: usize, dsa: &mut [DsaCache], threads: usize) -> Vec<Vec<f32>> {
        let _ = threads;
        let preps = self.dsa_prepare_batch(xs, il);
        let base = dsa[il].latents.len();
        {
            let cache = &mut dsa[il];
            for prep in &preps {
                self.dsa_append(il, cache, prep);
            }
        }
        let cache_ref = &dsa[il];
        let caches = vec![cache_ref; preps.len()];
        let end_lens: Vec<usize> = (0..preps.len()).map(|i| base + i + 1).collect();
        self.dsa_finish_batch(&preps, il, &caches, &end_lens)
    }

    fn dsa_step_ms(&self, xs: &[Vec<f32>], il: usize, lanes: &mut [&mut MsState], threads: usize) -> Vec<Vec<f32>> {
        let _ = threads;
        let preps = self.dsa_prepare_batch(xs, il);
        let mut end_lens = Vec::with_capacity(preps.len());
        for (i, lane) in lanes.iter_mut().enumerate() {
            end_lens.push(lane.dsa[il].latents.len() + 1);
            self.dsa_append(il, &mut lane.dsa[il], &preps[i]);
        }
        let caches: Vec<&DsaCache> = lanes.iter().map(|lane| &lane.dsa[il]).collect();
        self.dsa_finish_batch(&preps, il, &caches, &end_lens)
    }

    pub fn kda_replay_position(&self, il: usize, input: &KdaScanInput, state: &mut GlmState, threads: usize) {
        let cfg = &self.cfg;
        let d_inner = cfg.d_inner();
        let hd = cfg.head_dim;
        let nh = cfg.n_head;
        let cw_q = self.f32w(&format!("blk.{il}.ssm_conv1d_q.weight"));
        let cw_k = self.f32w(&format!("blk.{il}.ssm_conv1d_k.weight"));
        let cw_v = self.f32w(&format!("blk.{il}.ssm_conv1d_v.weight"));
        let dtb = self.f32w(&format!("blk.{il}.ssm_dt.bias"));
        let ssm_a = self.f32w(&format!("blk.{il}.ssm_a"));
        let mut q = conv1d_step(&mut state.conv_q[il], &input.qp, &cw_q, cfg.d_conv);
        let mut kk = conv1d_step(&mut state.conv_k[il], &input.kp, &cw_k, cfg.d_conv);
        let v = conv1d_step(&mut state.conv_v[il], &input.vp, &cw_v, cfg.d_conv);
        let mut g1 = input.g1pre.clone();
        for j in 0..d_inner {
            g1[j] += dtb[j];
        }
        for h in 0..nh {
            let a = ssm_a[h];
            for j in 0..hd {
                let idx = h * hd + j;
                g1[idx] = sigmoid(-(g1[idx] * a)) * cfg.gate_lower_bound;
            }
        }
        let mut beta = input.beta_pre.clone();
        for b in beta.iter_mut() {
            *b = sigmoid(*b);
        }
        l2_norm_head(&mut q, hd, 1e-6);
        l2_norm_head(&mut kk, hd, 1e-6);
        let mut scan_out = vec![0f32; d_inner];
        prof_detail!(2, kda_step_threaded(&mut state.ssm[il], &q, &kk, &v, &g1, &beta, nh, hd, &mut scan_out, threads));
    }
}

pub struct MsState {
    pub glm: GlmState,
    pub dsa: Vec<DsaCache>,
}

impl MsState {
    pub fn new(cfg: &GlmConfig) -> Self {
        MsState {
            glm: GlmState::new(cfg),
            dsa: (0..cfg.n_layer).map(|_| DsaCache::new()).collect(),
        }
    }
}

impl<'a> Glm<'a> {

    pub fn step_ms(&self, toks: &[u32], lanes: &mut [&mut MsState], threads: usize) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let k_batch = toks.len();
        assert!(k_batch >= 1 && k_batch <= 32);
        assert_eq!(lanes.len(), k_batch);
        let mut streams_k: Vec<Vec<Vec<f32>>> = Vec::with_capacity(k_batch);
        for &t in toks {
            let x = prof!(0, self.embed(t));
            let ss: Vec<Vec<f32>> = (0..cfg.hc).map(|_| x.clone()).collect();
            streams_k.push(ss);
        }

        for il in 0..cfg.n_layer {

            let hcs = prof!(1, self.hc_mix_batch(&streams_k, il, "attn"));
            let an = self.f32w(&format!("blk.{il}.attn_norm.weight"));
            let mut xins: Vec<Vec<f32>> = Vec::with_capacity(k_batch);
            let mut posts = Vec::with_capacity(k_batch);
            let mut combs = Vec::with_capacity(k_batch);
            for (cur, post, comb) in hcs {
                xins.push(rms_norm(&cur, &an, cfg.rms_eps));
                posts.push(post);
                combs.push(comb);
            }
            let attn_outs: Vec<Vec<f32>> = if cfg.is_dsa(il) {
                prof!(3, self.dsa_step_ms(&xins, il, lanes, threads))
            } else {
                prof!(2, self.kda_step_ms(&xins, il, lanes, threads))
            };
            for i in 0..k_batch {
                let ns = prof!(8, hc_post(&attn_outs[i], &streams_k[i], &posts[i], &combs[i], cfg.hc));
                for (d, v) in streams_k[i].iter_mut().zip(ns) {
                    *d = v;
                }
            }

            let hcs2 = prof!(4, self.hc_mix_batch(&streams_k, il, "ffn"));
            let fnw = self.f32w(&format!("blk.{il}.ffn_norm.weight"));
            let mut xins2: Vec<Vec<f32>> = Vec::with_capacity(k_batch);
            let mut posts2 = Vec::with_capacity(k_batch);
            let mut combs2 = Vec::with_capacity(k_batch);
            for (cur, post, comb) in hcs2 {
                xins2.push(rms_norm(&cur, &fnw, cfg.rms_eps));
                posts2.push(post);
                combs2.push(comb);
            }
            let ffn_outs: Vec<Vec<f32>> = if il < cfg.n_dense_lead {
                prof!(5, self.dense_ffn_batch(&xins2, il, threads))
            } else {
                prof!(6, self.moe_ffn_batch(&xins2, il, threads))
            };
            for i in 0..k_batch {
                let ns = prof!(8, hc_post(&ffn_outs[i], &streams_k[i], &posts2[i], &combs2[i], cfg.hc));
                for (d, v) in streams_k[i].iter_mut().zip(ns) {
                    *d = v;
                }
            }
        }

        let onorm = self.f32w("output_norm.weight");
        let mut xns: Vec<Vec<f32>> = Vec::with_capacity(k_batch);
        let mut pre_post: Vec<(Vec<f32>, Vec<f32>)> = Vec::with_capacity(k_batch);
        for i in 0..k_batch {
            let mut x = vec![0f32; n_embd];
            for s in streams_k[i].iter() {
                for j in 0..n_embd {
                    x[j] += s[j];
                }
            }
            for v in x.iter_mut() {
                *v /= cfg.hc as f32;
            }
            let xn = rms_norm(&x, &onorm, cfg.rms_eps);
            pre_post.push((x, xn.clone()));
            xns.push(xn);
        }
        for (i, lane) in lanes.iter_mut().enumerate() {
            let (x, xn) = &pre_post[i];
            lane.glm.h_nextn = if postnorm_h() { xn.clone() } else { x.clone() };
            lane.glm.pos += 1;
        }
        let xrefs: Vec<&[f32]> = xns.iter().map(|v| &v[..]).collect();
        prof!(7, self.mm_batch("output.weight", &xrefs, cfg.vocab, n_embd))
    }

    fn kda_step_ms(&self, xs: &[Vec<f32>], il: usize, lanes: &mut [&mut MsState], threads: usize) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let d_inner = cfg.d_inner();
        let hd = cfg.head_dim;
        let nh = cfg.n_head;
        let k_batch = xs.len();
        let xrefs: Vec<&[f32]> = xs.iter().map(|v| &v[..]).collect();

        let fused = prof_detail!(1, self.mm_batch_fused(&[
            (&format!("blk.{il}.attn_q.weight"), d_inner),
            (&format!("blk.{il}.attn_k.weight"), d_inner),
            (&format!("blk.{il}.attn_v.weight"), d_inner),
            (&format!("blk.{il}.ssm_f_a.weight"), hd),
            (&format!("blk.{il}.ssm_beta.weight"), nh),
            (&format!("blk.{il}.ssm_g_a.weight"), hd),
        ], &xrefs, cfg.n_embd));
        let mut fi = fused.into_iter();
        let qps = fi.next().unwrap();
        let kps = fi.next().unwrap();
        let vps = fi.next().unwrap();
        let fas = fi.next().unwrap();
        let betas = fi.next().unwrap();
        let gas = fi.next().unwrap();
        let farefs: Vec<&[f32]> = fas.iter().map(|v| &v[..]).collect();
        let garefs: Vec<&[f32]> = gas.iter().map(|v| &v[..]).collect();
        let fused2 = prof_detail!(1, self.mm_batch_fused_multi(&[
            (&format!("blk.{il}.ssm_f_b.weight"), d_inner, &farefs, hd),
            (&format!("blk.{il}.ssm_g_b.weight"), d_inner, &garefs, hd),
        ]));
        let mut f2i = fused2.into_iter();
        let g1s = f2i.next().unwrap();
        let g2s = f2i.next().unwrap();

        let cw_q = self.f32w(&format!("blk.{il}.ssm_conv1d_q.weight"));
        let cw_k = self.f32w(&format!("blk.{il}.ssm_conv1d_k.weight"));
        let cw_v = self.f32w(&format!("blk.{il}.ssm_conv1d_v.weight"));
        let dtb = self.f32w(&format!("blk.{il}.ssm_dt.bias"));
        let ssm_a = self.f32w(&format!("blk.{il}.ssm_a"));
        let onorm = self.f32w(&format!("blk.{il}.ssm_norm.weight"));

        let mut qs: Vec<Vec<f32>> = (0..k_batch).map(|_| Vec::new()).collect();
        let mut kks: Vec<Vec<f32>> = (0..k_batch).map(|_| Vec::new()).collect();
        let mut vvs: Vec<Vec<f32>> = (0..k_batch).map(|_| Vec::new()).collect();
        let mut g1v: Vec<Vec<f32>> = (0..k_batch).map(|_| Vec::new()).collect();
        let mut bts: Vec<Vec<f32>> = (0..k_batch).map(|_| Vec::new()).collect();
        let mut ssm_ptrs: Vec<usize> = vec![0usize; k_batch];
        {
            let qp = qs.as_mut_ptr() as usize;
            let kp = kks.as_mut_ptr() as usize;
            let vp = vvs.as_mut_ptr() as usize;
            let gp = g1v.as_mut_ptr() as usize;
            let bp = bts.as_mut_ptr() as usize;
            let sp = ssm_ptrs.as_mut_ptr() as usize;
            let qps = &qps;
            let kps = &kps;
            let vps = &vps;
            let g1s = &g1s;
            let betas = &betas;
            let lanes_ptr = lanes.as_mut_ptr() as usize;
            crate::pool::parallel_for(k_batch, 1, move |s0, s1| {
                for i in s0..s1 {
                    let lane = unsafe { &mut *(lanes_ptr as *mut &mut MsState).add(i) };
                    let st = &mut lane.glm;
                    let mut q = conv1d_step(&mut st.conv_q[il], &qps[i], &cw_q, cfg.d_conv);
                    let mut kk = conv1d_step(&mut st.conv_k[il], &kps[i], &cw_k, cfg.d_conv);
                    let v = conv1d_step(&mut st.conv_v[il], &vps[i], &cw_v, cfg.d_conv);
                    let mut g1 = g1s[i].clone();
                    for j in 0..d_inner {
                        g1[j] += dtb[j];
                    }
                    for h in 0..nh {
                        let a = ssm_a[h];
                        for j in 0..hd {
                            let idx = h * hd + j;
                            g1[idx] = sigmoid(-(g1[idx] * a)) * cfg.gate_lower_bound;
                        }
                    }
                    let mut beta = betas[i].clone();
                    for b in beta.iter_mut() {
                        *b = sigmoid(*b);
                    }
                    l2_norm_head(&mut q, hd, 1e-6);
                    l2_norm_head(&mut kk, hd, 1e-6);
                    unsafe {
                        *(sp as *mut usize).add(i) = st.ssm[il].as_mut_ptr() as usize;
                        *(qp as *mut Vec<f32>).add(i) = q;
                        *(kp as *mut Vec<f32>).add(i) = kk;
                        *(vp as *mut Vec<f32>).add(i) = v;
                        *(gp as *mut Vec<f32>).add(i) = g1;
                        *(bp as *mut Vec<f32>).add(i) = beta;
                    }
                }
            });
        }

        let mut scan_outs = vec![0f32; k_batch * d_inner];
        {
            let qp: Vec<usize> = qs.iter().map(|v| v.as_ptr() as usize).collect();
            let kp: Vec<usize> = kks.iter().map(|v| v.as_ptr() as usize).collect();
            let vp: Vec<usize> = vvs.iter().map(|v| v.as_ptr() as usize).collect();
            let gp: Vec<usize> = g1v.iter().map(|v| v.as_ptr() as usize).collect();
            let bp: Vec<usize> = bts.iter().map(|v| v.as_ptr() as usize).collect();
            let sop = scan_outs.as_mut_ptr() as usize;
            let spp = ssm_ptrs.clone();
            let per_head = hd * hd * 4 * 3;
            prof_detail!(2, {
                crate::pool::parallel_for(k_batch * nh, per_head, move |s0, s1| {
                    for idx in s0..s1 {
                        let lane = idx / nh;
                        let h = idx % nh;
                        let state = unsafe { std::slice::from_raw_parts_mut(spp[lane] as *mut f32, nh * hd * hd) };
                        let q = unsafe { std::slice::from_raw_parts(qp[lane] as *const f32, d_inner) };
                        let kk = unsafe { std::slice::from_raw_parts(kp[lane] as *const f32, d_inner) };
                        let v = unsafe { std::slice::from_raw_parts(vp[lane] as *const f32, d_inner) };
                        let g = unsafe { std::slice::from_raw_parts(gp[lane] as *const f32, d_inner) };
                        let b = unsafe { std::slice::from_raw_parts(bp[lane] as *const f32, nh) };
                        let out = unsafe { std::slice::from_raw_parts_mut((sop + lane * d_inner * 4) as *mut f32, d_inner) };
                        kda_step_range(state, q, kk, v, g, b, nh, hd, out, h, h + 1);
                    }
                });
            });
        }

        let mut gateds: Vec<Vec<f32>> = (0..k_batch).map(|_| Vec::new()).collect();
        {
            let gtp = gateds.as_mut_ptr() as usize;
            let sop = scan_outs.as_ptr() as usize;
            let g2p: Vec<usize> = g2s.iter().map(|v| v.as_ptr() as usize).collect();
            let onormp = onorm.as_ptr() as usize;
            crate::pool::parallel_for(k_batch, 1, move |s0, s1| {
                for i in s0..s1 {
                    let scan_out = unsafe { std::slice::from_raw_parts((sop + i * d_inner * 4) as *const f32, d_inner) };
                    let g2 = unsafe { std::slice::from_raw_parts(g2p[i] as *const f32, d_inner) };
                    let onorm = unsafe { std::slice::from_raw_parts(onormp as *const f32, d_inner) };
                    let mut gated = vec![0f32; d_inner];
                    for h in 0..nh {
                        let seg = &scan_out[h * hd..(h + 1) * hd];
                        let n = rms_norm(seg, onorm, cfg.rms_eps);
                        for j in 0..hd {
                            let idx = h * hd + j;
                            gated[idx] = n[j] * sigmoid(g2[idx]);
                        }
                    }
                    unsafe { *(gtp as *mut Vec<f32>).add(i) = gated };
                }
            });
        }
        let grefs: Vec<&[f32]> = gateds.iter().map(|v| &v[..]).collect();
        self.mm_batch(&format!("blk.{il}.attn_output.weight"), &grefs, cfg.n_embd, d_inner)
    }
}

pub struct GlmCheckpoint {
    conv_q: Vec<Vec<f32>>,
    conv_k: Vec<Vec<f32>>,
    conv_v: Vec<Vec<f32>>,
    ssm: Vec<Vec<f32>>,
    pos: usize,
    h_nextn: Vec<f32>,
    dsa_lens: Vec<(usize, usize, usize, usize)>,
}

impl GlmState {
    pub fn checkpoint(&self, dsa: &[DsaCache]) -> GlmCheckpoint {
        GlmCheckpoint {
            conv_q: self.conv_q.clone(),
            conv_k: self.conv_k.clone(),
            conv_v: self.conv_v.clone(),
            ssm: self.ssm.clone(),
            pos: self.pos,
            h_nextn: self.h_nextn.clone(),
            dsa_lens: dsa.iter().map(|c| (c.latents.len(), c.ik.len(), c.ig.len(), c.pooled.len())).collect(),
        }
    }

    pub fn restore(&mut self, ckpt: &GlmCheckpoint, dsa: &mut [DsaCache]) {
        self.restore_dsa_keep(ckpt, dsa, 0);
    }

    pub fn restore_dsa_keep(&mut self, ckpt: &GlmCheckpoint, dsa: &mut [DsaCache], keep_extra: usize) {
        self.conv_q.clone_from(&ckpt.conv_q);
        self.conv_k.clone_from(&ckpt.conv_k);
        self.conv_v.clone_from(&ckpt.conv_v);
        self.ssm.clone_from(&ckpt.ssm);
        self.pos = ckpt.pos;
        self.h_nextn.clone_from(&ckpt.h_nextn);
        for (c, &(nl, ni, ng, _np)) in dsa.iter_mut().zip(ckpt.dsa_lens.iter()) {
            c.latents.truncate(nl + keep_extra);
            c.ik.truncate(ni + keep_extra);
            c.ig.truncate(ng + keep_extra);

            c.pooled.truncate((nl + keep_extra) / 4);
        }
    }
}

impl DsaCache {

    pub fn truncate_all(&mut self, len: usize) {
        self.latents.truncate(len);
        self.ik.truncate(len);
        self.ig.truncate(len);

        self.pooled.truncate(len / 4);
    }
}
