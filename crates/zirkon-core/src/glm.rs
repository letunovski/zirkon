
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

