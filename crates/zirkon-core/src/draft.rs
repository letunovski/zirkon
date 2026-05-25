
use crate::model::rms_norm_inplace;
use crate::model::KvCache;
use crate::store::WeightStore;

pub struct DraftModel<'a> {
    pub store: &'a WeightStore,

    pub qw: std::collections::HashMap<String, (Vec<u8>, usize, usize, bool)>,
    pub n_embd: usize,
    pub n_backbone: usize,
    pub n_head: usize,
    pub hd_swa: usize,
    pub hd_full: usize,
    pub kv_swa: usize,
    pub kv_full: usize,
    pub eps: f32,
    pub rope_base_swa: f32,
    pub sliding_window: usize,
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (x * 0.7978845608028654 * (1.0 + 0.044715 * x * x)).tanh())
}

impl<'a> DraftModel<'a> {
    pub fn new(store: &'a WeightStore) -> Self {
        let mut qw = std::collections::HashMap::new();
        let names = [
            "nextn.pre_projection.weight",
            "nextn.post_projection.weight",
            "token_embd.weight",
        ];
        let mut all: Vec<String> = names.iter().map(|s| s.to_string()).collect();
        for il in 0..4 {
            for t in ["attn_q", "attn_output", "ffn_gate", "ffn_up", "ffn_down"] {
                all.push(format!("blk.{il}.{t}.weight"));
            }
        }

        let use_q4 = std::env::var("ZK_DRAFTQ4").is_ok();
        let use_bf16 = std::env::var("ZK_DRAFTBF16").is_ok();
        let use_q8 = !use_q4 && !use_bf16;
        for name in all {
            if !use_q4 && !use_q8 {
                break;
            }
            let t = store.get(&name).unwrap_or_else(|| panic!("missing {name}"));
            let raw = store.raw(t).unwrap();
            let n_in = t.dims[0] as usize;
            let n_out = if t.dims.len() > 1 { t.dims[1] as usize } else { 1 };

            let this_q8 = if name == "token_embd.weight" && std::env::var("ZK_DRAFTEMBQ4").is_ok() {
                false
            } else {
                use_q8
            };
            let row_b = n_in / 32 * if this_q8 { 34 } else { 18 };
            let mut q = vec![0u8; n_out * row_b];

            let qptr = q.as_mut_ptr() as usize;
            let rptr = raw.as_ptr() as usize;
            crate::pool::parallel_for(n_out, n_in * 2, |r0, r1| {
                let mut buf = vec![0f32; n_in];
                for r in r0..r1 {
                    let row = unsafe { (rptr + r * n_in * 2) as *const u16 };
                    for i in 0..n_in {
                        let bits = unsafe { *row.add(i) } as u32;
                        buf[i] = f32::from_bits(bits << 16);
                    }
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((qptr + r * row_b) as *mut u8, row_b)
                    };
                    if this_q8 {
                        crate::simd::quantize_q8_0_row(&buf, dst);
                    } else {
                        crate::simd::quantize_q4_0_row(&buf, dst);
                    }
                }
            });
            qw.insert(name.clone(), (q, n_out, n_in, this_q8));
        }
        DraftModel {
            store,
            qw,
            n_embd: 1024,
            n_backbone: 2816,
            n_head: 16,
            hd_swa: 256,
            hd_full: 512,
            kv_swa: 8,
            kv_full: 2,
            eps: 1e-6,
            rope_base_swa: 10000.0,
            sliding_window: 1024,
        }
    }

    fn rows_of(&self, name: &str) -> usize {
        if let Some((_, rows, _, _)) = self.qw.get(name) {
            return *rows;
        }
        self.bf16raw(name).1
    }

    fn qmatvec(&self, name: &str, x: &[f32], out: &mut [f32]) {
        if let Some((q, rows, cols, is_q8)) = self.qw.get(name) {
            if *is_q8 {
                crate::simd::matvec_q8(q, *rows, *cols, x, out);
            } else {
                crate::simd::matvec_q4(q, *rows, *cols, x, out);
            }
            return;
        }
        let (raw, rows, n) = self.bf16raw(name);
        crate::simd::matvec_bf16(raw, rows, n, x, out);
    }

    fn bf16raw(&self, name: &str) -> (&'a [u8], usize, usize) {

        let t = self.store.get(name).unwrap_or_else(|| panic!("missing tensor {name}"));
        let raw = self.store.raw(t).unwrap();
        let n_in = t.dims[0] as usize;
        let n_out = if t.dims.len() > 1 { t.dims[1] as usize } else { 1 };
        (raw, n_out, n_in)
    }

    fn f32vec(&self, name: &str) -> Vec<f32> {
        let t = self.store.get(name).unwrap_or_else(|| panic!("missing {name}"));
        let raw = self.store.raw(t).unwrap();
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn rope(&self, head: &mut [f32], pos: usize, freq_base: f32, rope_freqs: Option<&[f32]>) {
        let hd = head.len();
        let half = hd / 2;
        for i in 0..half {
            let base = 1.0 / freq_base.powf(2.0 * i as f32 / hd as f32);
            let freq = match rope_freqs {
                Some(rf) => base / rf.get(i).copied().unwrap_or(1.0),
                None => base,
            };
            let angle = pos as f32 * freq;
            let (sin, cos) = angle.sin_cos();
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos - x1 * sin;
            head[i + half] = x0 * sin + x1 * cos;
        }
    }

    pub fn forward(
        &self,
        tok_embd_scaled: &[f32],
        h_in: &[f32],
        pos: usize,
        kv28: &KvCache,
        kv29: &KvCache,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut xh = Vec::with_capacity(2 * self.n_backbone);
        xh.extend_from_slice(tok_embd_scaled);
        xh.extend_from_slice(h_in);
        let mut cur = vec![0f32; self.n_embd];
        self.qmatvec("nextn.pre_projection.weight", &xh, &mut cur);

        for il in 0..4 {
            let __t = std::time::Instant::now();
            cur = self.forward_layer(cur, il, pos, kv28, kv29);
            if std::env::var("ZK_DRAFTPROF").is_ok() {
                eprintln!("layer{il}: {:.2}ms", __t.elapsed().as_secs_f32() * 1000.0);
            }
        }

        let onorm = self.f32vec("output_norm.weight");
        rms_norm_inplace(&mut cur, Some(&onorm), self.eps);

        let vocab = 262144usize;
        let mut logits = vec![f32::NEG_INFINITY; vocab];
        let __t = std::time::Instant::now();

        let vlimit: usize = std::env::var("ZK_DRAFTVOCAB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(65536)
            .min(vocab);
        if let Some((q, rows, cols, is_q8)) = self.qw.get("token_embd.weight") {
            let rows = (*rows).min(vlimit);
            if *is_q8 {
                crate::simd::matvec_q8(q, rows, *cols, &cur, &mut logits[..rows]);
            } else {
                crate::simd::matvec_q4(q, rows, *cols, &cur, &mut logits[..rows]);
            }
        } else {
            let (raw, rows, n) = self.bf16raw("token_embd.weight");
            let rows = rows.min(vlimit);
            crate::simd::matvec_bf16(raw, rows, n, &cur, &mut logits[..rows]);
        }
        if std::env::var("ZK_DRAFTPROF").is_ok() {
            eprintln!("logits matvec: {:.2}ms", __t.elapsed().as_secs_f32() * 1000.0);
        }

        let mut h_next = vec![0f32; self.n_backbone];
        self.qmatvec("nextn.post_projection.weight", &cur, &mut h_next);

        (logits, h_next)
    }

    fn forward_layer(
        &self,
        inp: Vec<f32>,
        il: usize,
        pos: usize,
        kv28: &KvCache,
        kv29: &KvCache,
    ) -> Vec<f32> {
        let swa = il < 3;
        let hd = if swa { self.hd_swa } else { self.hd_full };
        let n_kv = if swa { self.kv_swa } else { self.kv_full };
        let kv_cache = if swa { kv28 } else { kv29 };
        let n_embd = self.n_embd;

        let attn_norm = self.f32vec(&format!("blk.{il}.attn_norm.weight"));
        let mut xn = inp.clone();
        rms_norm_inplace(&mut xn, Some(&attn_norm), self.eps);

        let qname = format!("blk.{il}.attn_q.weight");
        let q_rows = self.rows_of(&qname);
        let mut q = vec![0f32; q_rows];
        self.qmatvec(&qname, &xn, &mut q);

        let qn = self.f32vec(&format!("blk.{il}.attn_q_norm.weight"));
        let freq_base = if swa { self.rope_base_swa } else { 1e6f32 };
        let rf;
        let rope_freqs = if swa {
            None
        } else {
            rf = self.f32vec("rope_freqs.weight");
            Some(&rf[..])
        };
        for h in 0..self.n_head {
            let head = &mut q[h * hd..(h + 1) * hd];
            rms_norm_inplace(head, Some(&qn), self.eps);
            self.rope(head, pos, freq_base, rope_freqs);
        }

        let group = self.n_head / n_kv;
        let cache_len = kv_cache.len;
        let mut attn_out = vec![0f32; self.n_head * hd];
        {
            let out_ptr = attn_out.as_mut_ptr() as usize;
            let q_ref = &q;
            let sw = self.sliding_window;
            crate::pool::pool().run(self.n_head, 1, |t0, t1| {
                for hh in t0..t1 {
                    let kvh = hh / group;
                    let q_head = &q_ref[hh * hd..(hh + 1) * hd];
                    let mut scores = Vec::with_capacity(cache_len.min(2048));
                    let t_start = if swa && pos + 1 > sw { pos + 1 - sw } else { 0 };
                    if kv_cache.fp16 {
                        for t in t_start..cache_len {
                            let kk = kv_cache.k16_at(kvh, t);
                            let dot: f32 = unsafe { crate::simd::fdot_avx2_f16(q_head, kk) };
                            scores.push((t, dot));
                        }
                    } else {
                        for t in t_start..cache_len {
                            let kk = kv_cache.k_at(kvh, t);
                            let dot: f32 = unsafe { crate::simd::fdot_avx2(q_head, kk) };
                            scores.push((t, dot));
                        }
                    }
                    if scores.is_empty() {
                        continue;
                    }
                    let max = scores
                        .iter()
                        .map(|(_, sc)| *sc)
                        .fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0;
                    let mut weights = Vec::with_capacity(scores.len());
                    for (t, sc) in &scores {
                        let e = (sc - max).exp();
                        weights.push((*t, e));
                        sum += e;
                    }
                    let head_slice = unsafe {
                        std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(hh * hd), hd)
                    };
                    if kv_cache.fp16 {
                        for (t, w) in weights {
                            let vv = kv_cache.v16_at(kvh, t);
                            unsafe { crate::simd::fsacc_avx2_f16(head_slice, vv, w / sum) };
                        }
                    } else {
                        for (t, w) in weights {
                            let vv = kv_cache.v_at(kvh, t);
                            unsafe { crate::simd::fsacc_avx2(head_slice, vv, w / sum) };
                        }
                    }
                }
            });
        }

        let mut proj = vec![0f32; n_embd];
        self.qmatvec(&format!("blk.{il}.attn_output.weight"), &attn_out, &mut proj);

        let apn = self.f32vec(&format!("blk.{il}.post_attention_norm.weight"));
        rms_norm_inplace(&mut proj, Some(&apn), self.eps);
        let attn_res: Vec<f32> = inp.iter().zip(proj.iter()).map(|(a, b)| a + b).collect();

        let ffn_norm = self.f32vec(&format!("blk.{il}.ffn_norm.weight"));
        let mut fx = attn_res.clone();
        rms_norm_inplace(&mut fx, Some(&ffn_norm), self.eps);

        let gname = format!("blk.{il}.ffn_gate.weight");
        let uname = format!("blk.{il}.ffn_up.weight");
        let gate_rows = self.rows_of(&gname);
        let mut gate = vec![0f32; gate_rows];
        let mut up = vec![0f32; gate_rows];
        self.qmatvec(&gname, &fx, &mut gate);
        self.qmatvec(&uname, &fx, &mut up);

        let mut act = vec![0f32; gate.len()];
        for i in 0..act.len() {
            act[i] = gelu(gate[i]) * up[i];
        }

        let mut fout = vec![0f32; n_embd];
        self.qmatvec(&format!("blk.{il}.ffn_down.weight"), &act, &mut fout);

        let fpn = self.f32vec(&format!("blk.{il}.post_ffw_norm.weight"));
        rms_norm_inplace(&mut fout, Some(&fpn), self.eps);
        let mut out: Vec<f32> = attn_res.iter().zip(fout.iter()).map(|(a, b)| a + b).collect();

        let sc = self.f32vec(&format!("blk.{il}.layer_output_scale.weight"));
        let scale = sc[0];
        for v in out.iter_mut() {
            *v *= scale;
        }
        out
    }
}
