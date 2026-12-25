
use zirkon_core::glm::{DsaCache, Glm, GlmState};
use zirkon_core::glmtok::GlmTokenizer;
use zirkon_core::store::WeightStore;

fn main() {
    let batch1 = std::env::var("ZK_SEQ_DECODE").is_err();
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).cloned().unwrap_or_else(|| {
        "C:/Users/alpaca/models/glm53/hf/UD-IQ2_XXS/GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00004.gguf".into()
    });
    let threads = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    zirkon_core::pool::set_thread_count(threads);
    let max_tokens = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(32usize);
    let prompt_text = args
        .get(4)
        .cloned()
        .unwrap_or_else(|| "The capital of France is".into());

    eprintln!("discovering shards for {path}");
    let shards = WeightStore::discover_shards(&path);
    let refs: Vec<&str> = shards.iter().map(|s| s.as_str()).collect();
    let mut store_mut = WeightStore::open_shards(&refs).expect("open shards");
    zirkon_core::numa::maybe_numa_copy(&mut store_mut, 288);
    let store: &'static WeightStore = Box::leak(Box::new(store_mut));
    eprintln!("store open: {} tensors", store.merged.len());

    let tok = GlmTokenizer::from_gguf(&store.gguf);
    let model = Glm::new(store);
    let cfg = &model.cfg;
    eprintln!("cfg: {} layers, embd {}, vocab {}", cfg.n_layer, cfg.n_embd, cfg.vocab);

    let ids = tok.encode(&prompt_text, false);
    eprintln!("prompt ids: {ids:?}");

    let mut state = GlmState::new(cfg);
    let mut dsa: Vec<DsaCache> = (0..cfg.n_layer).map(|_| DsaCache::new()).collect();
    let mut streams = vec![vec![0f32; cfg.n_embd]; cfg.hc];

    let t0 = std::time::Instant::now();
    let mut pending: Option<u32> = None;

    let n_chunks = ids.len().div_ceil(8);
    for (ci, chunk) in ids.chunks(8).enumerate() {
        let lgs = model.step_batch(chunk, &mut state, &mut dsa, threads);
        if ci + 1 == n_chunks {
            let lg = &lgs[chunk.len() - 1];
            let best = lg.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            if std::env::var("ZK_LOGITS").is_ok() {
                let bytes: Vec<u8> = lg.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write("zklogits0.f32", bytes).ok();
            }
            if std::env::var("ZK_TOP5").is_ok() {
                let mut idx: Vec<usize> = (0..lg.len()).collect();
                idx.select_nth_unstable_by(4, |a, b| lg[*b].partial_cmp(&lg[*a]).unwrap());
                let mut top: Vec<(usize, f32)> = idx[..5.min(idx.len())].iter().map(|&i| (i, lg[i])).collect();
                top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                eprint!("ZK_TOP5_PREFILL:");
                for (i, v) in &top {
                    eprint!(" {}:{:.4}", i, v);
                }
                eprintln!();
            }
            pending = Some(best as u32);
        }
        if ci % 2 == 0 {
            eprintln!("prefill {}/{} ({:.1}ms)", (ci * 8).min(ids.len()), ids.len(), t0.elapsed().as_secs_f64() * 1000.0);
        }
    }
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!("prefill done: {:.0}ms ({} tokens)", prefill_ms, ids.len());

    let mut gen_ids: Vec<u32> = Vec::new();
    let td = std::time::Instant::now();
    for step_i in 0..max_tokens {
        let cur = pending.unwrap();
        if cur == tok.eos {
            break;
        }
        gen_ids.push(cur);
        let lg = if batch1 {
            model.step_batch(&[cur], &mut state, &mut dsa, threads).into_iter().next().unwrap()
        } else {
            model.step(cur, &mut state, &mut dsa, &mut streams, threads)
        };
        let best = lg.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        if std::env::var("ZK_LOGITS").is_ok() {
            let bytes: Vec<u8> = lg.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(format!("zklogits{}.f32", step_i + 1), bytes).ok();
        }
        if std::env::var("ZK_TOP5").is_ok() {
            let mut idx: Vec<usize> = (0..lg.len()).collect();
            idx.select_nth_unstable_by(4, |a, b| lg[*b].partial_cmp(&lg[*a]).unwrap());
            let mut top: Vec<(usize, f32)> = idx[..5.min(idx.len())].iter().map(|&i| (i, lg[i])).collect();
            top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            eprint!("ZK_TOP5:");
            for (i, v) in &top {
                eprint!(" {}:{:.4}", i, v);
            }
            eprintln!();
        }
        pending = Some(best as u32);
        if step_i % 4 == 0 {
            eprintln!("gen_ids {} ({:.0}ms/tok)", step_i, td.elapsed().as_secs_f64() * 1000.0 / (step_i as f64 + 1.0));
        }
    }
    if std::env::var("ZK_PROF").is_ok() {
        zirkon_core::glm::prof_report();
    }
    eprintln!("gen ids: {:?}", gen_ids);
    let dec_ms = td.elapsed().as_secs_f64() * 1000.0;
    let text = tok.decode(&gen_ids);
    println!("{text}");
    eprintln!(
        "done: {} tokens in {:.0}ms ({:.0}ms/tok, {:.2} tok/s)",
        gen_ids.len(),
        dec_ms,
        dec_ms / gen_ids.len().max(1) as f64,
        gen_ids.len() as f64 / (dec_ms / 1000.0)
    );
    eprintln!("gen_ids ids: {gen_ids:?}");
}
