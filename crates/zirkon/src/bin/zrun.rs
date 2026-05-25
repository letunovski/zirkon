use zirkon_core::model::Gemma4;
use zirkon_core::store::WeightStore;
use zirkon_gguf::Value;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).cloned().unwrap_or_else(|| {
        "C:/Users/alpaca/models/gemma4-abliterated.i1-IQ3_XXS.gguf".into()
    });

    let ids: Vec<u32> = match args.get(2) {
        None => vec![2, 818, 5279, 529, 7001, 563],
        Some(s) if s.split(',').all(|t| t.trim().parse::<u32>().is_ok()) && s.contains(',') => {
            s.split(',').map(|t| t.trim().parse().unwrap()).collect()
        }
        Some(s) => {
            let gguf = zirkon_gguf::GgufFile::open(&path).unwrap();
            let tok = zirkon_core::tokenizer::Tokenizer::from_gguf(&gguf);
            let text = if std::env::var("ZK_CHAT").is_ok() {
                format!("<|turn>user
{}<turn|>
<|turn>model
", s)
            } else {
                s.clone()
            };
            let ids = tok.encode(&text, true);
            eprintln!("encoded {} tokens: {:?}", ids.len(), &ids[..ids.len().min(30)]);
            ids
        }
    };
    let threads = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    let n_gen = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(6);

    eprintln!("loading...");
    let store = WeightStore::open(&path).unwrap();
    let model = Gemma4::new(&store);

    let tokens: Vec<String> = store
        .gguf
        .metadata
        .iter()
        .find(|(k, _)| k == "tokenizer.ggml.tokens")
        .map(|(_, v)| match v {
            Value::Arr(a) => a
                .iter()
                .map(|x| match x {
                    Value::Str(s) => s.clone(),
                    _ => String::new(),
                })
                .collect(),
            _ => Vec::new(),
        })
        .unwrap_or_default();

    let draft_path = std::env::var("ZK_DRAFT_MODEL")
        .unwrap_or_else(|_| "C:/Users/alpaca/models/mtp-ggml-model-bf16.gguf".into());
    let use_mtp = std::env::var("ZK_NO_MTP").is_err() && std::path::Path::new(&draft_path).exists();
    eprintln!("generating {} tokens greedy, threads={} mtp={}", n_gen, threads, use_mtp);
    let t0 = Instant::now();
    let out = if use_mtp {
        let dstore = WeightStore::open(&draft_path).unwrap();
        let draft = zirkon_core::draft::DraftModel::new(&dstore);
        model.generate_specdec_mtp(&draft, &ids, n_gen, threads)
    } else {
        model.generate(&ids, n_gen, threads)
    };
    let dt = t0.elapsed();
    eprintln!("done in {:.1?} ({:.1}s/token)", dt, dt.as_secs_f32() / (ids.len() + n_gen) as f32);
    print!("generated ids: {:?}", out);
    println!();
    print!("decoded: ");
    for &t in &out {
        if let Some(s) = tokens.get(t as usize) {
            print!("{}", s.replace('\u{2581}', " "));
        }
    }
    println!();
}
