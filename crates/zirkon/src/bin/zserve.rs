
use zirkon_core::model::Gemma4;
use zirkon_core::sample::Sampler;
use zirkon_core::store::WeightStore;
use zirkon_core::tokenizer::Tokenizer;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;

const NSLOT: usize = 8;

enum Msg {
    Token(u32),
    Done,
}

struct Job {
    ids: Vec<u32>,
    max_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    tx: mpsc::Sender<Msg>,
}

struct Slot {
    caches: Vec<zirkon_core::model::KvCache>,
    pos: usize,
    prefill: std::collections::VecDeque<u32>,
    pending: u32,
    logits: Vec<f32>,
    hidden: Vec<f32>,
    job: Option<(Job, usize)>,
    sampler: Sampler,
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i as u32)
        .unwrap()
}

fn sample_or_greedy(sampler: &mut Sampler, logits: &[f32]) -> u32 {
    sampler.sample(logits)
}

fn scheduler(model: Gemma4<'static>, draft: Option<zirkon_core::draft::DraftModel<'static>>, rx: mpsc::Receiver<Job>, threads: usize) {
    let mut slots: Vec<Slot> = (0..NSLOT)
        .map(|_| Slot {
            caches: model.new_caches(),
            pos: 0,
            prefill: std::collections::VecDeque::new(),
            pending: 0,
            logits: Vec::new(),
            hidden: Vec::new(),
            job: None,
            sampler: Sampler::greedy(),
        })
        .collect();
    let mut pending_jobs: std::collections::VecDeque<Job> = std::collections::VecDeque::new();
    let stop: &[u32] = &[1, 106];

    loop {

        while let Ok(j) = rx.try_recv() {
            pending_jobs.push_back(j);
        }

        for s in 0..NSLOT {
            if slots[s].job.is_none() {
                if let Some(job) = pending_jobs.pop_front() {

                    slots[s].prefill = job.ids.iter().cloned().collect();
                    slots[s].pos = 0;
                    slots[s].sampler = if job.temperature > 1e-5 {
                        Sampler::new(job.temperature, job.top_k, job.top_p, job.seed)
                    } else {
                        Sampler::greedy()
                    };
                    slots[s].job = Some((job, 0));
                }
            }
        }

        let active: Vec<usize> = (0..NSLOT).filter(|&s| slots[s].job.is_some()).collect();
        if active.is_empty() {

            match rx.recv() {
                Ok(j) => {
                    pending_jobs.push_back(j);
                    continue;
                }
                Err(_) => return,
            }
        }

        if active.len() == 1 && pending_jobs.is_empty() {
            let s = active[0];
            let greedy = slots[s].job.as_ref().map(|(j, _)| j.temperature <= 1e-5).unwrap_or(false);
            let in_decode = slots[s].prefill.is_empty();
            if greedy && in_decode && draft.is_some() && slots[s].job.is_some() {

                let ts = std::time::Instant::now();
                specdec_round(&model, draft.as_ref().unwrap(), &mut slots[s], stop, threads);
                if std::env::var("ZK_SCHEDPROF").is_ok() {
                    eprintln!("specdec round pos {} : {:.1?}", slots[s].pos, ts.elapsed());
                }
                continue;
            }

            if slots[s].prefill.len() >= 5 {
                let chunk: [u32; 4] = [
                    slots[s].prefill[0], slots[s].prefill[1], slots[s].prefill[2], slots[s].prefill[3],
                ];
                let pos = slots[s].pos;
                let ts = std::time::Instant::now();
                let hidden = model.step_batch4(chunk, pos, &mut slots[s].caches, threads);
                if std::env::var("ZK_SCHEDPROF").is_ok() {
                    eprintln!("prefill chunk pos {} : {:.1?}", pos, ts.elapsed());
                }
                slots[s].hidden = hidden;
                slots[s].pos += 4;
                for _ in 0..4 {
                    slots[s].prefill.pop_front();
                }
                continue;
            }

            let pos = slots[s].pos;
            let tok_in = if slots[s].prefill.is_empty() { slots[s].pending } else { slots[s].prefill[0] };
            let ts = std::time::Instant::now();
            let hidden = model.step_hidden(tok_in, pos, &mut slots[s].caches, threads);

            let need_logits = slots[s].prefill.len() <= 1;
            let logits = if need_logits {
                let mut l = vec![0f32; model.cfg.vocab];
                model.logits_into(&hidden, &mut l, threads);
                l
            } else {
                Vec::new()
            };
            if std::env::var("ZK_SCHEDPROF").is_ok() {
                eprintln!("serial step pos {} : {:.1?}", pos, ts.elapsed());
            }
            slots[s].hidden = hidden;
            slots[s].pos += 1;
            advance_slot(&mut slots[s], &logits, stop, &model);
        } else {
            let mut toks = [0u32; NSLOT];
            let mut positions = [0usize; NSLOT];
            for s in 0..NSLOT {
                toks[s] = if slots[s].prefill.is_empty() { slots[s].pending } else { slots[s].prefill[0] };
                positions[s] = slots[s].pos;
            }
            let mut caches_ms: Vec<Vec<_>> = Vec::with_capacity(NSLOT);
            for s in 0..NSLOT {
                caches_ms.push(std::mem::replace(&mut slots[s].caches, model.new_caches()));
            }
            let ts = std::time::Instant::now();
            let (logits4, mut h4) = model.step_batch8ms(toks, positions, &mut caches_ms, threads);
            if std::env::var("ZK_SCHEDPROF").is_ok() {
                let nact = (0..NSLOT).filter(|&s| slots[s].job.is_some()).count();
                eprintln!("batch step occupancy {} : {:.1?}", nact, ts.elapsed());
            }
            for s in 0..NSLOT {
                slots[s].caches = std::mem::replace(&mut caches_ms[s], model.new_caches());
                if slots[s].job.is_some() {
                    slots[s].hidden = std::mem::take(&mut h4[s]);
                    slots[s].pos += 1;
                    advance_slot(&mut slots[s], &logits4[s], stop, &model);
                } else {

                    slots[s].caches = model.new_caches();
                    slots[s].pos = 0;
                    slots[s].prefill.clear();
                }
            }
        }
    }
}

fn advance_slot(slot: &mut Slot, logits: &[f32], stop: &[u32], model: &Gemma4) {
    if !logits.is_empty() {
        slot.logits.clear();
        slot.logits.extend_from_slice(logits);
    }
    if !slot.prefill.is_empty() {
        slot.prefill.pop_front();
        if !slot.prefill.is_empty() {
            return;
        }

    }
    finish_step(slot, logits, stop, model);
}

fn specdec_round(model: &Gemma4, draft: &zirkon_core::draft::DraftModel, slot: &mut Slot, stop: &[u32], threads: usize) {
    let pos = slot.pos;
    let t0 = slot.pending;
    let chain_k: usize = 3;
    let mut drafts = [0u32; 3];
    let mut h = slot.hidden.clone();
    let mut tok_in = t0;
    for k in 0..chain_k {
        let xemb = model.embed_scaled(tok_in);
        let (dlogits, h_next) = draft.forward(&xemb, &h, pos, &slot.caches[28], &slot.caches[29]);
        let dt = argmax(&dlogits);
        drafts[k] = dt;
        h = h_next;
        tok_in = dt;
    }
    let d4 = [t0, drafts[0], drafts[1], drafts[2]];
    let (logits4, h4) = model.step_batch4_logits(d4, pos, &mut slot.caches, threads);
    let mut accepted = 0usize;
    for i in 0..chain_k {
        if argmax(&logits4[i]) == drafts[i] {
            accepted += 1;
        } else {
            break;
        }
    }

    let boundary = argmax(&logits4[accepted]);
    for c in slot.caches.iter_mut() {
        c.len = pos + 1 + accepted;
    }
    slot.pos = pos + 1 + accepted;
    slot.hidden = h4[accepted].clone();
    slot.logits = logits4[accepted].clone();

    let mut to_emit: Vec<u32> = Vec::new();
    for i in 0..accepted {
        to_emit.push(drafts[i]);
    }
    to_emit.push(boundary);

    for &t in &to_emit {
        if stop.contains(&t) {
            if let Some((job, _)) = slot.job.take() {
                let _ = job.tx.send(Msg::Done);
            }
            slot.caches = model.new_caches();
            slot.pos = 0;
            slot.pending = 0;
            slot.prefill.clear();
            return;
        }
        if let Some((job, n)) = slot.job.as_mut() {
            let _ = job.tx.send(Msg::Token(t));
            *n += 1;
            if *n >= job.max_tokens {
                let (job, _) = slot.job.take().unwrap();
                let _ = job.tx.send(Msg::Done);
                slot.caches = model.new_caches();
                slot.pos = 0;
                slot.pending = 0;
                slot.prefill.clear();
                return;
            }
        }
        slot.pending = t;
    }
}

fn finish_step(slot: &mut Slot, logits: &[f32], stop: &[u32], model: &Gemma4) {
    let next = sample_or_greedy(&mut slot.sampler, logits);
    let (done, tx, hit_limit) = {
        let (job, n) = slot.job.as_ref().unwrap();
        let stopped = stop.contains(&next) || *n + 1 >= job.max_tokens;
        (stopped, job.tx.clone(), *n + 1 >= job.max_tokens)
    };
    let _ = hit_limit;
    if let Some((_, ref mut n)) = slot.job {
        *n += 1;
    }
    if done {
        let _ = tx.send(Msg::Done);
        slot.job = None;
        slot.caches = model.new_caches();
        slot.pos = 0;
        slot.pending = 0;
        slot.prefill.clear();
    } else {
        let _ = tx.send(Msg::Token(next));
        slot.pending = next;
    }
}

fn json_extract<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\"");
    let i = body.find(&pat)?;
    let rest = &body[i + pat.len()..];
    let rest = rest.trim_start_start_colon_trim();
    if rest.starts_with('"') {
        let inner = &rest[1..];
        let mut end = 0;
        let mut esc = false;
        for (j, c) in inner.char_indices() {
            if esc { esc = false; continue; }
            if c == '\\' { esc = true; continue; }
            if c == '"' { end = j; break; }
        }
        Some(&inner[..end])
    } else {
        let end = rest.find(|c: char| c == ',' || c == '}' || c == ']').unwrap_or(rest.len());
        Some(rest[..end].trim())
    }
}

trait TrimColon {
    fn trim_start_start_colon_trim(&self) -> &Self;
}
impl TrimColon for str {
    fn trim_start_start_colon_trim(&self) -> &Self {
        self.trim_start().strip_prefix(':').map(|s| s.trim_start()).unwrap_or(self)
    }
}

fn extract_contents(body: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut idx = 0;
    loop {
        let r = body[idx..].find("\"role\"").map(|p| idx + p);
        let c = body[idx..].find("\"content\"").map(|p| idx + p);
        match (r, c) {
            (Some(rp), Some(cp)) => {
                let role = json_extract(&body[rp..], "role").unwrap_or("").to_string();
                let content = json_extract(&body[cp..], "content").unwrap_or("").to_string();
                if !content.is_empty() {
                    out.push((role, unescape(&content)));
                }
                idx = cp + 10;
            }
            _ => break,
        }
    }
    out
}

fn unescape(s: &str) -> String {
    let mut out = String::new();
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('u') => {
                    let hex: String = chars.by_ref().take(4).collect();
                    if let Ok(n) = u32::from_str_radix(&hex, 16) {
                        if let Some(ch) = char::from_u32(n) { out.push(ch); }
                    }
                }
                _ => {}
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn seed() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9e3779b97f4a7c15)
}

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n").replace('\r', "\\r")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).cloned().unwrap_or_else(|| {
        "C:/Users/alpaca/models/gemma4-abliterated.i1-IQ3_XXS.gguf".into()
    });
    let port: u16 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8080);
    let threads = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);

    eprintln!("loading model...");
    let store: &'static WeightStore = Box::leak(Box::new(WeightStore::open(&path).unwrap()));
    let tok = Tokenizer::from_gguf(&store.gguf);
    let model = Gemma4::new(store);
    eprintln!("model loaded, listening on port {} (batched, {} slots)", port, NSLOT);

    let draft_path = std::env::var("ZK_DRAFT_MODEL")
        .unwrap_or_else(|_| "C:/Users/alpaca/models/mtp-ggml-model-bf16.gguf".into());
    let draft = if std::env::var("ZK_NO_MTP").is_err() && std::path::Path::new(&draft_path).exists() {
        let dstore: &'static WeightStore = Box::leak(Box::new(WeightStore::open(&draft_path).unwrap()));
        Some(zirkon_core::draft::DraftModel::new(dstore))
    } else {
        None
    };
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    std::thread::spawn(move || scheduler(model, draft, job_rx, threads));
    let tok = std::sync::Arc::new(tok);

    let listener = TcpListener::bind(("0.0.0.0", port)).unwrap();
    for stream in listener.incoming() {
        let stream = match stream {
            Ok(s) => s,
            Err(_) => continue,
        };
        let job_tx = job_tx.clone();
        let tok = tok.clone();
        std::thread::spawn(move || handle_conn(stream, job_tx, tok));
    }
}

fn handle_conn(mut stream: std::net::TcpStream, job_tx: mpsc::Sender<Job>, tok: std::sync::Arc<Tokenizer>) {
    eprintln!("conn: start");

    let mut data: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 16384];
    let need = loop {
        let n = match stream.read(&mut tmp) {
            Ok(0) => return,
            Ok(n) => n,
            Err(_) => return,
        };
        data.extend_from_slice(&tmp[..n]);
        if let Some(hp) = data.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&data[..hp]).to_string();
            let clen: usize = head
                .lines()
                .find_map(|l| {
                    let l = l.to_ascii_lowercase();
                    l.strip_prefix("content-length:").and_then(|v| v.trim().parse().ok())
                })
                .unwrap_or(0);
            let total = hp + 4 + clen;
            if data.len() >= total {
                break total;
            }
        }
        if data.len() > 1 << 20 {
            return;
        }
    };
    let req = String::from_utf8_lossy(&data[..need]).to_string();
    let first = req.lines().next().unwrap_or("").to_string();
    let body_start = req.find("\r\n\r\n").map(|p| p + 4).unwrap_or(req.len());
    let body = req[body_start..].to_string();

    if first.starts_with("GET /health") {
        respond(&mut stream, "200 OK", "{\"status\":\"ok\"}");
        return;
    }
    if !first.starts_with("POST /v1/chat/completions") {
        respond(&mut stream, "404 Not Found", "{\"error\":\"not found\"}");
        return;
    }
    let msgs = extract_contents(&body);
    if msgs.is_empty() {
        respond(&mut stream, "400 Bad Request", "{\"error\":\"no messages parsed\"}");
        return;
    }
    let max_tokens = json_extract(&body, "max_tokens").and_then(|v| v.parse().ok()).unwrap_or(64usize).min(2048);
    let temperature: f32 = json_extract(&body, "temperature").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let top_p: f32 = json_extract(&body, "top_p").and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let top_k: usize = json_extract(&body, "top_k").and_then(|v| v.parse().ok()).unwrap_or(0);
    let want_stream = body.contains("\"stream\":true") || body.contains("\"stream\": true");
    let mut prompt = String::new();
    for (role, content) in &msgs {
        let r = if role == "assistant" { "model" } else { "user" };
        prompt.push_str(&format!("<|turn>{}\n{}<turn|>\n", r, content));
    }
    prompt.push_str("<|turn>model\n");
    let ids = tok.encode(&prompt, true);
    let n_prompt = ids.len();
    let t0 = std::time::Instant::now();

    let (tx, rxm) = mpsc::channel::<Msg>();
    let job = Job { ids, max_tokens, temperature, top_k, top_p, seed: seed(), tx };
    eprintln!("conn: sending job, {} prompt tokens", n_prompt);
    if job_tx.send(job).is_err() {
        respond(&mut stream, "500 Internal Server Error", "{\"error\":\"scheduler gone\"}");
        return;
    }
    eprintln!("conn: job sent");

    if want_stream {
        let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncache-control: no-cache\r\nconnection: close\r\n\r\n";
        let _ = stream.write_all(head.as_bytes());
        let mut n_out = 0usize;
        loop {
            match rxm.recv() {
                Ok(Msg::Token(t)) => {
                    let piece = tok.decode(&[t]);
                    let chunk = format!(
                        "data: {{\"id\":\"zirkon-0\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                        escape(&piece)
                    );
                    n_out += 1;
                    if stream.write_all(chunk.as_bytes()).is_err() {
                        return;
                    }
                }
                Ok(Msg::Done) | Err(_) => break,
            }
        }
        let fin = "data: {\"id\":\"zirkon-0\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let _ = stream.write_all(fin.as_bytes());
        eprintln!("streamed {} tokens (prompt {}) in {:.1?}", n_out, n_prompt, t0.elapsed());
        return;
    }

    eprintln!("conn: waiting tokens");
    let mut out: Vec<u32> = Vec::new();
    loop {
        match rxm.recv() {
            Ok(Msg::Token(t)) => out.push(t),
            Ok(Msg::Done) | Err(_) => break,
        }
    }
    let dt = t0.elapsed();
    let stop_at = out.iter().position(|&t| t == 1 || t == 106).unwrap_or(out.len());
    let text = tok.decode(&out[..stop_at]);
    eprintln!("conn: got {} tokens, responding", out.len());
    let resp = format!(
        "{{\"id\":\"zirkon-0\",\"object\":\"chat.completion\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"x_gen_ms\":{}}}",
        escape(&text), n_prompt, stop_at, n_prompt + stop_at, dt.as_millis()
    );
    respond(&mut stream, "200 OK", &resp);
}

fn respond(stream: &mut std::net::TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
        status, body.len(), body
    );
    let _ = stream.write_all(resp.as_bytes());
}
