
use zirkon_core::glm::{DsaCache, Glm, MsState};
use zirkon_core::glmtok::GlmTokenizer;
use zirkon_core::sample::Sampler;
use zirkon_core::store::WeightStore;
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
    ms: MsState,
    mtp_cache: DsaCache,
    prefill: std::collections::VecDeque<u32>,
    pending: u32,
    job: Option<(Job, usize)>,
    sampler: Sampler,

    mtp_valid: bool,
}

fn sample_or_greedy(sampler: &mut Sampler, logits: &[f32]) -> u32 {
    sampler.sample(logits)
}

fn argmax(l: &[f32]) -> u32 {
    l.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32
}

fn scheduler(model: Glm<'static>, eos: u32, rx: mpsc::Receiver<Job>, threads: usize) {
    let mut slots: Vec<Slot> = (0..NSLOT)
        .map(|_| Slot {
            ms: MsState::new(&model.cfg),
            mtp_cache: DsaCache::new(),
            prefill: std::collections::VecDeque::new(),
            pending: 0,
            job: None,
            sampler: Sampler::greedy(),
            mtp_valid: true,
        })
        .collect();
    let mut pending_jobs: std::collections::VecDeque<Job> = std::collections::VecDeque::new();

    loop {
        while let Ok(j) = rx.try_recv() {
            pending_jobs.push_back(j);
        }
        for s in 0..NSLOT {
            if slots[s].job.is_none() {
                if let Some(job) = pending_jobs.pop_front() {
                    slots[s].ms = MsState::new(&model.cfg);
                    slots[s].mtp_cache = DsaCache::new();
                    slots[s].mtp_valid = true;
                    slots[s].prefill = job.ids.iter().cloned().collect();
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

        let mut chunked_slot: Option<usize> = None;
        for &s in &active {
            if slots[s].prefill.len() >= 9 {
                chunked_slot = Some(s);
                break;
            }
        }
        if let Some(s) = chunked_slot {
            let chunk: Vec<u32> = slots[s].prefill.iter().take(8).cloned().collect();
            let ts = std::time::Instant::now();
            {
                let sl = &mut slots[s];
                let h_before = sl.ms.glm.h_nextn.clone();
                let pos0 = sl.ms.glm.pos;
                let _ = model.step_batch(&chunk, &mut sl.ms.glm, &mut sl.ms.dsa, threads);

                let greedy = sl.job.as_ref().map(|(j, _)| j.temperature <= 1e-5).unwrap_or(false);
                if greedy && sl.mtp_valid && active.len() == 1 {
                    let xns = sl.ms.glm.batch_xns.clone();
                    if pos0 > 0 {
                        model.mtp_cache_feed(chunk[0], &h_before, &mut sl.mtp_cache, threads);
                    }
                    for i in 0..chunk.len() - 1 {
                        model.mtp_cache_feed(chunk[i + 1], &xns[i], &mut sl.mtp_cache, threads);
                    }
                } else if greedy && sl.mtp_valid {

                    sl.mtp_valid = false;
                }
            }
            if std::env::var("ZK_SCHEDPROF").is_ok() {
                eprintln!("prefill chunk x8 slot{s} occupancy{} : {:.1?}", active.len(), ts.elapsed());
            }
            for _ in 0..8 {
                slots[s].prefill.pop_front();
            }
            if active.len() == 1 {
                continue;
            }
        }

        if active.len() == 1 && pending_jobs.is_empty() && std::env::var("ZK_NO_SPECDEC").is_err() {
            let s = active[0];
            let greedy = slots[s].job.as_ref().map(|(j, _)| j.temperature <= 1e-5).unwrap_or(false);
            if greedy && slots[s].mtp_valid && slots[s].prefill.is_empty() && slots[s].job.is_some() {
                specdec_round(&model, &mut slots[s], 3, eos, threads);
                continue;
            }
        }

        let ms_slots: Vec<usize> = active.iter().copied().filter(|&s| Some(s) != chunked_slot).collect();
        if ms_slots.is_empty() {
            continue;
        }

        for &s in &ms_slots {
            let greedy = slots[s].job.as_ref().map(|(j, _)| j.temperature <= 1e-5).unwrap_or(false);
            if !greedy || !slots[s].mtp_valid || slots[s].ms.glm.pos == 0 {
                continue;
            }
            if active.len() == 1 {
                let tok_in = if slots[s].prefill.is_empty() { slots[s].pending } else { slots[s].prefill[0] };
                let h_prev = slots[s].ms.glm.h_nextn.clone();
                model.mtp_cache_feed(tok_in, &h_prev, &mut slots[s].mtp_cache, threads);
            } else {
                slots[s].mtp_valid = false;
            }
        }

        let mut toks: Vec<u32> = Vec::with_capacity(ms_slots.len());
        for &s in &ms_slots {
            toks.push(if slots[s].prefill.is_empty() { slots[s].pending } else { slots[s].prefill[0] });
        }
        let mut lane_refs: Vec<&mut MsState> = slots
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| ms_slots.contains(i))
            .map(|(_, sl)| &mut sl.ms)
            .collect();
        let ts = std::time::Instant::now();
        let lv = model.step_ms(&toks, &mut lane_refs, threads);
        if std::env::var("ZK_SCHEDPROF").is_ok() {
            eprintln!("ms step occupancy {} : {:.1?}", active.len(), ts.elapsed());
        }
        for (k, &s) in ms_slots.iter().enumerate() {
            advance_slot(&mut slots[s], &lv[k], eos);
        }
    }
}

fn emit_token(slot: &mut Slot, t: u32, eos: u32) -> bool {
    if slot.job.is_none() {
        return true;
    }
    let (stopped, tx) = {
        let (job, n) = slot.job.as_ref().unwrap();
        (t == eos || *n + 1 >= job.max_tokens, job.tx.clone())
    };
    if let Some((_, ref mut n)) = slot.job {
        *n += 1;
    }
    if stopped {
        let _ = tx.send(Msg::Done);
        slot.job = None;
        slot.prefill.clear();
        slot.pending = 0;
        true
    } else {
        let _ = tx.send(Msg::Token(t));
        slot.pending = t;
        false
    }
}

fn specdec_round(model: &Glm, slot: &mut Slot, depth: usize, eos: u32, threads: usize) {
    let state = &mut slot.ms.glm;
    let dsa = &mut slot.ms.dsa;
    let mtp_cache = &mut slot.mtp_cache;
    let next_tok = slot.pending;

    let ckpt = state.checkpoint(dsa);
    let h_before = state.h_nextn.clone();
    let mtp_len0 = mtp_cache.latents.len();

    let mut drafts: Vec<u32> = Vec::with_capacity(depth);
    let mut chain_h = h_before.clone();
    let mut chain_tok = next_tok;
    for _ in 0..depth {
        let (lg, hn) = model.mtp_step(chain_tok, &chain_h, mtp_cache, threads);
        let d = argmax(&lg);
        drafts.push(d);
        chain_tok = d;
        chain_h = hn;
    }

    state.capture_scan_inputs = true;
    let mut batch_toks: Vec<u32> = Vec::with_capacity(depth + 1);
    batch_toks.push(next_tok);
    batch_toks.extend_from_slice(&drafts);
    let lv = model.step_batch(&batch_toks, state, dsa, threads);

    let mut a = 0usize;
    for i in 0..depth {
        if argmax(&lv[i]) == drafts[i] {
            a += 1;
        } else {
            break;
        }
    }
    let c = argmax(&lv[a]);

    let keep = a + 1;
    if a == depth {
        let last_d = *drafts.last().unwrap();
        let _ = model.mtp_step(last_d, &chain_h, mtp_cache, threads);
    } else {
        state.restore_dsa_keep(&ckpt, dsa, keep);
        for il in 0..model.cfg.n_layer {
            if model.cfg.is_dsa(il) {
                continue;
            }
            let inputs = std::mem::take(&mut state.scan_inputs[il]);
            for inp in inputs.iter().take(keep) {
                model.kda_replay_position(il, inp, state, threads);
            }
        }
        state.pos += keep;
        state.h_nextn = state.batch_xns[keep - 1].clone();
        mtp_cache.truncate_all(mtp_len0 + 1 + a);
    }

    slot.ms.glm.capture_scan_inputs = false;

    for &d in &drafts[..a] {
        if emit_token(slot, d, eos) {
            return;
        }
    }
    emit_token(slot, c, eos);

}

fn advance_slot(slot: &mut Slot, logits: &[f32], eos: u32) {
    if !slot.prefill.is_empty() {
        slot.prefill.pop_front();
        if !slot.prefill.is_empty() {
            return;
        }

    }
    if slot.job.is_none() {
        return;
    }
    let next = sample_or_greedy(&mut slot.sampler, logits);
    let (stopped, tx) = {
        let (job, n) = slot.job.as_ref().unwrap();
        (next == eos || *n + 1 >= job.max_tokens, job.tx.clone())
    };
    if let Some((_, ref mut n)) = slot.job {
        *n += 1;
    }
    if stopped {
        let _ = tx.send(Msg::Done);
        slot.job = None;
        slot.prefill.clear();
        slot.pending = 0;
    } else {
        let _ = tx.send(Msg::Token(next));
        slot.pending = next;
    }
}

fn json_extract<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\"");
    let i = body.find(&pat)?;
    let rest = &body[i + pat.len()..];
    let rest = rest.trim_start();
    let rest = rest.strip_prefix(':').map(|s| s.trim_start()).unwrap_or(rest);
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
                        if (0xD800..0xDC00).contains(&n) {

                            let rest: String = chars.by_ref().take(6).collect();
                            if rest.starts_with("\\u") && rest.len() == 6 {
                                if let Ok(lo) = u32::from_str_radix(&rest[2..], 16) {
                                    if (0xDC00..0xE000).contains(&lo) {
                                        let cp = 0x10000 + ((n - 0xD800) << 10) + (lo - 0xDC00);
                                        if let Some(ch) = char::from_u32(cp) { out.push(ch); }
                                        continue;
                                    }
                                }
                            }
                        } else if let Some(ch) = char::from_u32(n) {
                            out.push(ch);
                        }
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
        "C:/Users/alpaca/models/glm53/hf/UD-IQ2_XXS/GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00004.gguf".into()
    });
    let port: u16 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8080);
    let threads = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    zirkon_core::pool::set_thread_count(threads);

    eprintln!("loading model...");
    let shards = WeightStore::discover_shards(&path);
    let refs: Vec<&str> = shards.iter().map(|s| s.as_str()).collect();
    let mut store_mut = WeightStore::open_shards(&refs).expect("open shards");
    zirkon_core::numa::maybe_numa_copy(&mut store_mut, 288);
    let store: &'static WeightStore = Box::leak(Box::new(store_mut));
    let tok = GlmTokenizer::from_gguf(&store.gguf);
    let eos = tok.eos;
    let model = Glm::new(store);
    eprintln!("model loaded ({} layers), listening on port {} (batched, {} slots)", model.cfg.n_layer, port, NSLOT);

    let (job_tx, job_rx) = mpsc::channel::<Job>();
    std::thread::spawn(move || scheduler(model, eos, job_rx, threads));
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

fn handle_conn(mut stream: std::net::TcpStream, job_tx: mpsc::Sender<Job>, tok: std::sync::Arc<GlmTokenizer>) {
    let mut buf = Vec::new();
    let mut head_done = false;
    let mut content_len = 0usize;
    let mut head_end = 0usize;
    stream.set_read_timeout(Some(std::time::Duration::from_secs(30))).ok();
    while !head_done {
        let mut chunk = [0u8; 4096];
        match stream.read(&mut chunk) {
            Ok(0) => return,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if let Some(p) = find_subslice(&buf, b"\r\n\r\n") {
                    head_done = true;
                    head_end = p + 4;
                    let head = String::from_utf8_lossy(&buf[..p]).to_lowercase();
                    for l in head.lines() {
                        if let Some(v) = l.strip_prefix("content-length:") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
            }
            Err(_) => return,
        }
    }
    while buf.len() - head_end < content_len {
        let mut chunk = [0u8; 8192];
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(_) => break,
        }
    }
    let body_bytes = &buf[head_end..(head_end + content_len).min(buf.len())];
    let body = String::from_utf8_lossy(body_bytes).to_string();

    if body.is_empty() {

        let payload = "{\"status\":\"ok\"}";
        let resp = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
            payload.len(),
            payload
        );
        stream.write_all(resp.as_bytes()).ok();
        return;
    }

    let msgs = extract_contents(&body);
    let max_tokens: usize = json_extract(&body, "max_tokens").and_then(|v| v.parse().ok()).unwrap_or(256);
    let temperature: f32 = json_extract(&body, "temperature").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let top_p: f32 = json_extract(&body, "top_p").and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let top_k: usize = json_extract(&body, "top_k").and_then(|v| v.parse().ok()).unwrap_or(0);
    let want_stream = body.contains("\"stream\":true") || body.contains("\"stream\": true");

    let mut ids: Vec<u32> = Vec::new();
    let specials = ["[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<think>", "</think>"];
    let mut sid = std::collections::HashMap::new();
    for t in specials {
        match tok.token_id(t) {
            Some(id) => { sid.insert(t, id); }
            None => eprintln!("zsglm: WARN special token {t} not in vocab - template degraded"),
        }
    }
    macro_rules! sp { ($t:expr) => { if let Some(&id) = sid.get($t) { ids.push(id); } } }
    sp!("[gMASK]");
    sp!("<sop>");
    sp!("<|system|>");
    ids.extend(tok.encode("Reasoning Effort: Max", false));
    for (role, content) in &msgs {
        match role.as_str() {
            "system" => { sp!("<|system|>"); ids.extend(tok.encode(content, false)); }
            "user" => { sp!("<|user|>"); ids.extend(tok.encode(content, false)); }
            "assistant" => {
                sp!("<|assistant|>");
                sp!("<think>");
                sp!("</think>");
                ids.extend(tok.encode(content, false));
            }
            _ => {}
        }
    }
    if msgs.is_empty() {
        sp!("<|user|>");
        ids.extend(tok.encode(&body.clone(), false));
    }
    sp!("<|assistant|>");
    sp!("<think>");
    let n_prompt = ids.len();

    let (tx, rxm) = mpsc::channel::<Msg>();
    let job = Job {
        ids,
        max_tokens,
        temperature,
        top_k,
        top_p,
        seed: seed(),
        tx,
    };
    if job_tx.send(job).is_err() {
        return;
    }

    let t0 = std::time::Instant::now();
    if want_stream {
        let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncache-control: no-cache\r\nconnection: close\r\n\r\n";
        stream.write_all(head.as_bytes()).ok();
        let mut out_ids: Vec<u32> = Vec::new();
        let mut bytebuf: Vec<u8> = Vec::new();
        loop {
            match rxm.recv() {
                Ok(Msg::Token(t)) => {
                    out_ids.push(t);

                    tok.token_bytes(t, &mut bytebuf);
                    let (valid, drop_extra) = match std::str::from_utf8(&bytebuf) {
                        Ok(_) => (bytebuf.len(), 0),
                        Err(e) => (e.valid_up_to(), e.error_len().unwrap_or(0)),
                    };
                    if valid == 0 && drop_extra == 0 {
                        continue;
                    }
                    let mut text = String::from_utf8_lossy(&bytebuf[..valid]).into_owned();
                    if drop_extra > 0 {
                        text.push('\u{fffd}');
                    }
                    bytebuf.drain(..valid + drop_extra);
                    let chunk = format!(
                        "data: {{\"id\":\"zirkon-0\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                        escape(&text)
                    );
                    if stream.write_all(chunk.as_bytes()).is_err() {
                        break;
                    }
                    stream.flush().ok();
                }
                Ok(Msg::Done) => {
                    if !bytebuf.is_empty() {
                        let text = String::from_utf8_lossy(&bytebuf).into_owned();
                        let chunk = format!(
                            "data: {{\"id\":\"zirkon-0\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                            escape(&text)
                        );
                        stream.write_all(chunk.as_bytes()).ok();
                        stream.flush().ok();
                    }
                    break;
                }
                Err(_) => break,
            }
        }
        let fin = "data: [DONE]\n\n";
        stream.write_all(fin.as_bytes()).ok();
    } else {
        let mut out_ids: Vec<u32> = Vec::new();
        loop {
            match rxm.recv() {
                Ok(Msg::Token(t)) => out_ids.push(t),
                Ok(Msg::Done) => break,
                Err(_) => break,
            }
        }
        let text = tok.decode(&out_ids);
        let gen_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let payload = format!(
            "{{\"id\":\"zirkon-0\",\"object\":\"chat.completion\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"x_gen_ms\":{}}}",
            escape(&text),
            n_prompt,
            out_ids.len(),
            n_prompt + out_ids.len(),
            gen_ms as u64
        );
        let resp = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
            payload.len(),
            payload
        );
        stream.write_all(resp.as_bytes()).ok();
    }
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}
