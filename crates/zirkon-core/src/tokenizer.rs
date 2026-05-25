
use std::collections::HashMap;

pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub scores: Vec<f32>,
    pub token_type: Vec<i32>,
    id_of: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, i32)>,
    pub bos: u32,
    pub eos: u32,
}

impl Tokenizer {
    pub fn from_gguf(g: &zirkon_gguf::GgufFile) -> Self {
        use zirkon_gguf::Value;
        let mut tokens = Vec::new();
        let mut scores = Vec::new();
        let mut token_type = Vec::new();
        let mut merge_strs = Vec::new();
        for (k, v) in g.metadata.iter() {
            match (k.as_str(), v) {
                ("tokenizer.ggml.tokens", Value::Arr(a)) => {
                    for x in a {
                        if let Value::Str(s) = x { tokens.push(s.clone()); }
                    }
                }
                ("tokenizer.ggml.scores", Value::Arr(a)) => {
                    for x in a {
                        if let Value::F32(f) = x { scores.push(*f); }
                    }
                }
                ("tokenizer.ggml.token_type", Value::Arr(a)) => {
                    for x in a {
                        if let Value::I32(i) = x { token_type.push(*i); }
                    }
                }
                ("tokenizer.ggml.merges", Value::Arr(a)) => {
                    for x in a {
                        if let Value::Str(s) = x { merge_strs.push(s.clone()); }
                    }
                }
                _ => {}
            }
        }
        let mut id_of = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            id_of.insert(t.clone(), i as u32);
        }

        let mut merges = HashMap::new();
        for (rank, m) in merge_strs.iter().enumerate() {
            if let Some(sp) = m.find(' ') {
                let (a, b) = (&m[..sp], &m[sp + 1..]);
                if let (Some(&ia), Some(&ib)) = (id_of.get(a), id_of.get(b)) {
                    let merged = format!("{a}{b}");
                    if let Some(&im) = id_of.get(&merged) {
                        merges.insert((ia, ib), (im, rank as i32));
                    }
                }
            }
        }
        let get_u32 = |key: &str, default: u32| {
            g.metadata.iter().find(|(k, _)| k == key).and_then(|(_, v)| {
                if let Value::U32(u) = v { Some(*u) } else { None }
            }).unwrap_or(default)
        };
        Tokenizer {
            tokens,
            scores,
            token_type,
            id_of,
            merges,
            bos: get_u32("tokenizer.ggml.bos_token_id", 2),
            eos: get_u32("tokenizer.ggml.eos_token_id", 1),
        }
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut ids: Vec<u32> = Vec::new();
        if add_bos {
            ids.push(self.bos);
        }

        let bpe_segment = |seg: &str, out: &mut Vec<u32>| {
            let seg2 = seg.replace(' ', "\u{2581}");
            let mut pieces: Vec<u32> = Vec::new();
            for ch in seg2.chars() {
                let s = ch.to_string();
                if let Some(&id) = self.id_of.get(&s) {
                    pieces.push(id);
                } else {
                    let mut buf = [0u8; 4];
                    for &b in ch.encode_utf8(&mut buf).as_bytes() {
                        let bt = format!("<0x{b:02X}>");
                        if let Some(&id) = self.id_of.get(&bt) {
                            pieces.push(id);
                        }
                    }
                }
            }
            loop {
                let mut best: Option<(usize, i32, u32)> = None;
                for i in 0..pieces.len().saturating_sub(1) {
                    if let Some(&(mid, rank)) = self.merges.get(&(pieces[i], pieces[i + 1])) {
                        if best.map_or(true, |(_, br, _)| rank < br) {
                            best = Some((i, rank, mid));
                        }
                    }
                }
                match best {
                    None => break,
                    Some((i, _, mid)) => {
                        pieces[i] = mid;
                        pieces.remove(i + 1);
                    }
                }
            }
            out.extend_from_slice(&pieces);
        };

        let chars: Vec<char> = text.chars().collect();
        let mut seg_start = 0usize;
        let mut i = 0usize;
        let byte_pos_of = |ci: usize, chars: &[char]| -> usize { chars[..ci].iter().map(|c| c.len_utf8()).sum() };
        while i < chars.len() {
            if chars[i] == '<' {
                let rest: String = chars[i..].iter().collect();
                let mut matched_len = 0usize;
                let mut matched_id = 0u32;
                for (ti, t) in self.tokens.iter().enumerate() {
                    if t.len() > 2 && t.starts_with('<') && t.ends_with('>') && rest.starts_with(t.as_str()) {
                        if t.len() > matched_len {
                            matched_len = t.chars().count();
                            matched_id = ti as u32;
                        }
                    }
                }
                if matched_len > 0 {
                    if i > seg_start {
                        let seg: String = chars[seg_start..i].iter().collect();
                        bpe_segment(&seg, &mut ids);
                    }
                    ids.push(matched_id);
                    i += matched_len;
                    seg_start = i;
                    continue;
                }
            }
            i += 1;
        }
        if seg_start < chars.len() {
            let seg: String = chars[seg_start..].iter().collect();
            bpe_segment(&seg, &mut ids);
        }
        let _ = byte_pos_of;
        ids
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        for &id in ids {
            if let Some(t) = self.tokens.get(id as usize) {

                if t.len() == 6 && t.starts_with("<0x") {
                    if let Ok(b) = u8::from_str_radix(&t[3..5], 16) {
                        out.push(b as char);
                        continue;
                    }
                }
                out.push_str(&t.replace('\u{2581}', " "));
            }
        }
        out
    }
}
