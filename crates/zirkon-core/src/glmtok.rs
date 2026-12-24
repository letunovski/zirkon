
use std::collections::HashMap;

pub struct GlmTokenizer {
    pub tokens: Vec<String>,
    id_of: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, i32)>,
    pub bos: u32,
    pub eos: u32,
    pub pad: u32,
    byte_to_uni: [char; 256],
    uni_to_byte: HashMap<char, u8>,
}

pub fn bytes_to_unicode() -> ([char; 256], HashMap<char, u8>) {

    let mut printable: Vec<u32> = (b'!' as u32..=b'~' as u32).collect();
    printable.extend(0xA1u32..=0xAC);
    printable.extend(0xAEu32..=0xFF);
    let mut byte_to_uni = ['\0'; 256];
    let mut uni_to_byte = HashMap::new();
    let mut n = 0u32;
    for b in 0..256usize {
        let cp = if printable.contains(&(b as u32)) {
            b as u32
        } else {
            let c = 256 + n;
            n += 1;
            c
        };
        let ch = char::from_u32(cp).unwrap();
        byte_to_uni[b] = ch;
        uni_to_byte.insert(ch, b as u8);
    }
    (byte_to_uni, uni_to_byte)
}

const GLM4_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

impl GlmTokenizer {
    pub fn from_gguf(g: &zirkon_gguf::GgufFile) -> Self {
        use zirkon_gguf::Value;
        let mut tokens: Vec<String> = Vec::new();
        let mut merge_strs: Vec<String> = Vec::new();
        for (k, v) in g.metadata.iter() {
            match (k.as_str(), v) {
                ("tokenizer.ggml.tokens", Value::Arr(a)) => {
                    for x in a {
                        if let Value::Str(s) = x {
                            tokens.push(s.clone());
                        }
                    }
                }
                ("tokenizer.ggml.merges", Value::Arr(a)) => {
                    for x in a {
                        if let Value::Str(s) = x {
                            merge_strs.push(s.clone());
                        }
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
            g.metadata
                .iter()
                .find(|(k, _)| k == key)
                .and_then(|(_, v)| {
                    if let Value::U32(u) = v {
                        Some(*u)
                    } else {
                        None
                    }
                })
                .unwrap_or(default)
        };
        let (byte_to_uni, uni_to_byte) = bytes_to_unicode();
        GlmTokenizer {
            tokens,
            id_of,
            merges,
            bos: get_u32("tokenizer.ggml.bos_token_id", 154822),
            eos: get_u32("tokenizer.ggml.eos_token_id", 154820),
            pad: get_u32("tokenizer.ggml.padding_token_id", 154820),
            byte_to_uni,
            uni_to_byte,
        }
    }

    pub fn token_id(&self, tok: &str) -> Option<u32> {
        self.id_of.get(tok).copied()
    }

    fn encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {

        let enc: String = piece.iter().map(|&b| self.byte_to_uni[b as usize]).collect();

        if let Some(&id) = self.id_of.get(enc.as_str()) {
            out.push(id);
            return;
        }

        let mut syms: Vec<(u32, usize, usize)> = Vec::new();
        let chars: Vec<(usize, char)> = enc.char_indices().collect();
        let nch = chars.len();
        let mut unknown: Vec<char> = Vec::new();
        for i in 0..nch {
            let (cs, ch) = chars[i];
            let ce = if i + 1 < nch { chars[i + 1].0 } else { enc.len() };
            let s = &enc[cs..ce];
            match self.id_of.get(s) {
                Some(&id) => syms.push((id, cs, ce)),
                None => {
                    unknown.push(ch);

                }
            }
        }
        if !unknown.is_empty() && syms.is_empty() {
            return;
        }

        loop {
            let mut best: Option<(usize, i32, u32)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&(mid, rank)) = self.merges.get(&(syms[i].0, syms[i + 1].0)) {
                    if best.is_none() || rank < best.unwrap().1 {
                        best = Some((i, rank, mid));
                    }
                }
            }
            match best {
                None => break,
                Some((pos, _, mid)) => {
                    syms[pos].0 = mid;
                    syms[pos].2 = syms[pos + 1].2;
                    syms.remove(pos + 1);
                }
            }
        }
        for (id, _, _) in syms {
            out.push(id);
        }
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let re = fancy_regex::Regex::new(GLM4_PATTERN).expect("glm4 regex");
        let mut ids = Vec::new();
        if add_bos {
            ids.push(self.bos);
        }
        let mut pos = 0usize;
        while pos < text.len() {
            match re.find_from_pos(text, pos) {
                Ok(Some(m)) => {
                    if m.start() != pos {

                        self.encode_piece(text[pos..m.start()].as_bytes(), &mut ids);
                    }
                    self.encode_piece(m.as_str().as_bytes(), &mut ids);
                    pos = m.end();
                }
                _ => {
                    self.encode_piece(text[pos..].as_bytes(), &mut ids);
                    break;
                }
            }
        }
        ids
    }

    pub fn token_bytes(&self, id: u32, out: &mut Vec<u8>) {
        if let Some(tok) = self.tokens.get(id as usize) {
            for ch in tok.chars() {
                if let Some(&b) = self.uni_to_byte.get(&ch) {
                    out.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if let Some(tok) = self.tokens.get(id as usize) {
                for ch in tok.chars() {
                    if let Some(&b) = self.uni_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {

                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
