use zirkon_gguf::{GgufFile, GgmlType, TensorInfo};

pub struct WeightStore {
    pub gguf: GgufFile,

    pub extra_shards: Vec<GgufFile>,

    pub merged: Vec<TensorInfo>,
    index: std::collections::HashMap<String, usize>,

    pub owned: std::collections::HashMap<String, Box<[u8]>>,
}

pub enum TensorRef<'a> {
    Bf16(&'a [u16]),
    F32(&'a [f32]),
    Quant(&'a [u8], GgmlType),
}

impl WeightStore {
    pub fn open(path: &str) -> std::io::Result<Self> {
        Self::open_shards(&[path])
    }

    pub fn open_shards(paths: &[&str]) -> std::io::Result<Self> {
        let gguf = GgufFile::open(paths[0])?;
        let mut extra_shards = Vec::new();
        for p in &paths[1..] {
            extra_shards.push(GgufFile::open(p)?);
        }
        let mut merged = Vec::new();
        let mut index = std::collections::HashMap::new();
        for (i, t) in gguf.tensors.iter().enumerate() {
            let _ = i;
            index.insert(t.name.clone(), merged.len());
            merged.push(t.clone());
        }
        for (si, sh) in extra_shards.iter().enumerate() {
            for t in &sh.tensors {
                let mut tc = t.clone();
                tc.shard = si as u32 + 1;
                index.insert(tc.name.clone(), merged.len());
                merged.push(tc);
            }
        }
        Ok(Self {
            gguf,
            extra_shards,
            merged,
            index,
            owned: std::collections::HashMap::new(),
        })
    }

    pub fn discover_shards(path: &str) -> Vec<String> {
        let re = regexish(path);
        match re {
            Some((prefix, n)) => (1..=n).map(|i| format!("{prefix}-{i:05}-of-{n:05}.gguf")).collect(),
            None => vec![path.to_string()],
        }
    }

    pub fn numa_copy(&mut self, owner_of: &dyn Fn(&str) -> usize) {
        let np = crate::pool::node_pools();
        let n_nodes = np.pools.len();

        let mut items: Vec<(String, usize)> = Vec::new();
        for t in &self.merged {
            if let Some(len) = t.byte_len() {
                items.push((t.name.clone(), len as usize));
            }
        }
        let mut pending: Vec<(String, Box<[u8]>)> = Vec::new();
        for (name, len) in items {
            let tinfo = self.get(&name).unwrap().clone();
            let src = self.raw(&tinfo).unwrap();

            if tinfo.dims.len() == 3 && name.contains("_exps.weight") {
                let n_experts = tinfo.dims[2] as usize;
                let per = len / n_experts;
                debug_assert_eq!(per * n_experts, len);
                let sp = src.as_ptr() as usize;
                for e in 0..n_experts {
                    let ename = format!("{name}#e{e}");
                    let node = owner_of(&ename).min(n_nodes - 1);
                    let mut dst = vec![0u8; per].into_boxed_slice();
                    let dp = dst.as_mut_ptr() as usize;
                    let chunk = 1usize << 20;
                    let nchunks = per.div_ceil(chunk);
                    np.pools[node].run(nchunks, 1, move |c0, c1| {
                        for c in c0..c1 {
                            let off = c * chunk;
                            let l = chunk.min(per - off);
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    (sp + e * per + off) as *const u8,
                                    (dp + off) as *mut u8,
                                    l,
                                );
                            }
                        }
                    });
                    pending.push((ename, dst));
                }
                for (k, v) in pending.drain(..) {
                    self.owned.insert(k, v);
                }
                continue;
            }
            let node = owner_of(&name).min(n_nodes - 1);

            if n_nodes > 1 {
                let mut bases = Vec::with_capacity(n_nodes);
                let src_start = src.as_ptr() as usize;
                for nd in 0..n_nodes {
                    let mut rd = vec![0u8; len].into_boxed_slice();
                    let sp2 = src.as_ptr() as usize;
                    let dp2 = rd.as_mut_ptr() as usize;
                    bases.push(dp2);
                    let chunk = 1usize << 20;
                    let nchunks = len.div_ceil(chunk);
                    np.pools[nd].run(nchunks, 1, move |c0, c1| {
                        for c in c0..c1 {
                            let off = c * chunk;
                            let l = chunk.min(len - off);
                            unsafe {
                                std::ptr::copy_nonoverlapping((sp2 + off) as *const u8, (dp2 + off) as *mut u8, l);
                            }
                        }
                    });
                    pending.push((format!("{name}#node{nd}"), rd));
                }
                replica_registry().entries.push((src_start, len, bases));
            }
            let mut dst = vec![0u8; len].into_boxed_slice();

            let sp = src.as_ptr() as usize;
            let dp = dst.as_mut_ptr() as usize;
            let chunk = 1usize << 20;
            let nchunks = len.div_ceil(chunk);
            np.pools[node].run(nchunks, 1, move |c0, c1| {
                for c in c0..c1 {
                    let off = c * chunk;
                    let l = chunk.min(len - off);
                    unsafe {
                        std::ptr::copy_nonoverlapping((sp + off) as *const u8, (dp + off) as *mut u8, l);
                    }
                }
            });
            pending.push((name, dst));
            for (k, v) in pending.drain(..) {
                self.owned.insert(k, v);
            }
        }
    }

    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.merged[i])
    }

    pub fn raw(&self, t: &TensorInfo) -> Option<&[u8]> {
        if let Some(o) = self.owned.get(&t.name) {
            return Some(&o[..]);
        }
        if t.shard == 0 {
            self.gguf.tensor_data(t)
        } else {
            self.extra_shards.get(t.shard as usize - 1)?.tensor_data(t)
        }
    }

    pub fn bf16(&self, t: &TensorInfo) -> Option<&[u16]> {
        if t.ty != GgmlType::Bf16 {
            return None;
        }
        let raw = self.raw(t)?;
        Some(unsafe {
            std::slice::from_raw_parts(raw.as_ptr() as *const u16, raw.len() / 2)
        })
    }

    pub fn f32(&self, t: &TensorInfo) -> Option<&[f32]> {
        if t.ty != GgmlType::F32 {
            return None;
        }
        let raw = self.raw(t)?;
        Some(unsafe {
            std::slice::from_raw_parts(raw.as_ptr() as *const f32, raw.len() / 4)
        })
    }

    pub fn layer(&self, idx: usize, suffix: &str) -> Option<&TensorInfo> {
        self.get(&format!("blk.{idx}.{suffix}"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.get(name).is_some()
    }
}

pub struct ReplicaMap {
    pub entries: Vec<(usize, usize, Vec<usize>)>,
}

static mut REPLICAS: Option<ReplicaMap> = None;
static REPLICAS_INIT: std::sync::Once = std::sync::Once::new();

pub fn replica_registry() -> &'static mut ReplicaMap {
    unsafe {
        REPLICAS_INIT.call_once(|| {
            REPLICAS = Some(ReplicaMap { entries: Vec::new() });
        });
        #[allow(static_mut_refs)]
        REPLICAS.as_mut().unwrap()
    }
}

pub fn replica_bases_for(ptr: usize) -> Option<&'static Vec<usize>> {
    let reg = replica_registry();
    for (start, len, bases) in &reg.entries {
        if ptr >= *start && ptr < start + len {
            return Some(unsafe { std::mem::transmute::<&Vec<usize>, &'static Vec<usize>>(bases) });
        }
    }
    None
}

fn regexish(path: &str) -> Option<(String, u32)> {

    let stem = path.strip_suffix(".gguf")?;
    let (stem, total) = stem.rsplit_once("-of-")?;
    let (prefix, first) = stem.rsplit_once('-')?;
    if first.len() != 5 || total.len() != 5 {
        return None;
    }
    let n: u32 = total.parse().ok()?;
    first.parse::<u32>().ok()?;
    Some((prefix.to_string(), n))
}
