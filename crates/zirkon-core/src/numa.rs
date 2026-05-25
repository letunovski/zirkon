
pub struct Node {
    pub id: usize,
    pub cpus: Vec<usize>,
}

pub struct Topology {
    pub nodes: Vec<Node>,
}

impl Topology {
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_single(&self) -> bool {
        self.nodes.len() <= 1
    }

    pub fn cpus(&self, node: usize) -> &[usize] {
        self.nodes
            .get(node)
            .map(|n| &n.cpus[..])
            .unwrap_or(&self.nodes[0].cpus)
    }
}

fn parse_cpulist(s: &str) -> Vec<usize> {

    let mut out = Vec::new();
    for part in s.trim().split(',') {
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>()) {
                out.extend(a..=b);
            }
        } else if let Ok(v) = part.parse::<usize>() {
            out.push(v);
        }
    }
    out
}

pub fn detect() -> Topology {

    if let Ok(v) = std::env::var("ZK_FAKENODES") {
        if let Ok(nfake) = v.parse::<usize>() {
            if nfake >= 2 {
                let ncpu = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
                let per = ncpu / nfake;
                if per >= 1 {
                    let nodes = (0..nfake)
                        .map(|i| {
                            let lo = i * per;
                            let hi = if i == nfake - 1 { ncpu } else { lo + per };
                            Node { id: i, cpus: (lo..hi).collect() }
                        })
                        .collect();
                    return Topology { nodes };
                }
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        let mut nodes = Vec::new();
        if let Ok(rd) = std::fs::read_dir("/sys/devices/system/node") {
            let mut ids: Vec<usize> = rd
                .filter_map(|e| e.ok())
                .filter_map(|e| {
                    let name = e.file_name().to_string_lossy().to_string();
                    name.strip_prefix("node")
                        .and_then(|n| n.parse::<usize>().ok())
                        .filter(|_| name.chars().skip(4).all(|c| c.is_ascii_digit()))
                })
                .collect();
            ids.sort_unstable();
            for id in ids {
                let path = format!("/sys/devices/system/node/node{id}/cpulist");
                if let Ok(s) = std::fs::read_to_string(&path) {
                    let cpus = parse_cpulist(&s);
                    if !cpus.is_empty() {
                        nodes.push(Node { id, cpus });
                    }
                }
            }
        }
        if !nodes.is_empty() {
            return Topology { nodes };
        }
    }

    let n = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8);
    Topology {
        nodes: vec![Node {
            id: 0,
            cpus: (0..n).collect(),
        }],
    }
}

#[cfg(target_os = "linux")]
pub fn pin_current_thread(cpu: usize) -> bool {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

#[cfg(target_os = "windows")]
pub fn pin_current_thread(cpu: usize) -> bool {
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
    }
    if cpu >= 64 {
        return false;
    }
    unsafe { SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu) != 0 }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub fn pin_current_thread(_cpu: usize) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cpulist_basic() {
        assert_eq!(parse_cpulist("0-3,8,10-11"), vec![0, 1, 2, 3, 8, 10, 11]);
        assert_eq!(parse_cpulist("5"), vec![5]);
    }

    #[test]
    fn detect_works() {
        let t = detect();
        assert!(!t.nodes.is_empty());
        assert!(!t.nodes[0].cpus.is_empty());
    }
}

pub fn expert_owner(expert: usize, n_experts: usize, n_nodes: usize) -> usize {
    (expert * n_nodes) / n_experts.max(1)
}

pub fn placement_fn(n_experts: usize, n_nodes: usize) -> impl Fn(&str) -> usize {
    move |name: &str| {
        if let Some(pos) = name.find("#e") {
            if let Ok(e) = name[pos + 2..].parse::<usize>() {
                return expert_owner(e, n_experts, n_nodes);
            }
        }
        0
    }
}

pub fn maybe_numa_copy(store: &mut crate::store::WeightStore, n_experts: usize) -> bool {
    let n_nodes = crate::pool::node_pools().pools.len();
    if n_nodes <= 1 {
        return false;
    }
    eprintln!("numa: {n_nodes} nodes detected - replicating/partitioning weights");
    let f = placement_fn(n_experts, n_nodes);
    store.numa_copy(&f);
    eprintln!("numa: copy done");
    true
}
