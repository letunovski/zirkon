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

