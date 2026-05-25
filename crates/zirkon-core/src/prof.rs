
use std::sync::atomic::{AtomicU64, Ordering};

pub static ATTN_MATVEC: AtomicU64 = AtomicU64::new(0);
pub static ATTN_SERIAL: AtomicU64 = AtomicU64::new(0);
pub static OPROJ: AtomicU64 = AtomicU64::new(0);
pub static DENSE_FFN: AtomicU64 = AtomicU64::new(0);
pub static MOE_ROUTER: AtomicU64 = AtomicU64::new(0);
pub static MOE_PASS1: AtomicU64 = AtomicU64::new(0);
pub static MOE_HIDDEN: AtomicU64 = AtomicU64::new(0);
pub static MOE_PASS2: AtomicU64 = AtomicU64::new(0);
pub static NORMS: AtomicU64 = AtomicU64::new(0);
pub static ROPE: AtomicU64 = AtomicU64::new(0);
pub static EMBED: AtomicU64 = AtomicU64::new(0);

pub struct Timer(pub &'static AtomicU64, pub std::time::Instant);
impl Timer {
    pub fn start(counter: &'static AtomicU64) -> Self {
        Timer(counter, std::time::Instant::now())
    }
}
impl Drop for Timer {
    fn drop(&mut self) {
        self.0.fetch_add(self.1.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

pub fn report() {
    let ms = |v: &AtomicU64| v.load(Ordering::Relaxed) as f64 / 1e6;
    println!("PROF attn_matvec={:.1}ms attn_serial={:.1}ms oproj={:.1}ms dense={:.1}ms router={:.1}ms moe1={:.1}ms moe_hidden={:.1}ms moe2={:.1}ms norms={:.1}ms rope={:.1}ms embed={:.1}ms",
        ms(&ATTN_MATVEC), ms(&ATTN_SERIAL), ms(&OPROJ), ms(&DENSE_FFN), ms(&MOE_ROUTER), ms(&MOE_PASS1), ms(&MOE_HIDDEN), ms(&MOE_PASS2), ms(&NORMS), ms(&ROPE), ms(&EMBED));
}

pub fn reset() {
    for v in [&ATTN_MATVEC, &ATTN_SERIAL, &OPROJ, &DENSE_FFN, &MOE_ROUTER, &MOE_PASS1, &MOE_HIDDEN, &MOE_PASS2, &NORMS, &ROPE, &EMBED] {
        v.store(0, Ordering::Relaxed);
    }
}
