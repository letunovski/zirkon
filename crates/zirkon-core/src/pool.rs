
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::cell::UnsafeCell;
use std::sync::{Condvar, Mutex};

pub static SPIN_BUDGET: AtomicU32 = AtomicU32::new(100000);

pub static POOL_WORK_NS: AtomicU64 = AtomicU64::new(0);

pub static POOL_SPAN_NS: AtomicU64 = AtomicU64::new(0);

static REQUESTED_THREADS: AtomicUsize = AtomicUsize::new(0);
static POOL_READY: AtomicBool = AtomicBool::new(false);

pub fn set_thread_count(n: usize) -> bool {
    REQUESTED_THREADS.store(n.max(1), Ordering::Relaxed);
    !POOL_READY.load(Ordering::Acquire)
}

type JobFn = dyn Fn(usize, usize) + Sync + 'static;

struct JobSlot {

    func: UnsafeCell<Option<(*const JobFn, usize)>>,
    next: AtomicUsize,
    chunk: UnsafeCell<usize>,
    active: AtomicUsize,
}

unsafe impl Send for JobSlot {}
unsafe impl Sync for JobSlot {}

pub struct Pool {
    slot: std::sync::Arc<JobSlot>,
    epoch: std::sync::Arc<AtomicU64>,
    wake: std::sync::Arc<(Mutex<bool>, Condvar)>,
    pub n_threads: usize,
}

static mut POOL: Option<Pool> = None;
static POOL_INIT: std::sync::Once = std::sync::Once::new();

pub fn pool() -> &'static Pool {
    unsafe {
        if let Ok(v) = std::env::var("ZK_SPIN_BUDGET") {
            if let Ok(n) = v.parse::<u32>() {
                SPIN_BUDGET.store(n, Ordering::Relaxed);
            }
        }
        POOL_INIT.call_once(|| {
            let requested = REQUESTED_THREADS.load(Ordering::Relaxed);
            let n = if requested != 0 {
                requested
            } else {
                std::env::var("ZK_THREADS")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| {

                        let logical = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8);
                        logical.min(10)
                    })
            };
            POOL = Some(Pool::new(n));
            POOL_READY.store(true, Ordering::Release);
        });
        (&*std::ptr::addr_of!(POOL)).as_ref().unwrap()
    }
}

impl Pool {
    fn new(n_threads: usize) -> Self {
        let slot = std::sync::Arc::new(JobSlot {
            func: UnsafeCell::new(None),
            next: AtomicUsize::new(0),
            chunk: UnsafeCell::new(1),
            active: AtomicUsize::new(0),
        });
        let epoch = std::sync::Arc::new(AtomicU64::new(0));
        let wake = std::sync::Arc::new((Mutex::new(false), Condvar::new()));
        for _ in 1..n_threads {
            let slot = slot.clone();
            let epoch = epoch.clone();
            let wake = wake.clone();
            std::thread::spawn(move || {
                let mut seen = 0u64;
                loop {

                    let mut spins = 0u32;
                    let e = loop {
                        let e = epoch.load(Ordering::Acquire);
                        if e != seen {
                            break e;
                        }
                        spins += 1;
                        let budget = SPIN_BUDGET.load(Ordering::Relaxed);
                        if spins > budget {
                            let (lock, cvar) = &*wake;
                            let mut guard = lock.lock().unwrap();
                            while epoch.load(Ordering::Acquire) == seen {
                                let (g, timeout) = cvar
                                    .wait_timeout(guard, std::time::Duration::from_millis(2))
                                    .unwrap();
                                guard = g;
                                if timeout.timed_out() && epoch.load(Ordering::Acquire) == seen {

                                }
                            }
                            drop(guard);
                            break epoch.load(Ordering::Acquire);
                        }
                        std::hint::spin_loop();
                    };
                    seen = e;

                    let tw = std::time::Instant::now();
                    unsafe {
                        if let Some((func, total)) = *slot.func.get() {
                            let func = &*func;
                            let chunk = *slot.chunk.get();
                            loop {
                                let start = slot.next.fetch_add(chunk, Ordering::Relaxed);
                                if start >= total {
                                    break;
                                }
                                let end = (start + chunk).min(total);
                                func(start, end);
                            }
                        }
                    }
                    POOL_WORK_NS.fetch_add(tw.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    slot.active.fetch_sub(1, Ordering::Release);
                }
            });
        }
        Pool { slot, epoch, wake, n_threads }
    }

    pub fn submit(&self, total: usize, chunk_size: usize, func: &(dyn Fn(usize, usize) + Sync)) {
        if total == 0 {
            return;
        }
        let f_static: &JobFn = unsafe { std::mem::transmute(func) };
        unsafe {
            *self.slot.chunk.get() = chunk_size.max(1);
            *self.slot.func.get() = Some((f_static as *const JobFn, total));
        }
        self.slot.next.store(0, Ordering::Release);
        self.slot.active.store(self.n_threads - 1, Ordering::Release);
        self.epoch.fetch_add(1, Ordering::Release);
        {
            let (lock, cvar) = &*self.wake;
            let _g = lock.lock().unwrap();
            cvar.notify_all();
        }
    }

    pub fn participate(&self, total: usize, chunk_size: usize, func: &(dyn Fn(usize, usize) + Sync)) {
        let chunk = chunk_size.max(1);
        loop {
            let start = self.slot.next.fetch_add(chunk, Ordering::Relaxed);
            if start >= total {
                break;
            }
            let end = (start + chunk).min(total);
            func(start, end);
        }
    }

    pub fn wait(&self) {
        while self.slot.active.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        unsafe {
            *self.slot.func.get() = None;
        }
    }

    pub fn run<F: Fn(usize, usize) + Sync>(&self, total: usize, chunk_size: usize, func: F) {
        if total == 0 {
            return;
        }
        if self.n_threads == 1 {
            func(0, total);
            return;
        }
        let t0 = std::time::Instant::now();
        self.submit(total, chunk_size, &func);
        let tp = std::time::Instant::now();
        self.participate(total, chunk_size, &func);
        POOL_WORK_NS.fetch_add(tp.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.wait();
        let wall = t0.elapsed().as_nanos() as u64;
        POOL_SPAN_NS.fetch_add(wall * self.n_threads as u64, Ordering::Relaxed);
    }
}

pub fn parallel_for<F: Fn(usize, usize) + Sync>(total: usize, approx_bytes_per_item: usize, func: F) {
    let p = pool();

    let target_bytes = 64 * 1024usize;
    let chunk = (target_bytes / approx_bytes_per_item.max(1)).max(1);
    p.run(total, chunk, func);
}

impl Pool {

    pub fn new_pinned(n_threads: usize, pin_cpus: &[usize]) -> Self {
        let slot = std::sync::Arc::new(JobSlot {
            func: UnsafeCell::new(None),
            next: AtomicUsize::new(0),
            chunk: UnsafeCell::new(1),
            active: AtomicUsize::new(0),
        });
        let epoch = std::sync::Arc::new(AtomicU64::new(0));
        let wake = std::sync::Arc::new((Mutex::new(false), Condvar::new()));
        for w in 1..n_threads {
            let slot = slot.clone();
            let epoch = epoch.clone();
            let wake = wake.clone();
            let cpu = pin_cpus.get(w).copied();
            std::thread::spawn(move || {
                if let Some(c) = cpu {
                    crate::numa::pin_current_thread(c);
                }
                let mut seen = 0u64;
                loop {
                    let mut spins = 0u32;
                    let e = loop {
                        let e = epoch.load(Ordering::Acquire);
                        if e != seen {
                            break e;
                        }
                        spins += 1;
                        let budget = SPIN_BUDGET.load(Ordering::Relaxed);
                        if spins > budget {
                            let (lock, cvar) = &*wake;
                            let mut guard = lock.lock().unwrap();
                            while epoch.load(Ordering::Acquire) == seen {
                                let (g, timeout) = cvar
                                    .wait_timeout(guard, std::time::Duration::from_millis(2))
                                    .unwrap();
                                guard = g;
                                if timeout.timed_out() && epoch.load(Ordering::Acquire) == seen {

                                }
                            }
                            drop(guard);
                            break epoch.load(Ordering::Acquire);
                        }
                        std::hint::spin_loop();
                    };
                    seen = e;
                    unsafe {
                        if let Some((func, total)) = *slot.func.get() {
                            let func = &*func;
                            let chunk = *slot.chunk.get();
                            loop {
                                let start = slot.next.fetch_add(chunk, Ordering::Relaxed);
                                if start >= total {
                                    break;
                                }
                                let end = (start + chunk).min(total);
                                func(start, end);
                            }
                        }
                    }
                    slot.active.fetch_sub(1, Ordering::Release);
                }
            });
        }
        Pool { slot, epoch, wake, n_threads }
    }
}

pub struct NodePools {
    pub topo: crate::numa::Topology,
    pub pools: Vec<std::sync::Arc<Pool>>,
}

static mut NODE_POOLS: Option<NodePools> = None;
static NP_INIT: std::sync::Once = std::sync::Once::new();

pub fn node_pools() -> &'static NodePools {
    unsafe {
        NP_INIT.call_once(|| {
            let topo = crate::numa::detect();
            let multi = topo.n_nodes() > 1;
            let mut pools = Vec::new();
            for node in &topo.nodes {

                let n_logical = node.cpus.len();
                let halve = std::env::var("ZK_SMT_HALVE").is_ok();
                let n = if halve { (n_logical / 2).max(2).min(32) } else { n_logical.max(2).min(64) };
                let pin: &[usize] = if multi { &node.cpus } else { &[] };
                pools.push(std::sync::Arc::new(Pool::new_pinned(n, pin)));
            }
            NODE_POOLS = Some(NodePools { topo, pools });
        });
        (&*std::ptr::addr_of!(NODE_POOLS)).as_ref().unwrap()
    }
}

pub fn parallel_for_split<F: Fn(usize, usize) + Sync>(total: usize, approx_bytes_per_item: usize, func: F) {
    parallel_for_split_node(total, approx_bytes_per_item, |_, r0, r1| func(r0, r1));
}

pub fn parallel_for_split_node<F: Fn(usize, usize, usize) + Sync>(total: usize, approx_bytes_per_item: usize, func: F) {
    let np = node_pools();
    if np.topo.is_single() {
        parallel_for(total, approx_bytes_per_item, |r0, r1| func(0, r0, r1));
        return;
    }
    let n_nodes = np.pools.len();
    let target_bytes = 64 * 1024usize;
    let chunk = (target_bytes / approx_bytes_per_item.max(1)).max(1);

    let bounds: Vec<(usize, usize)> = (0..n_nodes)
        .map(|i| (total * i / n_nodes, total * (i + 1) / n_nodes))
        .collect();

    let func = &func;
    let mut closures: Vec<Option<Box<dyn Fn(usize, usize) + Sync>>> = (0..n_nodes).map(|_| None).collect();
    for i in 1..n_nodes {
        let (a, b) = bounds[i];
        if a < b {
            closures[i] = Some(Box::new(move |s: usize, e: usize| func(i, a + s, a + e)));
        }
    }
    for i in 1..n_nodes {
        let (a, b) = bounds[i];
        if a < b {
            let c = closures[i].as_ref().unwrap();
            np.pools[i].submit(b - a, chunk, &**c);
        }
    }
    {
        let (a, b) = bounds[0];
        if a < b {

            let f0 = |s: usize, e: usize| func(0, a + s, a + e);
            np.pools[0].run(b - a, chunk, f0);
        }
    }
    for i in 1..n_nodes {
        let (a, b) = bounds[i];
        if a < b {
            np.pools[i].wait();
        }
    }
}

pub fn parallel_for_routed<F, O>(total: usize, approx_bytes_per_item: usize, owner_of: O, func: F)
where
    F: Fn(usize) + Sync,
    O: Fn(usize) -> usize + Sync,
{
    let np = node_pools();
    if np.topo.is_single() {
        parallel_for(total, approx_bytes_per_item, move |t0, t1| {
            for t in t0..t1 {
                func(t);
            }
        });
        return;
    }
    let n_nodes = np.pools.len();
    let mut buckets: Vec<Vec<usize>> = (0..n_nodes).map(|_| Vec::new()).collect();
    for t in 0..total {
        buckets[owner_of(t).min(n_nodes - 1)].push(t);
    }
    let func = &func;
    let mut jobs: Vec<(usize, usize, Box<dyn Fn(usize, usize) + Sync>, std::sync::Arc<Vec<usize>>)> = Vec::new();
    let mut main_bucket: Vec<usize> = std::mem::take(&mut buckets[0]);
    for nd in 1..n_nodes {
        if buckets[nd].is_empty() {
            continue;
        }
        let bkt = std::sync::Arc::new(std::mem::take(&mut buckets[nd]));
        let bktc = bkt.clone();
        let len = bkt.len();
        jobs.push((nd, len, Box::new(move |s: usize, e: usize| {
            for i in s..e {
                func(bktc[i]);
            }
        }), bkt));
    }
    for (nd, len, c, _) in &jobs {
        node_pools().pools[*nd].submit(*len, 1, &**c);
    }
    if !main_bucket.is_empty() {
        let bkt = std::mem::take(&mut main_bucket);
        node_pools().pools[0].run(bkt.len(), 1, |s, e| {
            for i in s..e {
                func(bkt[i]);
            }
        });
    }
    for (nd, _, _, _) in &jobs {
        node_pools().pools[*nd].wait();
    }
}

pub fn pool_utilization() -> (f64, u64, u64) {
    let w = POOL_WORK_NS.load(Ordering::Relaxed);
    let s = POOL_SPAN_NS.load(Ordering::Relaxed);
    let u = if s > 0 { w as f64 / s as f64 } else { 0.0 };
    (u, w, s)
}

pub fn pool_utilization_reset() {
    POOL_WORK_NS.store(0, Ordering::Relaxed);
    POOL_SPAN_NS.store(0, Ordering::Relaxed);
}
