
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

pub struct MoeObs {
    pub acc: HashMap<(usize, usize), (f64, u64)>,
    pub n_layer: usize,
    pub n_expert: usize,
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static OBS: Mutex<Option<MoeObs>> = Mutex::new(None);

pub fn moe_obs_init(n_layer: usize, n_expert: usize) {
    ENABLED.store(std::env::var("ZK_MOE_OBS").is_ok(), Ordering::Relaxed);
    if ENABLED.load(Ordering::Relaxed) {
        *OBS.lock().unwrap() = Some(MoeObs {
            acc: HashMap::new(),
            n_layer,
            n_expert,
        });
    }
}

#[inline]
pub fn moe_obs_on() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

#[inline]
pub fn moe_obs_record(layer: usize, expert: usize, gate_w: f32, out: &[f32]) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let norm: f64 = out
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt();
    if let Some(obs) = OBS.lock().unwrap().as_mut() {
        let e = obs.acc.entry((layer, expert)).or_insert((0.0, 0));
        e.0 += gate_w as f64 * norm;
        e.1 += 1;
    }
}

pub fn moe_obs_dump(path: &str) -> Result<String, String> {
    let guard = OBS.lock().unwrap();
    let obs = guard.as_ref().ok_or("observer not initialized")?;
    let mut lines = String::from("layer,expert,sum,count,mean\n");
    for il in 0..obs.n_layer {
        for e in 0..obs.n_expert {
            let (sum, cnt) = obs.acc.get(&(il, e)).copied().unwrap_or((0.0, 0));
            let mean = if cnt > 0 { sum / cnt as f64 } else { 0.0 };
            lines.push_str(&format!("{il},{e},{sum},{cnt},{mean}\n"));
        }
    }
    std::fs::write(path, &lines).map_err(|e| e.to_string())?;
    Ok(format!(
        "dumped {} layer-expert rows to {path}",
        obs.n_layer * obs.n_expert
    ))
}

pub fn moe_obs_take() -> Option<HashMap<(usize, usize), (f64, u64)>> {
    let mut guard = OBS.lock().unwrap();
    let obs = guard.as_mut()?;
    Some(std::mem::take(&mut obs.acc))
}
