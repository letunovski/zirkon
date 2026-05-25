
pub struct Sampler {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    rng: u64,
}

impl Sampler {
    pub fn greedy() -> Self {
        Self { temperature: 0.0, top_k: 0, top_p: 1.0, rng: 0x853c49e6748fea9b }
    }
    pub fn new(temperature: f32, top_k: usize, top_p: f32, seed: u64) -> Self {
        Self { temperature, top_k, top_p, rng: seed | 1 }
    }
    fn next_f32(&mut self) -> f32 {

        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        let v = x.wrapping_mul(0x2545F4914F6CDD1D);
        ((v >> 11) as f64 / (1u64 << 53) as f64) as f32
    }
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.temperature <= 1e-5 {
            return logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i as u32)
                .unwrap();
        }
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let inv_t = 1.0 / self.temperature;

        let mut probs: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i as u32, ((l - max) * inv_t).exp()))
            .collect();

        if self.top_k > 0 && self.top_k < probs.len() {
            probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            probs.truncate(self.top_k);
        }

        if self.top_p < 1.0 {
            if self.top_k == 0 {
                probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            }
            let total: f32 = probs.iter().map(|(_, p)| p).sum();
            let mut cum = 0.0;
            let mut keep = probs.len();
            for (i, (_, p)) in probs.iter().enumerate() {
                cum += p;
                if cum / total > self.top_p && i > 0 {
                    keep = i + 1;
                    break;
                }
            }
            probs.truncate(keep);
        }
        let total: f32 = probs.iter().map(|(_, p)| p).sum();
        let mut r = self.next_f32() * total;
        for (id, p) in &probs {
            r -= p;
            if r <= 0.0 {
                return *id;
            }
        }
        probs.last().map(|(id, _)| *id).unwrap_or(0)
    }
}
