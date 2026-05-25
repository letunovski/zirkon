
pub struct TritGroup {
    pub t1: Vec<i8>,
    pub t2: Vec<i8>,
    pub a1: Vec<f32>,
    pub a2: Vec<f32>,
    pub rows: usize,
    pub g: usize,
}

fn ridge2(t1: &[i8], t2: &[i8], w: &[f32], lambda: f32) -> (f32, f32) {
    let mut s11 = 0f64; let mut s12 = 0f64; let mut s22 = 0f64;
    let mut b1 = 0f64; let mut b2 = 0f64;
    for j in 0..w.len() {
        let c1 = t1[j] as f64; let c2 = t2[j] as f64;
        s11 += c1 * c1; s12 += c1 * c2; s22 += c2 * c2;
        b1 += c1 * w[j] as f64; b2 += c2 * w[j] as f64;
    }
    let lam = lambda as f64;
    let a11 = s11 + lam; let a22 = s22 + lam;
    let det = a11 * a22 - s12 * s12;
    if det.abs() < 1e-12 { return (0.0, 0.0); }
    let x1 = (a22 * b1 - s12 * b2) / det;
    let x2 = (a11 * b2 - s12 * b1) / det;
    (x1 as f32, x2 as f32)
}

fn trit_update(w: &[f32], a1: f32, a2: f32, t1: &mut [i8], t2: &mut [i8]) {

    const COMBOS: [(i8, i8); 9] = [
        (-1,-1),(-1,0),(-1,1),(0,-1),(0,0),(0,1),(1,-1),(1,0),(1,1),
    ];
    for j in 0..w.len() {
        let wj = w[j];
        let mut best = (0i8, 0i8);
        let mut be = f32::INFINITY;
        for (c1, c2) in COMBOS {
            let r = wj - a1 * c1 as f32 - a2 * c2 as f32;
            let e = r * r;
            if e < be { be = e; best = (c1, c2); }
        }
        t1[j] = best.0;
        t2[j] = best.1;
    }
}

pub fn quantize_rows(w: &[Vec<f32>], tmax: usize, eps: f32) -> Vec<(Vec<i8>, Vec<i8>, f32, f32)> {
    w.iter().map(|row| {
        let mut t1: Vec<i8> = row.iter().map(|&v| v.signum() as i8).collect();
        let mut t2: Vec<i8> = t1.clone();
        let (mut a1, mut a2) = (1.0f32, 1.0f32);
        let mut lambda = 1e-8f32;
        for _ in 0..tmax {
            let (na1, na2) = ridge2(&t1, &t2, row, lambda);
            let da = (na1 - a1).abs().max((na2 - a2).abs());
            a1 = na1; a2 = na2;
            trit_update(row, a1, a2, &mut t1, &mut t2);

            let mut s11 = 0f32; let mut s12 = 0f32; let mut s22 = 0f32;
            for j in 0..row.len() {
                s11 += (t1[j] * t1[j]) as f32;
                s12 += (t1[j] * t2[j]) as f32;
                s22 += (t2[j] * t2[j]) as f32;
            }
            let n1 = (s11 * s11 + 2.0 * s12 * s12 + s22 * s22).sqrt();
            let det = s11 * s22 - s12 * s12;
            if det.abs() > 1e-9 {
                let i11 = s22 / det; let i12 = -s12 / det; let i22 = s11 / det;
                let n2 = (i11 * i11 + 2.0 * i12 * i12 + i22 * i22).sqrt();
                let kappa = n1 * n2;
                if kappa >= 1e12 { lambda = (lambda * (kappa / 1e12f32).sqrt()).min(1.0); }
            }
            if da < eps { break; }
        }
        (t1, t2, a1, a2)
    }).collect()
}

pub fn quantize_rows_grouped(w: &[Vec<f32>], g: usize, tmax: usize, eps: f32) -> Vec<Vec<(Vec<i8>, Vec<i8>, f32, f32)>> {
    w.iter().map(|row| {
        row.chunks(g).map(|chunk| {
            let cv: Vec<f32> = chunk.to_vec();
            quantize_rows(&[cv], tmax, eps).into_iter().next().unwrap()
        }).collect()
    }).collect()
}

pub fn reconstruct_row(groups: &[(Vec<i8>, Vec<i8>, f32, f32)], out: &mut [f32]) {
    let mut off = 0usize;
    for (t1, t2, a1, a2) in groups {
        for j in 0..t1.len() {
            out[off + j] = a1 * t1[j] as f32 + a2 * t2[j] as f32;
        }
        off += t1.len();
    }
}

pub fn rel_error(row: &[f32], t1: &[i8], t2: &[i8], a1: f32, a2: f32) -> f32 {
    let mut num = 0f64; let mut den = 0f64;
    for j in 0..row.len() {
        let r = row[j] - a1 * t1[j] as f32 - a2 * t2[j] as f32;
        num += (r * r) as f64;
        den += (row[j] * row[j]) as f64;
    }
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pseudo_rand_row(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed;
        (0..n).map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 33) as f32 / (1u32 << 31) as f32) - 0.5
        }).collect()
    }
    #[test]
    fn converges_and_beats_sign_only() {
        let row = pseudo_rand_row(128, 42);
        let out = quantize_rows(&[row.clone()], 50, 1e-4);
        let (t1, t2, a1, a2) = &out[0];
        let e2 = rel_error(&row, t1, t2, *a1, *a2);

        let s: Vec<i8> = row.iter().map(|&v| v.signum() as i8).collect();
        let num: f32 = row.iter().zip(&s).map(|(w, c)| w * *c as f32).sum();
        let den: f32 = s.iter().map(|c| (*c * *c) as f32).sum();
        let sc = num / den.max(1e-9);
        let e1 = rel_error(&row, &s, &vec![0i8; row.len()], sc, 0.0);
        eprintln!("dual-plane rel_err {e2:.4} vs single-sign {e1:.4}");
        assert!(e2 < e1 * 0.75, "dual plane must beat single sign baseline substantially");
        assert!(e2 < 0.5, "should capture half the energy at least");
    }
}
