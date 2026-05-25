
use zirkon_core::iq2dot::*;
use zirkon_core::simd::quantize_q8_k;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn byte(&mut self) -> u8 {
        (self.next() & 0xff) as u8
    }
    fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (self.next() % 10000) as f32 / 10000.0 * (hi - lo)
    }
}

fn gen_weights(rng: &mut Rng, n: usize) -> Vec<u8> {
    let mut raw: Vec<u8> = (0..n / 256 * IQ2XXS_BLK).map(|_| rng.byte()).collect();
    for blk in 0..n / 256 {
        let exp = 8 + (rng.next() % 16) as u16;
        let mant = (rng.next() % 1024) as u16;
        let bits = (exp << 10) | mant;
        raw[blk * IQ2XXS_BLK] = bits as u8;
        raw[blk * IQ2XXS_BLK + 1] = (bits >> 8) as u8;
    }
    raw
}

fn gen_activation(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let mags = [0.5f32, 1.0, 4.0, 20.0];
            let m = mags[(rng.next() % 4) as usize];
            rng.f32(-m, m)
        })
        .collect()
}

fn rel_diff(a: f32, b: f32) -> f32 {
    (a - b).abs() / b.abs().max(1e-6)
}

struct Case {
    raw: Vec<u8>,
    x: Vec<f32>,
    y8: Vec<u8>,
    xeff: Vec<f32>,
    n: usize,
}

fn make_case(rng: &mut Rng, n: usize) -> Case {
    let raw = gen_weights(rng, n);
    let x = gen_activation(rng, n);
    let mut y8 = vec![0u8; n / 256 * Q8K_BLK];
    quantize_q8_k(&x, &mut y8);
    let mut xeff = vec![0f32; n];
    q8k_effective_activation(&y8, n, &mut xeff);
    Case { raw, x, y8, xeff, n }
}

fn oracle(c: &Case) -> f32 {
    let mut scratch = vec![0f32; c.n];

    dot_iq2xxs_dequant_f32(&c.raw, &c.xeff, &mut scratch)
}

#[test]
fn scalar_fused_matches_dequant_oracle() {
    let mut rng = Rng(0x1234_5678_9abc_def0);
    let n = 4096;
    let mut worst = 0f32;
    for trial in 0..30 {
        let c = make_case(&mut rng, n);
        let refr = oracle(&c);
        let got = vec_dot_iq2xxs_q8k_scalar(&c.raw, &c.y8, n);
        let rel = rel_diff(got, refr);
        worst = worst.max(rel);
        if trial < 3 {
            println!("trial {trial}: scalar {got:.6} oracle {refr:.6} rel {rel:.2e}");
        }
        assert!(rel < 5e-4, "scalar vs oracle rel {rel} at trial {trial}");
    }
    println!("scalar-vs-oracle worst rel: {worst:.3e}");
}

#[test]
fn avx2_matches_scalar_and_oracle() {
    if !is_x86_feature_detected!("avx2") {
        eprintln!("skip: no avx2");
        return;
    }
    let mut rng = Rng(0xdead_beef_cafe_f00d);
    let n = 4096;
    let mut worst_s = 0f32;
    let mut worst_o = 0f32;
    for trial in 0..30 {
        let c = make_case(&mut rng, n);
        let refr = oracle(&c);
        let scal = vec_dot_iq2xxs_q8k_scalar(&c.raw, &c.y8, n);
        let got = unsafe { vec_dot_iq2xxs_q8k_avx2(&c.raw, &c.y8, n) };
        let rel_s = rel_diff(got, scal);
        let rel_o = rel_diff(got, refr);
        worst_s = worst_s.max(rel_s);
        worst_o = worst_o.max(rel_o);
        assert!(rel_s < 5e-4, "avx2 vs scalar rel {rel_s} at trial {trial}");
        assert!(rel_o < 5e-4, "avx2 vs oracle rel {rel_o} at trial {trial}");
    }
    println!("avx2 worst rel: vs scalar {worst_s:.3e}, vs oracle {worst_o:.3e}");
}

#[test]
fn dpwssd_bitwise_matches_avx2() {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("avxvnni")) {
        eprintln!("skip: no avxvnni");
        return;
    }
    let mut rng = Rng(0x0bad_f00d_1357_9bdf);
    let n = 4096;
    for trial in 0..30 {
        let c = make_case(&mut rng, n);
        let a = unsafe { vec_dot_iq2xxs_q8k_avx2(&c.raw, &c.y8, n) };
        let b = unsafe { vec_dot_iq2xxs_q8k_dpwssd(&c.raw, &c.y8, n) };

        assert_eq!(a.to_bits(), b.to_bits(), "dpwssd diverged from avx2 at trial {trial}: {a} vs {b}");
    }
    println!("dpwssd bitwise == avx2 across 30 cases");
}

#[test]
fn gather_variants_bitwise_match_avx2() {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("avxvnni")) {
        eprintln!("skip: no avx2/avxvnni");
        return;
    }
    let mut rng = Rng(0x2468_ace0_1357_9bdf);
    let n = 4096;
    for trial in 0..20 {
        let c = make_case(&mut rng, n);
        let a = unsafe { vec_dot_iq2xxs_q8k_avx2(&c.raw, &c.y8, n) };
        let g = unsafe { vec_dot_iq2xxs_q8k_gather(&c.raw, &c.y8, n) };
        let gd = unsafe { vec_dot_iq2xxs_q8k_gather_dpwssd(&c.raw, &c.y8, n) };
        let hy = unsafe { vec_dot_iq2xxs_q8k_hybrid(&c.raw, &c.y8, n) };
        assert_eq!(a.to_bits(), g.to_bits(), "gather diverged at trial {trial}: {a} vs {g}");
        assert_eq!(a.to_bits(), gd.to_bits(), "gather+dpwssd diverged at trial {trial}: {a} vs {gd}");
        assert_eq!(a.to_bits(), hy.to_bits(), "hybrid diverged at trial {trial}: {a} vs {hy}");
    }
    println!("gather and gather+dpwssd bitwise == avx2 across 20 cases");
}

#[test]
fn x2_pairwise_bitwise_matches_single() {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("avxvnni")) {
        eprintln!("skip: no avxvnni");
        return;
    }
    let mut rng = Rng(0x1020_3040_5060_7080);
    let n = 4096;
    for trial in 0..20 {

        let c = make_case(&mut rng, 2 * n);
        let y8 = &c.y8[..n / 256 * Q8K_BLK];
        let rb0 = &c.raw[..n / 256 * IQ2XXS_BLK];
        let rb1 = &c.raw[n / 256 * IQ2XXS_BLK..];
        let mut o = [0f32; 2];
        unsafe { vec_dot_iq2xxs_q8k_x2_gather_dpwssd(rb0, rb1, y8, n, &mut o) };
        let s0 = unsafe { vec_dot_iq2xxs_q8k_gather_dpwssd(rb0, y8, n) };
        let s1 = unsafe { vec_dot_iq2xxs_q8k_gather_dpwssd(rb1, y8, n) };
        assert_eq!(o[0].to_bits(), s0.to_bits(), "row0 diverged at trial {trial}");
        assert_eq!(o[1].to_bits(), s1.to_bits(), "row1 diverged at trial {trial}");
    }
    println!("x2 pairwise bitwise == single-row across 20 cases");
}

#[test]
fn avx512_matches_scalar_when_present() {
    if !(is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vnni"))
    {
        eprintln!("skip: no avx512 on this machine (expected on raptorlake; run on genoa)");
        return;
    }
    let mut rng = Rng(0xabcd_1234_5678_9abc);
    let n = 4096;
    let mut worst = 0f32;
    for trial in 0..30 {
        let c = make_case(&mut rng, n);
        let scal = vec_dot_iq2xxs_q8k_scalar(&c.raw, &c.y8, n);
        let got = unsafe { vec_dot_iq2xxs_q8k_avx512(&c.raw, &c.y8, n) };
        let rel = rel_diff(got, scal);
        worst = worst.max(rel);
        assert!(rel < 5e-4, "avx512 vs scalar rel {rel} at trial {trial}");
    }
    println!("avx512 worst rel vs scalar: {worst:.3e}");
}

#[test]
fn best_dispatch_matches_scalar() {
    let mut rng = Rng(0x5555_aaaa_3333_cccc);
    let n = 4096;
    for trial in 0..10 {
        let c = make_case(&mut rng, n);
        let scal = vec_dot_iq2xxs_q8k_scalar(&c.raw, &c.y8, n);
        let got = vec_dot_iq2xxs_q8k_best(&c.raw, &c.y8, n);
        let rel = rel_diff(got, scal);
        assert!(rel < 5e-4, "best vs scalar rel {rel} at trial {trial}");
    }
    println!("best dispatch agrees with scalar");
}

#[test]
fn zero_activation_edge() {
    let mut rng = Rng(0x1111_2222_3333_4444);
    let n = 2048;
    let raw = gen_weights(&mut rng, n);
    let x = vec![0f32; n];
    let mut y8 = vec![0u8; n / 256 * Q8K_BLK];
    quantize_q8_k(&x, &mut y8);
    let a = vec_dot_iq2xxs_q8k_scalar(&raw, &y8, n);
    assert_eq!(a, 0.0);
    if is_x86_feature_detected!("avx2") {
        let b = unsafe { vec_dot_iq2xxs_q8k_avx2(&raw, &y8, n) };
        assert_eq!(b, 0.0);
    }
    println!("zero activation exact-zero pass");
}

#[test]
fn existing_simd_kernel_agrees() {

    if !is_x86_feature_detected!("avx2") {
        eprintln!("skip: no avx2");
        return;
    }
    let mut rng = Rng(0x7777_8888_9999_aaaa);
    let n = 4096;
    let mut worst = 0f32;
    for _trial in 0..20 {
        let c = make_case(&mut rng, n);
        let mine = unsafe { vec_dot_iq2xxs_q8k_avx2(&c.raw, &c.y8, n) };
        let prod = unsafe { zirkon_core::simd::vec_dot_iq2xxs_q8k(&c.raw, &c.y8, n) };
        let rel = rel_diff(mine, prod);
        worst = worst.max(rel);
        assert!(rel < 1e-5, "port vs production simd rel {rel}");
    }
    println!("port vs production simd.rs worst rel: {worst:.3e}");
}
