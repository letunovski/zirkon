use zirkon_core::bw;

fn print_report(r: &bw::ProbeReport, chk_hex: bool) {
    if chk_hex {
        println!(
            "  t={:2}  {:7.2} GB/s  ({:7.1} ms)  [chk {:x}]",
            r.threads, r.gbps, r.millis, r.checksum as u64
        );
    } else {
        println!(
            "  t={:2}  {:7.2} GB/s  ({:7.1} ms)  [chk {:12.2}]",
            r.threads, r.gbps, r.millis, r.checksum
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("bench");

    match cmd {
        "bench" => {
            println!("zirkon bandwidth probe v0.3 (reps=3, best-of)");

            let size = 512 * 1024 * 1024usize;
            println!("== stream_read (512 MiB) ==");
            for threads in [1, 2, 4, 6, 8, 12] {
                print_report(&bw::probe_stream_read(size, threads), true);
            }
            println!();

            let cols = 4096usize;
            let rows = 32768usize;
            let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.001).sin()).collect();
            println!(
                "== matvec_q4k_scalar ({}x{}, {:.1} MiB matrix) ==",
                rows,
                cols,
                (rows * (cols / bw::QK) * bw::BLOCK_BYTES) as f64 / 1048576.0
            );
            for threads in [1, 4, 8] {
                print_report(&bw::probe_matvec(rows, cols, threads, &x), false);
            }
            println!();
            #[cfg(target_arch = "x86_64")]
            {
                println!("== matvec_q4k_avx2 (reps=3) ==");
                for threads in [1, 2, 4, 6, 8, 10, 12, 16] {
                    print_report(&bw::avx2::probe_matvec_avx2_cfg(rows, cols, threads, &x, 3, false), false);
                }
                println!();
                println!("== matvec_q4k_avx2 + prefetch (reps=3) ==");
                for threads in [1, 4, 8, 12] {
                    print_report(&bw::avx2::probe_matvec_avx2_cfg(rows, cols, threads, &x, 3, true), false);
                }

                println!();
                println!("== matvec_bf16_avx2 (reps=3) ==");
                for threads in [1, 4, 8, 12] {
                    print_report(&bw::bf16::probe_matvec_bf16(rows / 4, cols, threads, &x, 3), false);
                }
                println!();
                println!("== correctness spot check: scalar vs avx2 row 0/1000 ==");
                let mat = bw::Q4kMatrix::new(2048, cols);
                let xsum = bw::avx2::xsum_windows(&x);
                for r in [0usize, 1000] {
                    let s = bw::matvec_row_scalar(mat.row_slice(r), &x);
                    let a = unsafe { bw::avx2::matvec_row_avx2(mat.row_slice(r), &x, &xsum) };
                    println!(
                        "  row {:5}: scalar {:14.4}  avx2 {:14.4}  diff {:.6}",
                        r, s, a, (s - a).abs()
                    );
                }
            }
        }
        other => {
            eprintln!("unknown command: {other}");
            std::process::exit(2);
        }
    }
}
