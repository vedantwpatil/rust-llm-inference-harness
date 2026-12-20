use std::{env, hint::black_box, process, time::Instant};

#[inline(never)]
fn dot_serial(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[inline(never)]
fn dot_acc<const N: usize>(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0_f32; N];
    let a_chunks = a.chunks_exact(N);
    let b_chunks = b.chunks_exact(N);
    let a_rem = a_chunks.remainder();
    let b_rem = b_chunks.remainder();

    for (ca, cb) in a_chunks.zip(b_chunks) {
        for lane in 0..N {
            acc[lane] += ca[lane] * cb[lane];
        }
    }

    let mut rem = 0.0_f32;
    for i in 0..a_rem.len() {
        rem += a_rem[i] * b_rem[i];
    }

    acc.iter().sum::<f32>() + rem
}

#[inline(never)]
fn dot_acc_fma<const N: usize>(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0_f32; N];
    let a_chunks = a.chunks_exact(N);
    let b_chunks = b.chunks_exact(N);
    let a_rem = a_chunks.remainder();
    let b_rem = b_chunks.remainder();

    for (ca, cb) in a_chunks.zip(b_chunks) {
        for lane in 0..N {
            acc[lane] = ca[lane].mul_add(cb[lane], acc[lane]);
        }
    }

    let mut rem = 0.0_f32;
    for i in 0..a_rem.len() {
        rem = a_rem[i].mul_add(b_rem[i], rem);
    }

    acc.iter().sum::<f32>() + rem
}

fn bench_variant(
    len: usize,
    iters: usize,
    mut func: impl FnMut() -> f32,
) -> (f64, f32) {
    let mut out = 0.0_f32;
    for _ in 0..(iters / 10).max(50) {
        out = black_box(func());
    }

    let mut best_ns = f64::INFINITY;
    for _ in 0..7 {
        let start = Instant::now();
        let mut sink = 0.0_f32;
        for _ in 0..iters {
            sink += black_box(func());
        }
        black_box(sink);
        let ns = start.elapsed().as_nanos() as f64 / (iters * len) as f64;
        if ns < best_ns {
            best_ns = ns;
        }
    }

    (best_ns, out)
}

struct Row {
    name: &'static str,
    ns_per_elem: f64,
    gflops: f64,
    diff: f32,
}

fn main() {
    let len: usize = env::args()
        .nth(1)
        .map(|s| {
            s.parse().unwrap_or_else(|_| {
                eprintln!("invalid len: {s}");
                process::exit(1);
            })
        })
        .unwrap_or(3072);

    if len == 0 {
        eprintln!("len must be at least 1");
        process::exit(1);
    }

    let a: Vec<f32> = (0..len)
        .map(|i| ((i % 97) as f32 - 48.0) * 0.01)
        .collect();
    let b: Vec<f32> = (0..len)
        .map(|i| (((i * 13) % 89) as f32 - 44.0) * 0.01)
        .collect();

    let iters = (80_000_000 / len).max(1);
    let variants: [(&'static str, fn(&[f32], &[f32]) -> f32); 6] = [
        ("serial (.sum())", dot_serial),
        ("acc_4  (1 vec reg)", dot_acc::<4>),
        ("acc_8  (2 vec regs, ops::dot)", dot_acc::<8>),
        ("acc_16 (4 vec regs)", dot_acc::<16>),
        ("acc_8  + mul_add", dot_acc_fma::<8>),
        ("acc_16 + mul_add", dot_acc_fma::<16>),
    ];

    let mut rows = Vec::with_capacity(variants.len());
    let mut serial_val = 0.0_f32;
    let mut serial_ns = 0.0_f64;

    for (idx, (name, kernel)) in variants.iter().enumerate() {
        let (ns_per_elem, val) = bench_variant(len, iters, || {
            kernel(black_box(&a), black_box(&b))
        });
        if idx == 0 {
            serial_val = val;
            serial_ns = ns_per_elem;
        }
        rows.push(Row {
            name,
            ns_per_elem,
            gflops: 2.0 / ns_per_elem,
            diff: (val - serial_val).abs(),
        });
    }

    let max_gflops = rows
        .iter()
        .map(|r| r.gflops)
        .fold(0.0_f64, f64::max);
    let kb_per_vec = (len * size_of::<f32>()) as f64 / 1024.0;

    println!(
        "1-core dot microbenchmark (len={len}, {kb_per_vec:.1} KB/vec, iters={iters}, best of 7)"
    );
    println!(
        "{:<29} {:>8} {:>9} {:>8} {:>11}  throughput",
        "variant", "ns/elem", "GFLOP/s", "speedup", "|diff|"
    );
    println!("{}", "-".repeat(98));

    for row in &rows {
        let speedup = serial_ns / row.ns_per_elem;
        let bar_len = ((row.gflops / max_gflops) * 28.0).round() as usize;
        let bar = "█".repeat(bar_len);
        println!(
            "{:<29} {:>8.4} {:>9.2} {:>7.2}x {:>11.2e}  {bar}",
            row.name, row.ns_per_elem, row.gflops, speedup, row.diff
        );
    }
}
