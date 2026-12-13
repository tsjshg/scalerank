//! Time epochs after the first (exclude graph construction and first allocation).
//! cargo run --release -p scalerank --example bench_grad -- 8000 100 2
use scalerank::{Params, Points, Rng, fit};
use std::time::Instant;

fn main() {
    let args: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().unwrap()).collect();
    let [n, epochs, nc] = args[..] else { panic!("expected n epochs components") };
    assert!(epochs > 1);
    let mut rng = Rng::new(10);
    let x: Vec<f32> = (0..n * 32).map(|_| rng.normal() as f32).collect();
    let params = Params { n_epochs: epochs, n_components: nc, seed: 42, ..Params::default() };
    let mut start = Instant::now();
    let result = fit(&Points::new(&x, n, 32), &params, |p| {
        if p.epoch == 1 {
            start = Instant::now();
        }
        true
    });
    let ms = start.elapsed().as_secs_f64() * 1000.0 / (epochs - 1) as f64;
    let checksum = result.embedding.iter().chain(&result.loss_history)
        .fold(0u64, |sum, v| sum.rotate_left(7) ^ v.to_bits());
    println!("{ms:.4} ms/epoch, checksum {checksum:016x}");
}
