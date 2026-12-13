//! Run with cargo run --release -p scalerank --example bench_pool -- 16000 32 30
use scalerank::{Points, Rng, knn::knn_exact, ranks::RankTable};
use std::time::Instant;

fn main() {
    let args: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    let [n, d, k] = args[..] else { panic!("expected n d kmax") };
    let mut rng = Rng::new(1);
    let data: Vec<f32> = (0..n * d).map(|_| rng.normal() as f32).collect();
    let p = Points::new(&data, n, d);
    let graph = knn_exact(&p, None, k);
    let mut times = Vec::new();
    for _ in 0..5 {
        let start = Instant::now();
        let t = RankTable::build(&p, &graph, k, 200.0, 4.0, 16, &mut Rng::new(0));
        times.push(start.elapsed());
        std::hint::black_box(&t);
    }
    times.sort();
    println!("{n} x {d}, k={k}: median {:?}", times[2]);
}
