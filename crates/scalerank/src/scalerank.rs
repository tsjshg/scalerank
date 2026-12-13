//! ScaleRank optimiser on the N^2-free rank tables (port of drbench's
//! `ScaleRankFast`).
//!
//! Each group is an anchor i, a scale K ~ p(K) (K^-gamma, or a log-normal
//! band), one in-neighbour j of rank <= K and `n_neg` out-neighbours of rank
//! > K; the loss is -log(q_ij / (q_ij + w sum_m q_im)), q = 1 / (1 + d^2).
//!
//! * Negatives come from `n_cand` fresh uniform candidates per anchor and
//!   epoch (shared within blocks of `block` anchors), ranked via the table.
//! * In-neighbours of rank <= `r_pool` come from the table (kNN list and pool,
//!   weighted by the points they stand for), above it from the fresh
//!   candidates.  Pool landmarks get no gradient (`pool_stopgrad`), otherwise
//!   a few landmarks would be dragged by a large share of the data.
//! * Optionally (`dens_lambda` > 0, after densMAP, Narayan et al. 2021) the
//!   last `dens_frac` of the epochs also maximise the Pearson correlation of
//!   local log radii between input and embedding.  Ranks are invariant to
//!   the local scale, so the rank loss alone keeps no density information.

use crate::knn::{Knn, knn_exact};
use crate::nndescent::{NnDescentParams, knn_nndescent};
use crate::par;
use crate::pca::pca;
use crate::points::{Points, dist};
use crate::ranks::RankTable;
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Init {
    Pca,
    Random,
}

#[derive(Clone, Debug)]
pub struct Params {
    pub gamma: f64,
    /// with `k0`, a log-normal band around k0 of log-width `width` instead of K^-gamma
    pub k0: Option<f64>,
    pub width: f64,
    pub n_components: usize,
    pub n_epochs: usize,
    pub per_point: usize,
    pub n_neg: usize,
    pub lr: f64,
    pub init: Init,
    pub init_scale: f64,
    pub kmax: usize,
    pub n_cand: usize,
    pub pool_ratio: f64,
    pub pool_per_level: usize,
    /// fresh candidates take over from the pool above the rank where
    /// ~fresh_min of them are expected per stratum of that size
    pub fresh_min: f64,
    pub pool_stopgrad: bool,
    /// Z = q_ij + w sum_m q_im with w = ((N - 1 - K) / Q)^neg_scale.  0 is the
    /// plain sampled softmax, whose repulsion weakens as N grows (with Q fixed
    /// it drifts from t-SNE-like towards UMAP-like, Damrich et al. 2023).
    pub neg_scale: f64,
    pub block: usize,
    pub seed: u64,
    /// weight of the density term, loss -dens_lambda * n * corr(r_emb, r_in); 0 = off
    pub dens_lambda: f64,
    /// share of the epochs (the last ones) that use the density term
    pub dens_frac: f64,
    /// neighbours that define the local radius r_i = ln(mean_j d_ij^2)
    pub dens_k: usize,
    /// target radii (one per point) instead of the ones measured in the input
    pub dens_target: Option<Vec<f64>>,
    /// measure the embedding's radii over its own `dens_k` nearest neighbours,
    /// recomputed every `dens_refresh` epochs, instead of the input's
    pub dens_own: bool,
    pub dens_refresh: usize,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            gamma: 1.0,
            k0: None,
            width: 1.0,
            n_components: 2,
            n_epochs: 800,
            per_point: 8,
            n_neg: 20,
            lr: 1.0,
            init: Init::Pca,
            init_scale: 1.0,
            kmax: 100,
            n_cand: 64,
            pool_ratio: 4.0,
            pool_per_level: 16,
            fresh_min: 4.0,
            pool_stopgrad: true,
            neg_scale: 0.0,
            block: 16,
            seed: 0,
            dens_lambda: 0.0,
            dens_frac: 0.3,
            dens_k: 30,
            dens_target: None,
            dens_own: false,
            dens_refresh: 10,
        }
    }
}

impl Params {
    /// Check structural constraints before allocating the neighbour lists.
    pub fn validate(&self) -> Result<(), &'static str> {
        crate::ranks::validate_pool_ratio(self.pool_ratio)?;
        if self.kmax == 0 {
            return Err("kmax must be positive");
        }
        if !(1..=MAX_COMPONENTS).contains(&self.n_components) {
            return Err("n_components must be between 1 and 8");
        }
        if self.per_point == 0 {
            return Err("per_point must be positive");
        }
        if self.n_cand == 0 {
            return Err("n_cand must be positive");
        }
        if self.n_neg == 0 {
            return Err("n_neg must be positive");
        }
        Ok(())
    }
}

/// p(K) for K = 1..n-2 (index 0 is K = 1).
pub fn scale_profile(n: usize, gamma: f64, k0: Option<f64>, width: f64) -> Vec<f64> {
    let p: Vec<f64> = (1..n - 1)
        .map(|k| {
            let k = k as f64;
            match k0 {
                None => k.powf(-gamma),
                Some(k0) => (-(k.ln() - k0.ln()).powi(2) / (2.0 * width * width)).exp() / k,
            }
        })
        .collect();
    let s: f64 = p.iter().sum();
    p.into_iter().map(|x| x / s).collect()
}

/// Progress report handed to the callback after every epoch.
pub struct Progress<'a> {
    pub epoch: usize,
    pub n_epochs: usize,
    pub loss: f64,
    pub embedding: &'a [f64],
}

pub struct Fit {
    /// n x n_components, row-major
    pub embedding: Vec<f64>,
    pub loss_history: Vec<f64>,
    /// mean number of rank-table entries per point
    pub table_len: f64,
    /// corr(r_emb, r_in) at the end (NaN without the density term)
    pub dens_corr: f64,
}

const MAX_COMPONENTS: usize = 8;

/// Initial layout: PCA (or Gaussian) scaled so the first axis has standard
/// deviation `init_scale`.
pub fn initial_layout(p: &Points, params: &Params, rng: &mut Rng) -> Vec<f64> {
    let nc = params.n_components;
    let mut y = match params.init {
        Init::Pca => pca(p, nc, rng),
        Init::Random => (0..p.n * nc).map(|_| rng.normal()).collect(),
    };
    let n = p.n as f64;
    let mean = (0..p.n).map(|i| y[i * nc]).sum::<f64>() / n;
    let sd = ((0..p.n).map(|i| (y[i * nc] - mean).powi(2)).sum::<f64>() / n).sqrt();
    let s = params.init_scale / sd.max(1e-12);
    y.iter_mut().for_each(|v| *v *= s);
    y
}

/// Search used for the initial input-space neighbour graph only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnnMethod {
    Exact,
    NnDescent,
}

/// Runs ScaleRank.  `on_epoch` is called after every epoch; returning false
/// stops early (the embedding so far is returned).
pub fn fit(p: &Points, params: &Params, on_epoch: impl FnMut(&Progress) -> bool) -> Fit {
    fit_with_method(p, params, KnnMethod::Exact, on_epoch)
}

/// Like [`fit`], with an explicit initial neighbour search. NN-descent
/// uses the fit seed independently of the optimiser's random stream.
pub fn fit_with_method(
    p: &Points, params: &Params, method: KnnMethod, on_epoch: impl FnMut(&Progress) -> bool,
) -> Fit {
    assert!(p.n >= 4, "need at least 4 points");
    params.validate().expect("invalid fit parameters");
    let k = params.kmax.min(p.n - 2);
    let knn = match method {
        KnnMethod::Exact => knn_exact(p, None, k),
        KnnMethod::NnDescent => knn_nndescent(p, k, &NnDescentParams {
            seed: params.seed,
            ..Default::default()
        }),
    };
    fit_with_knn(p, &knn, params, on_epoch)
}

/// [`fit`] with a precomputed kNN list (at least `min(kmax, n-2)` neighbours).
pub fn fit_with_knn(p: &Points, knn: &Knn, params: &Params, mut on_epoch: impl FnMut(&Progress) -> bool) -> Fit {
    let n = p.n;
    let nc = params.n_components;
    assert!(n >= 4, "need at least 4 points");
    params.validate().expect("invalid fit parameters");
    let mut rng = Rng::new(params.seed);
    let kmax = params.kmax.min(n - 2);
    let profile = scale_profile(n, params.gamma, params.k0, params.width);
    let mut cdf = Vec::with_capacity(profile.len());
    let mut acc = 0.0;
    for v in &profile {
        acc += v;
        cdf.push(acc);
    }
    cdf.iter_mut().for_each(|c| *c /= acc);
    let r_pool = (kmax as f64).max(params.fresh_min * n as f64 / params.n_cand as f64);
    let table = RankTable::build(p, knn, kmax, r_pool, params.pool_ratio, params.pool_per_level, &mut rng);
    let mut y = initial_layout(p, params, &mut rng);
    let mut dens = (params.dens_lambda > 0.0).then(|| Density::new(knn, params));
    let dens_start = ((1.0 - params.dens_frac.clamp(0.0, 1.0)) * params.n_epochs as f64).floor() as usize;
    let mut dens_corr = f64::NAN;

    let ctx = Ctx { p, table: &table, cdf: &cdf, params, kmax, r_pool: r_pool as f32 };
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8);
    let mut mom = vec![0f64; n * nc];
    let mut vel = vec![0f64; n * nc];
    let mut loss_history = Vec::with_capacity(params.n_epochs);
    let block = params.block.max(1);
    let ranges = par::ranges(n.div_ceil(block));
    let mut parts: Vec<_> = ranges.iter().map(|_| GradientPart::default()).collect();
    let inv = 1.0 / params.per_point as f64;
    for t in 1..=params.n_epochs {
        let epoch_seed = rng.next_u64();
        let perm = rng.permutation(n);
        par::chunks_mut(&mut parts, 1, |c, chunk| {
            let part = &mut chunk[0];
            part.reset(n * nc);
            for b in ranges[c].clone() {
                let mut brng = Rng::stream(epoch_seed, b as u64);
                let start = b * block;
                let anchors = &perm[start..start.saturating_add(block).min(n)];
                let (l, k) = ctx.block_grad(anchors, &y, part, &mut brng);
                part.loss += l;
                part.groups += k;
            }
        });
        let (loss, groups, g) = reduce_gradients(&mut parts, inv);
        if let Some(d) = &mut dens
            && t > dens_start
        {
            if params.dens_own && (t - dens_start - 1).is_multiple_of(params.dens_refresh.max(1)) {
                let yf: Vec<f32> = y.iter().map(|&v| v as f32).collect();
                d.set_neighbours(&knn_exact(&Points::new(&yf, n, nc), None, d.k.min(n - 2)));
            }
            dens_corr = d.grad(&y, nc, params.dens_lambda, g);
        }
        let step = params.lr * (1.0 - (t - 1) as f64 / params.n_epochs as f64);
        let (c1, c2) = (1.0 - b1.powi(t as i32), 1.0 - b2.powi(t as i32));
        for k in 0..n * nc {
            let gk = g[k];
            mom[k] = b1 * mom[k] + (1.0 - b1) * gk;
            vel[k] = b2 * vel[k] + (1.0 - b2) * gk * gk;
            y[k] -= step * (mom[k] / c1) / ((vel[k] / c2).sqrt() + eps);
        }
        let loss = loss / groups.max(1) as f64;
        loss_history.push(loss);
        if !on_epoch(&Progress { epoch: t, n_epochs: params.n_epochs, loss, embedding: &y }) {
            break;
        }
    }
    Fit { embedding: y, loss_history, table_len: table.mean_len(), dens_corr }
}

#[derive(Default)]
struct GradientPart {
    g: Vec<f64>,
    // Scratch arrays shared by successive blocks in the same range.
    cand: Vec<u32>,
    fresh: Vec<(f32, u32)>,
    neg: Vec<u32>,
    qim: Vec<f64>,
    loss: f64,
    groups: usize,
}

impl GradientPart {
    fn reset(&mut self, len: usize) {
        // Retain capacity between epochs and allocate nothing for zero epochs.
        self.g.clear();
        self.g.resize(len, 0.0);
        self.loss = 0.0;
        self.groups = 0;
    }
}

fn reduce_gradients(parts: &mut [GradientPart], inv: f64) -> (f64, usize, &mut [f64]) {
    let loss = parts.iter().map(|p| p.loss).sum();
    let groups = parts.iter().map(|p| p.groups).sum();
    // Reuse the first partial gradient. Parallelise across coordinates only,
    // so every coordinate sees the same sequence of additions as before.
    let (first, rest) = parts.split_first_mut().unwrap();
    const CHUNK: usize = 2048;
    par::chunks_mut(&mut first.g, CHUNK, |i, dst| {
        let start = i * CHUNK;
        for part in rest.iter() {
            let src = &part.g[start..start + dst.len()];
            dst.iter_mut().zip(src).for_each(|(a, b)| *a += b);
        }
        dst.iter_mut().for_each(|v| *v *= inv);
    });
    (loss, groups, &mut first.g)
}

/// Density term: r_i = ln(mean_j |y_i - y_j|^2) over the input's `dens_k`
/// nearest neighbours j, pulled towards the input's radii in correlation.
pub struct Density {
    k: usize,
    nbr: Vec<u32>,
    /// standardised target radii
    t: Vec<f64>,
}

impl Density {
    pub fn new(knn: &Knn, params: &Params) -> Self {
        let n = knn.ids.len() / knn.k;
        let k = params.dens_k.clamp(1, knn.k);
        let mut nbr = Vec::with_capacity(n * k);
        let mut t = Vec::with_capacity(n);
        for i in 0..n {
            nbr.extend_from_slice(&knn.ids(i)[..k]);
            let s: f64 = knn.dist(i)[..k].iter().map(|&d| d as f64 * d as f64).sum();
            t.push((s / k as f64).max(1e-300).ln());
        }
        if let Some(tt) = &params.dens_target {
            assert_eq!(tt.len(), n, "dens_target needs one value per point");
            t.clone_from(tt);
        }
        standardise(&mut t);
        Density { k, nbr, t }
    }

    /// Measures the radii over these neighbour lists from now on (the first
    /// `k` of each row).
    pub fn set_neighbours(&mut self, knn: &Knn) {
        let k = self.k.min(knn.k);
        let n = self.t.len();
        self.nbr.clear();
        for i in 0..n {
            self.nbr.extend_from_slice(&knn.ids(i)[..k]);
        }
        self.k = k;
    }

    /// Adds the gradient of -lambda * n * corr(r, t) to `g`; returns corr.
    pub fn grad(&self, y: &[f64], nc: usize, lambda: f64, g: &mut [f64]) -> f64 {
        let (n, k) = (self.t.len(), self.k);
        let ranges = par::ranges(n);
        let sums: Vec<f64> = par::map_collect(ranges.len(), |c| {
            ranges[c].clone().map(|i| self.sum_sq(y, nc, i)).collect::<Vec<f64>>()
        })
        .concat();
        let r: Vec<f64> = sums.iter().map(|&s| (s / k as f64).max(1e-300).ln()).collect();
        let nf = n as f64;
        let mean = r.iter().sum::<f64>() / nf;
        let var = r.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / nf;
        let sd = var.sqrt().max(1e-12);
        let corr = r.iter().zip(&self.t).map(|(v, t)| (v - mean) * t).sum::<f64>() / (nf * sd);
        // d(-lambda n corr)/d r_i = -lambda (t_i - corr (r_i - mean) / sd) / sd
        let parts = par::map_collect(ranges.len(), |c| {
            let mut gp = vec![0f64; n * nc];
            for i in ranges[c].clone() {
                let a = -lambda * (self.t[i] - corr * (r[i] - mean) / sd) / sd;
                let a = 2.0 * a / sums[i].max(1e-300);
                for &j in &self.nbr[i * k..(i + 1) * k] {
                    let j = j as usize;
                    for d in 0..nc {
                        let v = a * (y[i * nc + d] - y[j * nc + d]);
                        gp[i * nc + d] += v;
                        gp[j * nc + d] -= v;
                    }
                }
            }
            gp
        });
        for gp in parts {
            g.iter_mut().zip(gp).for_each(|(a, b)| *a += b);
        }
        corr
    }

    fn sum_sq(&self, y: &[f64], nc: usize, i: usize) -> f64 {
        self.nbr[i * self.k..(i + 1) * self.k]
            .iter()
            .map(|&j| (0..nc).map(|d| (y[i * nc + d] - y[j as usize * nc + d]).powi(2)).sum::<f64>())
            .sum()
    }

    /// -lambda * n * corr, for tests.
    pub fn loss(&self, y: &[f64], nc: usize, lambda: f64) -> f64 {
        let mut dump = vec![0f64; y.len()];
        -lambda * self.t.len() as f64 * self.grad(y, nc, lambda, &mut dump)
    }
}

fn standardise(v: &mut [f64]) {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    let sd = (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n).sqrt().max(1e-12);
    v.iter_mut().for_each(|x| *x = (*x - m) / sd);
}

struct Ctx<'a> {
    p: &'a Points<'a>,
    table: &'a RankTable,
    cdf: &'a [f64],
    params: &'a Params,
    kmax: usize,
    r_pool: f32,
}

impl Ctx<'_> {
    /// Adds the gradient of all groups anchored in `anchors` to `part.g`; returns
    /// (summed loss, number of groups).
    fn block_grad(&self, anchors: &[u32], y: &[f64], part: &mut GradientPart, rng: &mut Rng) -> (f64, usize) {
        let (n, nc) = (self.p.n, self.params.n_components);
        let (l_cand, q_neg) = (self.params.n_cand, self.params.n_neg);
        let t = self.table;
        let fresh_w = (n - 1) as f64 / l_cand as f64;
        let GradientPart { g, cand, fresh, neg, qim, .. } = part;
        cand.clear();
        cand.extend((0..l_cand).map(|_| rng.below(n) as u32));
        // Every entry is overwritten before use.
        neg.resize(q_neg, 0);
        qim.resize(q_neg, 0.0);
        let (mut loss, mut groups) = (0f64, 0usize);
        for &a in anchors {
            let i = a as usize;
            let xi = self.p.row(i);
            // fresh candidates, ranked and sorted; self gets rank 0
            fresh.clear();
            fresh.extend(cand.iter().map(|&c| {
                let r = if c == a { 0.0 } else { t.rank_of(i, dist(xi, self.p.row(c as usize))) };
                (r, c)
            }));
            fresh.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
            let row = t.row(i);
            let (prank, pcw, pids) = (&t.rank[row.clone()], &t.cw[row.clone()], &t.ids[row]);
            let c_lo = fresh.partition_point(|f| f.0 <= self.r_pool);
            for _ in 0..self.params.per_point {
                let uk = rng.uniform();
                let k = (self.cdf.partition_point(|&c| c < uk) + 1) as f64;
                let kf = k as f32;
                // negatives: uniform over fresh candidates with rank > K
                let c_k = fresh.partition_point(|f| f.0 <= kf);
                // in-neighbour: pool entries of rank <= min(K, r_pool), weighted,
                // plus fresh candidates of rank in (r_pool, K]
                let c_pool = prank.partition_point(|&r| r <= kf.min(self.r_pool));
                let w_pool = if c_pool > 0 { pcw[c_pool - 1] as f64 } else { 0.0 };
                let n_fr = c_k.saturating_sub(c_lo);
                let w_fr = n_fr as f64 * fresh_w;
                let (u, u2) = (rng.uniform(), rng.uniform());
                if c_k >= l_cand || w_pool + w_fr <= 0.0 {
                    continue;
                }
                let u = u * (w_pool + w_fr);
                let (j, freeze_j) = if u < w_pool {
                    let kp = pcw.partition_point(|&c| c as f64 <= u).min(pcw.len() - 1);
                    let w_k = pcw[kp] - if kp > 0 { pcw[kp - 1] } else { 0.0 };
                    (pids[kp], self.params.pool_stopgrad && kp >= self.kmax && w_k > 1.0)
                } else {
                    let kf = (c_lo + (u2 * n_fr.max(1) as f64) as usize).min(l_cand - 1);
                    (fresh[kf].1, false)
                };
                for m in neg.iter_mut() {
                    *m = fresh[c_k + rng.below(l_cand - c_k)].1;
                }
                let w = if self.params.neg_scale != 0.0 {
                    ((n as f64 - 1.0 - k) / q_neg as f64).powf(self.params.neg_scale)
                } else {
                    1.0
                };
                loss += group_grad(y, g, nc, i, j as usize, freeze_j, neg, w, qim);
                groups += 1;
            }
        }
        (loss, groups)
    }
}

/// Loss -log(q_ij / (q_ij + w sum_m q_im)) of one group; adds its gradient to `g`.
#[allow(clippy::too_many_arguments)]
pub fn group_grad(
    y: &[f64],
    g: &mut [f64],
    nc: usize,
    i: usize,
    j: usize,
    freeze_j: bool,
    neg: &[u32],
    w: f64,
    qim: &mut [f64],
) -> f64 {
    let yi = &y[i * nc..(i + 1) * nc];
    let mut dij = [0f64; MAX_COMPONENTS];
    let mut s = 0.0;
    for c in 0..nc {
        dij[c] = yi[c] - y[j * nc + c];
        s += dij[c] * dij[c];
    }
    let qij = 1.0 / (1.0 + s);
    let mut z = 0.0;
    for (q, &m) in qim.iter_mut().zip(neg) {
        let m = m as usize;
        let s: f64 = (0..nc).map(|c| (yi[c] - y[m * nc + c]).powi(2)).sum();
        *q = 1.0 / (1.0 + s);
        z += *q;
    }
    let z = qij + w * z;
    // d loss / d y_i through d_ij: 2 (1 - q_ij / Z) q_ij (y_i - y_j)
    let cj = 2.0 * (1.0 - qij / z) * qij;
    let mut gi = [0f64; MAX_COMPONENTS];
    for c in 0..nc {
        gi[c] += cj * dij[c];
        if !freeze_j {
            g[j * nc + c] -= cj * dij[c];
        }
    }
    // through each d_im: -2 (w q_im / Z) q_im (y_i - y_m)
    for (&q, &m) in qim.iter().zip(neg) {
        let m = m as usize;
        let cm = -2.0 * w * q * q / z;
        for c in 0..nc {
            let d = cm * (yi[c] - y[m * nc + c]);
            gi[c] += d;
            g[m * nc + c] -= d;
        }
    }
    for c in 0..nc {
        g[i * nc + c] += gi[c];
    }
    z.ln() - qij.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_reuse_clears_every_coordinate_and_preserves_addition_order() {
        let len = 4099; // multiple chunks and a short tail
        let mut parts: Vec<_> = (0..4).map(|_| GradientPart::default()).collect();
        for epoch in 1..=3 {
            for (part, value) in parts.iter_mut().zip([1e20, 1.0, -1e20, 2.0]) {
                let previous = part.g.as_ptr();
                part.reset(len);
                if epoch > 1 {
                    assert_eq!(part.g.as_ptr(), previous);
                }
                assert!(part.g.iter().all(|&v| v == 0.0));
                part.g.fill(value);
                part.loss += 0.5;
                part.groups += 1;
            }
            let (loss, count, g) = reduce_gradients(&mut parts, 0.25);
            assert_eq!((loss, count), (2.0, 4));
            assert!(g.iter().all(|&v| v == 0.5));
            g.fill(17.0); // simulate the subsequent density gradient
        }
    }

    #[test]
    fn density_gradient_matches_finite_differences() {
        let mut r = Rng::new(3);
        let (n, nc, d) = (30, 2, 5);
        let x: Vec<f32> = (0..n * d).map(|_| r.normal() as f32).collect();
        let p = Points::new(&x, n, d);
        let knn = knn_exact(&p, None, 6);
        let params = Params { dens_k: 5, ..Params::default() };
        let dens = Density::new(&knn, &params);
        let y: Vec<f64> = (0..n * nc).map(|_| r.normal()).collect();
        let mut g = vec![0f64; n * nc];
        dens.grad(&y, nc, 1.5, &mut g);
        let eps = 1e-6;
        for k in 0..n * nc {
            let (mut yp, mut ym) = (y.clone(), y.clone());
            yp[k] += eps;
            ym[k] -= eps;
            let num = (dens.loss(&yp, nc, 1.5) - dens.loss(&ym, nc, 1.5)) / (2.0 * eps);
            assert!((g[k] - num).abs() < 1e-5 * (1.0 + num.abs()), "coordinate {k}: {} vs {num}", g[k]);
        }
    }

    #[test]
    fn profile_shapes() {
        let p = scale_profile(100, 1.0, None, 1.0);
        assert_eq!(p.len(), 98);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!((p[0] / p[9] - 10.0).abs() < 1e-9);
        assert!(scale_profile(100, 0.0, None, 1.0).iter().all(|&x| (x - 1.0 / 98.0).abs() < 1e-12));
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let mut r = Rng::new(7);
        let (n, nc) = (12, 2);
        let y: Vec<f64> = (0..n * nc).map(|_| r.normal()).collect();
        let groups = [(0usize, 4usize, false, [8u32, 9, 1], 1.0), (1, 5, true, [2, 3, 11], 7.5), (2, 6, false, [0, 10, 4], 30.0)];
        let total = |y: &[f64], g: &mut [f64]| {
            let mut q = [0f64; 3];
            groups.iter().map(|&(i, j, f, neg, w)| group_grad(y, g, nc, i, j, f, &neg, w, &mut q)).sum::<f64>()
        };
        let mut g = vec![0f64; n * nc];
        total(&y, &mut g);
        let eps = 1e-6;
        for k in 0..n * nc {
            let (mut yp, mut ym) = (y.clone(), y.clone());
            yp[k] += eps;
            ym[k] -= eps;
            let mut dump = vec![0f64; n * nc];
            let num = (total(&yp, &mut dump) - total(&ym, &mut dump)) / (2.0 * eps);
            // frozen j (point 5) feels no pull from its group
            if k / nc == 5 {
                continue;
            }
            assert!((g[k] - num).abs() < 1e-6, "coordinate {k}: {} vs {num}", g[k]);
        }
    }
}
