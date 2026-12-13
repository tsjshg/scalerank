//! Exact k-nearest neighbours by brute force.
//!
//! Rows are processed in tiles so that each candidate point is read once per
//! tile rather than once per row; each row keeps a bounded max-heap.

pub(crate) mod density;
use crate::par;
use crate::points::{Points, sqdist};

/// Row-major n x k neighbour lists, nearest first.  Rows with fewer than k
/// candidates are padded with `u32::MAX` / infinity.
#[derive(Clone, Debug)]
pub struct Knn {
    pub k: usize,
    pub ids: Vec<u32>,
    pub dist: Vec<f32>,
}

impl Knn {
    pub fn ids(&self, i: usize) -> &[u32] {
        &self.ids[i * self.k..(i + 1) * self.k]
    }
    pub fn dist(&self, i: usize) -> &[f32] {
        &self.dist[i * self.k..(i + 1) * self.k]
    }
}

/// Bounded max-heap of (squared distance, id): the k smallest seen so far.
struct TopK {
    k: usize,
    d: Vec<f32>,
    id: Vec<u32>,
}

impl TopK {
    fn new(k: usize) -> Self {
        TopK { k, d: Vec::with_capacity(k), id: Vec::with_capacity(k) }
    }

    #[inline]
    fn worst(&self) -> f32 {
        if self.d.len() < self.k { f32::INFINITY } else { self.d[0] }
    }

    fn push(&mut self, d: f32, id: u32) {
        if self.d.len() < self.k {
            self.d.push(d);
            self.id.push(id);
            let mut c = self.d.len() - 1;
            while c > 0 {
                let p = (c - 1) / 2;
                if self.d[p] >= self.d[c] {
                    break;
                }
                self.d.swap(p, c);
                self.id.swap(p, c);
                c = p;
            }
        } else if d < self.d[0] {
            self.d[0] = d;
            self.id[0] = id;
            let n = self.k;
            let mut p = 0;
            loop {
                let (l, r) = (2 * p + 1, 2 * p + 2);
                let mut m = p;
                if l < n && self.d[l] > self.d[m] {
                    m = l;
                }
                if r < n && self.d[r] > self.d[m] {
                    m = r;
                }
                if m == p {
                    break;
                }
                self.d.swap(p, m);
                self.id.swap(p, m);
                p = m;
            }
        }
    }

    fn sorted_pairs(self) -> Vec<(f32, u32)> {
        let mut pairs: Vec<(f32, u32)> = self.d.into_iter().zip(self.id).collect();
        pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        pairs
    }

    /// Sorted ascending (ties by id), as Euclidean distances, padded to k.
    fn finish(self, ids: &mut [u32], dist: &mut [f32]) {
        let pairs = self.sorted_pairs();
        for (c, slot) in ids.iter_mut().enumerate() {
            match pairs.get(c) {
                Some(&(d, id)) => {
                    *slot = id;
                    dist[c] = d.sqrt();
                }
                None => {
                    *slot = u32::MAX;
                    dist[c] = f32::INFINITY;
                }
            }
        }
    }
}

pub(crate) const TILE: usize = 32;

/// The k nearest neighbours of every point among `cands` (all points when
/// `None`), excluding the point itself.  Returned ids are point indices.
pub fn knn_exact(p: &Points, cands: Option<&[u32]>, k: usize) -> Knn {
    let n = p.n;
    let all: Vec<u32>;
    let cands = match cands {
        Some(c) => c,
        None => {
            all = (0..n as u32).collect();
            &all
        }
    };
    let mut ids = vec![0u32; n * k];
    let mut dist = vec![0f32; n * k];
    if k == 0 {
        return Knn { k, ids, dist };
    }
    // tiles of TILE rows: compute into per-tile buffers, then copy out
    let tiles = par::map_collect(n.div_ceil(TILE), |t| {
        let rows = t * TILE..((t + 1) * TILE).min(n);
        let tile = knn_rows(p, rows, cands, k);
        (tile.ids, tile.dist)
    });
    for (t, (ti, td)) in tiles.into_iter().enumerate() {
        let s = t * TILE * k;
        ids[s..s + ti.len()].copy_from_slice(&ti);
        dist[s..s + td.len()].copy_from_slice(&td);
    }
    Knn { k, ids, dist }
}

/// Search a contiguous set of queries. Result rows are local to this tile.
pub(crate) fn knn_rows(p: &Points, rows: std::ops::Range<usize>, cands: &[u32], k: usize) -> Knn {
    let mut heaps: Vec<TopK> = rows.clone().map(|_| TopK::new(k)).collect();
    // Amortise transposition over many candidates, and bound the extra
    // working set to 8 KiB. Keep the row-wise kernel for wider inputs.
    if rows.len() == TILE && cands.len() >= 64 && p.d <= 64 {
        let mut cols = vec![[0.0; TILE]; p.d];
        for (r, i) in rows.clone().enumerate() {
            for (col, &v) in cols.iter_mut().zip(p.row(i)) {
                col[r] = v;
            }
        }
        // Cache heap thresholds contiguously. Most candidates miss all heaps.
        let mut worst = [f32::INFINITY; TILE];
        for &c in cands {
            let ds = tile_distances(&cols, p.row(c as usize));
            for r in 0..TILE {
                if ds[r] < worst[r] && rows.start + r != c as usize {
                    heaps[r].push(ds[r], c);
                    worst[r] = heaps[r].worst();
                }
            }
        }
    } else {
        for &c in cands {
            let xc = p.row(c as usize);
            for (h, i) in heaps.iter_mut().zip(rows.clone()) {
                if i == c as usize {
                    continue;
                }
                let d = sqdist(p.row(i), xc);
                if d < h.worst() {
                    h.push(d, c);
                }
            }
        }
    }
    let mut ti = vec![0u32; rows.len() * k];
    let mut td = vec![0f32; rows.len() * k];
    for (r, h) in heaps.into_iter().enumerate() {
        h.finish(&mut ti[r * k..(r + 1) * k], &mut td[r * k..(r + 1) * k]);
    }
    Knn { k, ids: ti, dist: td }
}

// Vectorise across queries while retaining sqdist's eight-way summation order.
#[inline]
fn tile_distances(cols: &[[f32; TILE]], x: &[f32]) -> [f32; TILE] {
    let mut ds = [0.0; TILE];
    let (blocks, tail) = cols.as_chunks::<8>();
    let (xs, rem) = x.as_chunks::<8>();
    // Density refreshes typically use only two dimensions.
    if !blocks.is_empty() {
        let mut acc = [[0.0; TILE]; 8];
        for (block, values) in blocks.iter().zip(xs) {
            for j in 0..8 {
                for r in 0..TILE {
                    let delta = block[j][r] - values[j];
                    acc[j][r] += delta * delta;
                }
            }
        }
        ds = acc[0];
        for lane in &acc[1..] {
            for r in 0..TILE {
                ds[r] += lane[r];
            }
        }
    }
    for (col, &v) in tail.iter().zip(rem) {
        for r in 0..TILE {
            let delta = col[r] - v;
            ds[r] += delta * delta;
        }
    }
    ds
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn vectorised_distances_match_scalar_order() {
        let mut rng = Rng::new(73);
        for d in 1..=64 {
            let x: Vec<f32> = (0..d).map(|_| rng.normal() as f32).collect();
            let mut cols = vec![[0.0; TILE]; d];
            for col in &mut cols {
                for v in col {
                    *v = rng.normal() as f32;
                }
            }
            for (r, actual) in tile_distances(&cols, &x).into_iter().enumerate() {
                let y: Vec<_> = cols.iter().map(|col| col[r]).collect();
                assert_eq!(actual.to_bits(), sqdist(&y, &x).to_bits(), "d={d}, row={r}");
            }
        }
    }

    #[test]
    fn full_tile_preserves_ties_and_excludes_self() {
        let n = 97;
        let candidates: Vec<u32> = (1..=64).rev().collect();
        for d in [2, 8, 17, 50, 64, 65] {
            let data: Vec<_> = (0..n * d).map(|i| (i % 11) as f32).collect();
            let p = Points::new(&data, n, d);
            let tile = knn_rows(&p, TILE..2 * TILE, &candidates, 9);
            for r in 0..TILE {
                let i = TILE + r;
                let reference = knn_rows(&p, i..i + 1, &candidates, 9);
                assert_eq!(tile.ids(r), reference.ids(0));
                assert_eq!(tile.dist(r), reference.dist(0));
                assert!(!tile.ids(r).contains(&(i as u32)));
            }
        }
    }

    #[test]
    fn matches_full_sort() {
        let mut r = Rng::new(3);
        let (n, d, k) = (157, 7, 9);
        let x: Vec<f32> = (0..n * d).map(|_| r.normal() as f32).collect();
        let p = Points::new(&x, n, d);
        let knn = knn_exact(&p, None, k);
        for i in [0, 31, 32, 100, 156] {
            let mut all: Vec<(f32, u32)> =
                (0..n).filter(|&j| j != i).map(|j| (sqdist(p.row(i), p.row(j)), j as u32)).collect();
            all.sort_by(|a, b| a.0.total_cmp(&b.0));
            let want: Vec<u32> = all[..k].iter().map(|a| a.1).collect();
            assert_eq!(knn.ids(i), &want[..]);
        }
        // a candidate subset smaller than k pads the rows
        let sub = [3u32, 10, 50];
        let small = knn_exact(&p, Some(&sub), 4);
        assert!(small.ids(3).contains(&u32::MAX) && !small.ids(3).contains(&3));
        assert_eq!(small.ids(3)[2], u32::MAX);
        assert!(small.ids(0)[..3].iter().all(|i| sub.contains(i)));
    }
}
