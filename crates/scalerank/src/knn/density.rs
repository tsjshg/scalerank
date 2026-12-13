//! Exact 2-D density refreshes. The median splits are implicit in the slice,
//! so rebuilding the tree needs just one array of points.
use super::{TopK, knn_exact};
use crate::par;
use crate::points::{Points, sqdist};

const LEAF: usize = 16;

#[derive(Clone, Copy)]
struct Point {
    xy: [f32; 2],
    id: u32,
}

fn build(points: &mut [Point], axis: usize) {
    if points.len() <= LEAF {
        return;
    }
    let mid = points.len() / 2;
    let (left, _, right) = points.select_nth_unstable_by(mid, |a, b| a.xy[axis].total_cmp(&b.xy[axis]));
    build(left, 1 - axis);
    build(right, 1 - axis);
}

fn search(points: &[Point], axis: usize, q: Point, heap: &mut TopK) {
    if points.len() <= LEAF {
        for p in points {
            let d = sqdist(&q.xy, &p.xy);
            if d < heap.worst() && q.id != p.id {
                heap.push(d, p.id);
            }
        }
        return;
    }
    let mid = points.len() / 2;
    let pivot = points[mid];
    let delta = q.xy[axis] - pivot.xy[axis];
    let (left, right) = (&points[..mid], &points[mid + 1..]);
    let (near, far) = if delta < 0.0 { (left, right) } else { (right, left) };
    search(near, 1 - axis, q, heap);
    // The split plane bounds the distance to both the pivot and the far side.
    if delta * delta < heap.worst() {
        let d = sqdist(&q.xy, &pivot.xy);
        if d < heap.worst() && q.id != pivot.id {
            heap.push(d, pivot.id);
        }
        search(far, 1 - axis, q, heap);
    }
}

/// Fill the existing density neighbour buffer, preserving exact search order.
pub(crate) fn refresh(p: &Points, k: usize, ids: &mut [u32]) {
    assert_eq!(ids.len(), p.n * k);
    if p.d != 2 || p.n < 2048 || k > 128 || !p.data.iter().all(|v| v.is_finite()) {
        ids.copy_from_slice(&knn_exact(p, None, k).ids);
        return;
    }
    let mut tree: Vec<_> = p.data.chunks_exact(2).enumerate()
        .map(|(i, v)| Point { xy: [v[0], v[1]], id: i as u32 }).collect();
    build(&mut tree, 0);
    par::chunks_mut(ids, k, |i, row| {
        let q = Point { xy: [p.row(i)[0], p.row(i)[1]], id: i as u32 };
        let mut heap = TopK::new(k + 1);
        search(&tree, 0, q, &mut heap);
        let mut pairs = heap.sorted_pairs();
        // At a tie across the k-boundary, membership depends on insertion
        // order. Replay this row in input order, just like knn_exact.
        if pairs.len() > k && pairs[k - 1].0 == pairs[k].0 {
            let mut heap = TopK::new(k);
            for j in 0..p.n {
                let d = sqdist(&q.xy, p.row(j));
                if d < heap.worst() && i != j {
                    heap.push(d, j as u32);
                }
            }
            pairs = heap.sorted_pairs();
        }
        for (r, id) in row.iter_mut().enumerate() {
            *id = pairs.get(r).map_or(u32::MAX, |pair| pair.1);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn compare(data: &[f32], d: usize, k: usize) {
        let p = Points::new(data, data.len() / d, d);
        let mut ids = vec![u32::MAX; p.n * k];
        refresh(&p, k, &mut ids);
        let reference = knn_exact(&p, None, k);
        for (i, row) in ids.chunks_exact(k).enumerate() {
            assert_eq!(row, reference.ids(i), "row {i}, k={k}");
        }
    }

    #[test]
    fn matches_scan_for_all_rows_and_boundary_sizes() {
        let mut rng = Rng::new(47);
        let x: Vec<_> = (0..2053 * 2).map(|_| rng.normal() as f32).collect();
        for k in [1, 30, 128, 129] {
            compare(&x, 2, k);
        }
        compare(&x[..2047 * 2], 2, 30);
        compare(&x, 1, 5);
    }

    #[test]
    fn matches_scan_for_duplicate_points_and_cutoff_ties() {
        let grid: Vec<_> = (0..2048).flat_map(|i| [(i % 32) as f32, (i / 32) as f32]).collect();
        compare(&grid, 2, 3);
        compare(&vec![0.0; 2048 * 2], 2, 1);
    }
}
