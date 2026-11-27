//! Optional contour lines for strong edges (small details such as the
//! lighthouse in the reference are outlined, big areas are not).

use crate::segment::Grid;

/// Canny-style edge detection on a tone image (0..100) followed by chain
/// tracing and Douglas–Peucker simplification. Returns polylines.
pub fn trace(tone: &Grid<f32>, high_frac: f32, low_frac: f32, min_len: usize) -> Vec<Vec<(f32, f32)>> {
    let (w, h) = (tone.w, tone.h);
    let mut mag = Grid::new(w, h, 0.0f32);
    let mut dir = Grid::new(w, h, 0u8);
    let mut maxm = 0.0f32;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let t = |dx: isize, dy: isize| tone.get((x as isize + dx) as usize, (y as isize + dy) as usize);
            let gx = (t(1, -1) + 2.0 * t(1, 0) + t(1, 1)) - (t(-1, -1) + 2.0 * t(-1, 0) + t(-1, 1));
            let gy = (t(-1, 1) + 2.0 * t(0, 1) + t(1, 1)) - (t(-1, -1) + 2.0 * t(0, -1) + t(1, -1));
            let m = (gx * gx + gy * gy).sqrt();
            mag.set(x, y, m);
            maxm = maxm.max(m);
            let a = gy.atan2(gx).to_degrees().rem_euclid(180.0);
            let d = if !(22.5..157.5).contains(&a) { 0 } else if a < 67.5 { 1 } else if a < 112.5 { 2 } else { 3 };
            dir.set(x, y, d);
        }
    }
    // non-maximum suppression
    let mut nms = Grid::new(w, h, 0.0f32);
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let m = mag.get(x, y);
            let (dx, dy): (isize, isize) = match dir.get(x, y) {
                0 => (1, 0),
                1 => (1, 1),
                2 => (0, 1),
                _ => (-1, 1),
            };
            let a = mag.get((x as isize + dx) as usize, (y as isize + dy) as usize);
            let b = mag.get((x as isize - dx) as usize, (y as isize - dy) as usize);
            if m >= a && m >= b {
                nms.set(x, y, m);
            }
        }
    }
    // hysteresis
    let (hi, lo) = (maxm * high_frac, maxm * low_frac);
    let mut edge = Grid::new(w, h, false);
    let mut stack = vec![];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            if nms.get(x, y) >= hi && !edge.get(x, y) {
                edge.set(x, y, true);
                stack.push((x, y));
                while let Some((cx, cy)) = stack.pop() {
                    for (nx, ny) in neighbours(cx, cy, w, h) {
                        if !edge.get(nx, ny) && nms.get(nx, ny) >= lo {
                            edge.set(nx, ny, true);
                            stack.push((nx, ny));
                        }
                    }
                }
            }
        }
    }
    // chain tracing
    let mut used = Grid::new(w, h, false);
    let mut chains = vec![];
    for y in 0..h {
        for x in 0..w {
            if !edge.get(x, y) || used.get(x, y) {
                continue;
            }
            used.set(x, y, true);
            let mut fwd = follow(x, y, &edge, &mut used);
            let back = follow(x, y, &edge, &mut used);
            fwd.reverse();
            fwd.push((x, y));
            fwd.extend(back);
            if fwd.len() >= min_len {
                let pts: Vec<(f32, f32)> = fwd.iter().map(|&(x, y)| (x as f32 + 0.5, y as f32 + 0.5)).collect();
                chains.push(rdp(&pts, 1.2));
            }
        }
    }
    chains
}

fn neighbours(x: usize, y: usize, w: usize, h: usize) -> impl Iterator<Item = (usize, usize)> {
    const D: [(isize, isize); 8] = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)];
    D.iter().filter_map(move |&(dx, dy)| {
        let (nx, ny) = (x as isize + dx, y as isize + dy);
        (nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h).then_some((nx as usize, ny as usize))
    })
}

fn follow(x: usize, y: usize, edge: &Grid<bool>, used: &mut Grid<bool>) -> Vec<(usize, usize)> {
    let mut out = vec![];
    let (mut cx, mut cy) = (x, y);
    loop {
        let next = neighbours(cx, cy, edge.w, edge.h).find(|&(nx, ny)| edge.get(nx, ny) && !used.get(nx, ny));
        match next {
            Some((nx, ny)) => {
                used.set(nx, ny, true);
                out.push((nx, ny));
                cx = nx;
                cy = ny;
            }
            None => return out,
        }
    }
}

fn rdp(pts: &[(f32, f32)], eps: f32) -> Vec<(f32, f32)> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let (a, b) = (pts[0], pts[pts.len() - 1]);
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len = (dx * dx + dy * dy).sqrt().max(1e-6);
    let mut best = (0.0, 0);
    for (i, p) in pts.iter().enumerate().take(pts.len() - 1).skip(1) {
        let d = ((p.0 - a.0) * dy - (p.1 - a.1) * dx).abs() / len;
        if d > best.0 {
            best = (d, i);
        }
    }
    if best.0 > eps {
        let mut l = rdp(&pts[..=best.1], eps);
        let r = rdp(&pts[best.1..], eps);
        l.pop();
        l.extend(r);
        l
    } else {
        vec![a, b]
    }
}
