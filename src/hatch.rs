//! Hatching: chooses a stroke direction per region and lays parallel strokes
//! (and cross-hatch layers for darker tones) clipped to the region.

use std::collections::HashSet;

use crate::color::{Lab, Pen};
use crate::segment::{Grid, Regions, Rng};

pub const PAPER_L: f32 = 96.0;

#[derive(Clone, Debug)]
pub struct HatchParams {
    /// distance between parallel strokes, px
    pub gap: f32,
    /// coverage thresholds at which each extra hatch layer starts
    pub layers: Vec<f32>,
    /// angle offset of each layer relative to the region's base angle, degrees
    pub layer_angles: Vec<f32>,
    /// shorter runs than this are dropped (px)
    pub min_len: f32,
    /// holes shorter than this inside a run are bridged (px)
    pub bridge: f32,
    /// jitter of stroke spacing (fraction of gap)
    pub gap_jitter: f32,
    /// jitter of stroke angle (degrees)
    pub angle_jitter: f32,
    /// strokes longer than this are split, as a hand would (px)
    pub max_stroke: f32,
    /// structure coherence above which hatching follows the region's shape
    pub follow_threshold: f32,
}

impl Default for HatchParams {
    fn default() -> Self {
        Self {
            gap: 4.5,
            layers: vec![0.06, 0.42, 0.88],
            layer_angles: vec![0.0, 90.0, 45.0],
            min_len: 5.0,
            bridge: 2.0,
            gap_jitter: 0.06,
            angle_jitter: 0.5,
            max_stroke: 160.0,
            follow_threshold: 0.5,
        }
    }
}

pub struct Stroke {
    pub pen: usize,
    pub a: (f32, f32),
    pub b: (f32, f32),
    pub seed: u64,
}

/// How much ink of `pen` a pixel needs: 0 = bare paper, 1 = solid ink.
pub fn coverage(px: &Lab, pen: &Pen, tone_gamma: f32) -> f32 {
    let by_light = (PAPER_L - px.l) / (PAPER_L - pen.lab.l).max(8.0);
    let pc = pen.lab.chroma();
    let by_chroma = if pc > 9.0 { px.chroma() / pc * 0.85 } else { 0.0 };
    by_light.max(by_chroma).clamp(0.0, 1.0).powf(tone_gamma)
}

pub struct RegionInfo {
    pub bbox: (usize, usize, usize, usize),
    pub angle: f32,
}

/// Region bounding boxes and hatch angles.
pub fn analyse(
    regions: &Regions,
    tone: &Grid<f32>,
    region_pen: &[usize],
    params: &HatchParams,
) -> Vec<RegionInfo> {
    let n = regions.cluster.len();
    let (w, h) = (tone.w, tone.h);
    let mut bbox = vec![(usize::MAX, usize::MAX, 0usize, 0usize); n];
    let mut j = vec![(0.0f64, 0.0f64, 0.0f64); n];
    let mut adj: HashSet<(u32, u32)> = HashSet::new();

    for y in 0..h {
        for x in 0..w {
            let r = regions.map.get(x, y);
            let b = &mut bbox[r as usize];
            b.0 = b.0.min(x);
            b.1 = b.1.min(y);
            b.2 = b.2.max(x);
            b.3 = b.3.max(y);
            if x + 1 < w {
                let o = regions.map.get(x + 1, y);
                if o != r { adj.insert((r.min(o), r.max(o))); }
            }
            if y + 1 < h {
                let o = regions.map.get(x, y + 1);
                if o != r { adj.insert((r.min(o), r.max(o))); }
            }
            if x == 0 || y == 0 || x + 1 >= w || y + 1 >= h {
                continue;
            }
            // structure tensor of the region-id "shape" plus the tone, so the
            // hatching follows both silhouettes (horizon, ridge) and shading.
            let shape = |xx: usize, yy: usize| if regions.map.get(xx, yy) == r { 1.0f32 } else { 0.0 };
            let gx = (shape(x + 1, y) - shape(x - 1, y)) * 40.0 + (tone.get(x + 1, y) - tone.get(x - 1, y));
            let gy = (shape(x, y + 1) - shape(x, y - 1)) * 40.0 + (tone.get(x, y + 1) - tone.get(x, y - 1));
            let t = &mut j[r as usize];
            t.0 += (gx * gx) as f64;
            t.1 += (gy * gy) as f64;
            t.2 += (gx * gy) as f64;
        }
    }

    // hand hatching uses comfortable directions: diagonals and horizontals,
    // rarely verticals
    const DEFAULTS: [f32; 6] = [45.0, 135.0, 60.0, 120.0, 30.0, 150.0];
    const CANDIDATES: [f32; 7] = [0.0, 30.0, 45.0, 60.0, 120.0, 135.0, 150.0];
    let mut info: Vec<RegionInfo> = (0..n)
        .map(|r| {
            let (jxx, jyy, jxy) = j[r];
            let tr = jxx + jyy;
            let coherence = if tr > 0.0 { ((jxx - jyy).powi(2) + 4.0 * jxy * jxy).sqrt() / tr } else { 0.0 };
            let angle = if coherence as f32 > params.follow_threshold {
                // gradient orientation + 90° = edge direction
                let g = 0.5 * (2.0 * jxy).atan2(jxx - jyy);
                let e = (g.to_degrees() as f32 + 90.0).rem_euclid(180.0);
                *CANDIDATES
                    .iter()
                    .min_by(|a, b| angle_diff(**a, e).total_cmp(&angle_diff(**b, e)))
                    .unwrap()
            } else {
                DEFAULTS[regions.cluster[r] as usize % DEFAULTS.len()]
            };
            RegionInfo { bbox: bbox[r], angle: angle.rem_euclid(180.0) }
        })
        .collect();

    // neighbours drawn with the same pen must not share a direction,
    // otherwise they visually merge into one shape.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&r| std::cmp::Reverse(regions.area[r]));
    let mut adj_list = vec![vec![]; n];
    for (a, b) in adj {
        adj_list[a as usize].push(b as usize);
        adj_list[b as usize].push(a as usize);
    }
    let mut fixed = vec![false; n];
    for &r in &order {
        for _ in 0..4 {
            let clash = adj_list[r].iter().any(|&o| {
                fixed[o] && region_pen[o] == region_pen[r] && angle_diff(info[o].angle, info[r].angle) < 25.0
            });
            if !clash {
                break;
            }
            info[r].angle = (info[r].angle + 45.0).rem_euclid(180.0);
        }
        fixed[r] = true;
    }
    info
}

/// Direction of a cross-hatch layer; nudged away from vertical, which is an
/// awkward stroke for a hand and looks mechanical.
fn layer_angle(base: f32, offset: f32) -> f32 {
    let a = (base + offset).rem_euclid(180.0);
    if angle_diff(a, 90.0) < 20.0 {
        (a + if a < 90.0 { -30.0 } else { 30.0 }).rem_euclid(180.0)
    } else {
        a
    }
}

fn angle_diff(a: f32, b: f32) -> f32 {
    let d = (a - b).rem_euclid(180.0);
    d.min(180.0 - d)
}

/// Generate strokes for one region.
#[allow(clippy::too_many_arguments)]
pub fn hatch_region(
    rid: u32,
    info: &RegionInfo,
    pen: usize,
    regions: &Regions,
    cov: &Grid<f32>,
    params: &HatchParams,
    seed: u64,
    out: &mut Vec<Stroke>,
) {
    let (x0, y0, x1, y1) = info.bbox;
    let (w, h) = (cov.w as isize, cov.h as isize);
    let mut rng = Rng::new(seed ^ (rid as u64).wrapping_mul(0x1234_5677));
    let inside = |x: f32, y: f32, thr: f32| -> bool {
        let (xi, yi) = (x.floor() as isize, y.floor() as isize);
        if xi < 0 || yi < 0 || xi >= w || yi >= h {
            return false;
        }
        let (xi, yi) = (xi as usize, yi as usize);
        regions.map.get(xi, yi) == rid && cov.get(xi, yi) >= thr
    };

    let corners = [
        (x0 as f32, y0 as f32),
        (x1 as f32 + 1.0, y0 as f32),
        (x0 as f32, y1 as f32 + 1.0),
        (x1 as f32 + 1.0, y1 as f32 + 1.0),
    ];

    for (layer, &thr) in params.layers.iter().enumerate() {
        let base = layer_angle(info.angle, params.layer_angles.get(layer).copied().unwrap_or(0.0));
        // deeper layers are a touch wider spaced, like real cross-hatching
        let gap = params.gap * (1.0 + 0.1 * layer as f32);
        let th = base.to_radians();
        let (ux, uy) = (th.cos(), th.sin());
        let (nx, ny) = (-uy, ux);
        // work relative to the region centre so per-stroke angle jitter
        // pivots inside the region (keeps neighbouring strokes parallel)
        let (cx, cy) = ((x0 + x1) as f32 * 0.5, (y0 + y1) as f32 * 0.5);
        let proj = |p: (f32, f32), ax: f32, ay: f32| (p.0 - cx) * ax + (p.1 - cy) * ay;
        let nmin = corners.iter().map(|&c| proj(c, nx, ny)).fold(f32::MAX, f32::min);
        let nmax = corners.iter().map(|&c| proj(c, nx, ny)).fold(f32::MIN, f32::max);

        let mut o = nmin + rng.f32() * gap;
        while o < nmax {
            let oj = o + rng.sym() * params.gap_jitter * gap;
            let a = (base + rng.sym() * params.angle_jitter).to_radians();
            let (lx, ly) = (a.cos(), a.sin());
            // line through point oj*n, direction l; parametrise over bbox
            let (px, py) = (cx + oj * nx, cy + oj * ny);
            let ts: Vec<f32> = corners.iter().map(|&c| (c.0 - px) * lx + (c.1 - py) * ly).collect();
            let tmin = ts.iter().copied().fold(f32::MAX, f32::min) - 2.0;
            let tmax = ts.iter().copied().fold(f32::MIN, f32::max) + 2.0;
            walk_line(px, py, lx, ly, tmin, tmax, &|x, y| inside(x, y, thr), params, |ta, tb| {
                let a = (px + lx * ta, py + ly * ta);
                let b = (px + lx * tb, py + ly * tb);
                out.push(Stroke { pen, a, b, seed: rng_hash(seed, rid, layer, ta) });
            });
            o += gap;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn walk_line(
    px: f32,
    py: f32,
    lx: f32,
    ly: f32,
    tmin: f32,
    tmax: f32,
    inside: &dyn Fn(f32, f32) -> bool,
    params: &HatchParams,
    mut emit: impl FnMut(f32, f32),
) {
    let step = 0.6f32;
    let mut runs: Vec<(f32, f32)> = vec![];
    let mut start: Option<f32> = None;
    let mut t = tmin;
    while t <= tmax {
        let on = inside(px + lx * t, py + ly * t);
        match (on, start) {
            (true, None) => start = Some(t),
            (false, Some(s)) => {
                runs.push((s, t - step));
                start = None;
            }
            _ => {}
        }
        t += step;
    }
    if let Some(s) = start {
        runs.push((s, tmax));
    }
    // bridge tiny holes
    let mut merged: Vec<(f32, f32)> = vec![];
    for r in runs {
        if let Some(last) = merged.last_mut() {
            if r.0 - last.1 <= params.bridge {
                last.1 = r.1;
                continue;
            }
        }
        merged.push(r);
    }
    for (a, b) in merged {
        let len = b - a;
        if len < params.min_len {
            continue;
        }
        // split very long strokes into a few hand-length pieces
        let pieces = (len / params.max_stroke).ceil().max(1.0) as usize;
        let seg = len / pieces as f32;
        for i in 0..pieces {
            let sa = a + seg * i as f32;
            let sb = if i + 1 == pieces { b } else { sa + seg - 0.8 };
            emit(sa, sb);
        }
    }
}

fn rng_hash(seed: u64, rid: u32, layer: usize, t: f32) -> u64 {
    let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
    for v in [rid as u64, layer as u64, t.to_bits() as u64] {
        h ^= v;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}
