//! Turns a photo into a handful of flat colour regions, the way an illustrator
//! would block in a scene before hatching it.

use crate::color::Lab;

pub struct Grid<T> {
    pub w: usize,
    pub h: usize,
    pub data: Vec<T>,
}

impl<T: Copy> Grid<T> {
    pub fn new(w: usize, h: usize, v: T) -> Self {
        Self { w, h, data: vec![v; w * h] }
    }
    #[inline]
    pub fn get(&self, x: usize, y: usize) -> T {
        self.data[y * self.w + x]
    }
    #[inline]
    pub fn set(&mut self, x: usize, y: usize, v: T) {
        self.data[y * self.w + x] = v;
    }
}

/// Separable box blur applied `passes` times (≈ gaussian).
pub fn blur_lab(img: &Grid<Lab>, radius: usize, passes: usize) -> Grid<Lab> {
    let mut cur = Grid { w: img.w, h: img.h, data: img.data.clone() };
    if radius == 0 {
        return cur;
    }
    for _ in 0..passes {
        cur = box_pass(&cur, radius, true);
        cur = box_pass(&cur, radius, false);
    }
    cur
}

fn box_pass(img: &Grid<Lab>, r: usize, horizontal: bool) -> Grid<Lab> {
    let (w, h) = (img.w, img.h);
    let mut out = Grid::new(w, h, Lab::default());
    let (outer, inner) = if horizontal { (h, w) } else { (w, h) };
    let idx = |o: usize, i: usize| if horizontal { o * w + i } else { i * w + o };
    for o in 0..outer {
        let (mut sl, mut sa, mut sb) = (0.0f32, 0.0f32, 0.0f32);
        let clamp = |i: isize| i.clamp(0, inner as isize - 1) as usize;
        for k in -(r as isize)..=(r as isize) {
            let p = img.data[idx(o, clamp(k))];
            sl += p.l;
            sa += p.a;
            sb += p.b;
        }
        let n = (2 * r + 1) as f32;
        for i in 0..inner {
            out.data[idx(o, i)] = Lab { l: sl / n, a: sa / n, b: sb / n };
            let add = img.data[idx(o, clamp(i as isize + r as isize + 1))];
            let rem = img.data[idx(o, clamp(i as isize - r as isize))];
            sl += add.l - rem.l;
            sa += add.a - rem.a;
            sb += add.b - rem.b;
        }
    }
    out
}

/// Tiny deterministic PRNG so results are reproducible without extra deps.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// uniform in [-1, 1]
    pub fn sym(&mut self) -> f32 {
        self.f32() * 2.0 - 1.0
    }
}

/// k-means in Lab space (k-means++ seeding on a subsample). Lightness is
/// down-weighted so that shading inside one object stays one cluster and is
/// expressed by hatch density instead.
pub fn kmeans(img: &Grid<Lab>, k: usize, seed: u64) -> (Vec<Lab>, Grid<u16>) {
    let wl = 0.4f32;
    let d2 = |p: &Lab, c: &Lab| {
        let dl = (p.l - c.l) * wl;
        dl * dl + (p.a - c.a).powi(2) + (p.b - c.b).powi(2)
    };
    let mut rng = Rng::new(seed);
    let step = ((img.data.len() / 40_000).max(1)) as usize;
    let sample: Vec<Lab> = img.data.iter().step_by(step).copied().collect();

    let mut centers = vec![sample[(rng.next_u64() as usize) % sample.len()]];
    let mut dist: Vec<f32> = sample.iter().map(|p| d2(p, &centers[0])).collect();
    while centers.len() < k {
        let total: f32 = dist.iter().sum();
        let mut t = rng.f32() * total;
        let mut chosen = sample.len() - 1;
        for (i, d) in dist.iter().enumerate() {
            t -= d;
            if t <= 0.0 {
                chosen = i;
                break;
            }
        }
        let c = sample[chosen];
        centers.push(c);
        for (i, p) in sample.iter().enumerate() {
            dist[i] = dist[i].min(d2(p, &c));
        }
    }

    for _ in 0..25 {
        let mut acc = vec![(0.0f64, 0.0f64, 0.0f64, 0usize); k];
        for p in &sample {
            let ci = nearest(p, &centers, &d2);
            let a = &mut acc[ci];
            a.0 += p.l as f64;
            a.1 += p.a as f64;
            a.2 += p.b as f64;
            a.3 += 1;
        }
        let mut moved = 0.0;
        for (c, a) in centers.iter_mut().zip(&acc) {
            if a.3 == 0 {
                continue;
            }
            let n = a.3 as f64;
            let nc = Lab { l: (a.0 / n) as f32, a: (a.1 / n) as f32, b: (a.2 / n) as f32 };
            moved += c.dist2(&nc);
            *c = nc;
        }
        if moved < 0.01 {
            break;
        }
    }

    let mut labels = Grid::new(img.w, img.h, 0u16);
    for (i, p) in img.data.iter().enumerate() {
        labels.data[i] = nearest(p, &centers, &d2) as u16;
    }
    (centers, labels)
}

fn nearest(p: &Lab, centers: &[Lab], d2: &impl Fn(&Lab, &Lab) -> f32) -> usize {
    let mut best = (f32::MAX, 0);
    for (i, c) in centers.iter().enumerate() {
        let d = d2(p, c);
        if d < best.0 {
            best = (d, i);
        }
    }
    best.1
}

/// Majority (mode) filter: removes speckle and makes region borders smooth,
/// like shapes an illustrator would draw.
pub fn mode_filter(labels: &Grid<u16>, k: usize, radius: usize, passes: usize) -> Grid<u16> {
    let mut cur = Grid { w: labels.w, h: labels.h, data: labels.data.clone() };
    let r = radius as isize;
    for _ in 0..passes {
        let mut out = Grid::new(cur.w, cur.h, 0u16);
        let mut counts = vec![0u16; k];
        for y in 0..cur.h {
            for x in 0..cur.w {
                counts.iter_mut().for_each(|c| *c = 0);
                for dy in -r..=r {
                    let yy = (y as isize + dy).clamp(0, cur.h as isize - 1) as usize;
                    for dx in -r..=r {
                        if dx * dx + dy * dy > r * r {
                            continue;
                        }
                        let xx = (x as isize + dx).clamp(0, cur.w as isize - 1) as usize;
                        counts[cur.get(xx, yy) as usize] += 1;
                    }
                }
                let best = counts.iter().enumerate().max_by_key(|(_, c)| **c).map(|(i, _)| i).unwrap();
                out.set(x, y, best as u16);
            }
        }
        cur = out;
    }
    cur
}

pub struct Regions {
    /// region id per pixel
    pub map: Grid<u32>,
    /// colour cluster of each region
    pub cluster: Vec<u16>,
    pub area: Vec<usize>,
}

/// 4-connected components of the cluster map.
pub fn components(labels: &Grid<u16>) -> Regions {
    let (w, h) = (labels.w, labels.h);
    let mut map = Grid::new(w, h, u32::MAX);
    let mut cluster = vec![];
    let mut area = vec![];
    let mut stack = vec![];
    for start in 0..w * h {
        if map.data[start] != u32::MAX {
            continue;
        }
        let id = cluster.len() as u32;
        let c = labels.data[start];
        let mut n = 0;
        map.data[start] = id;
        stack.push(start);
        while let Some(i) = stack.pop() {
            n += 1;
            let (x, y) = (i % w, i / w);
            let mut visit = |j: usize| {
                if map.data[j] == u32::MAX && labels.data[j] == c {
                    map.data[j] = id;
                    stack.push(j);
                }
            };
            if x > 0 { visit(i - 1); }
            if x + 1 < w { visit(i + 1); }
            if y > 0 { visit(i - w); }
            if y + 1 < h { visit(i + w); }
        }
        cluster.push(c);
        area.push(n);
    }
    Regions { map, cluster, area }
}

/// Repeatedly dissolves regions smaller than `min_area` into the neighbour
/// they share the longest border with.
pub fn merge_small(labels: &mut Grid<u16>, min_area: usize) -> Regions {
    for _ in 0..6 {
        let reg = components(labels);
        let small: Vec<bool> = reg.area.iter().map(|&a| a < min_area).collect();
        if !small.iter().any(|&s| s) {
            return reg;
        }
        // border counts: small region -> neighbour cluster votes
        let mut votes: std::collections::HashMap<u32, std::collections::HashMap<u16, usize>> =
            Default::default();
        let (w, h) = (labels.w, labels.h);
        for y in 0..h {
            for x in 0..w {
                let r = reg.map.get(x, y);
                if !small[r as usize] {
                    continue;
                }
                for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)] {
                    if nx >= w || ny >= h {
                        continue;
                    }
                    let nr = reg.map.get(nx, ny);
                    if nr != r {
                        *votes.entry(r).or_default().entry(reg.cluster[nr as usize]).or_default() += 1;
                    }
                }
            }
        }
        let target: std::collections::HashMap<u32, u16> = votes
            .into_iter()
            .filter_map(|(r, v)| v.into_iter().max_by_key(|(_, n)| *n).map(|(c, _)| (r, c)))
            .collect();
        for i in 0..labels.data.len() {
            if let Some(&c) = target.get(&reg.map.data[i]) {
                labels.data[i] = c;
            }
        }
    }
    components(labels)
}
