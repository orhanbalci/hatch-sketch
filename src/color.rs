//! Colour science helpers and the fineliner pen set.

#[derive(Clone, Copy, Debug, Default)]
pub struct Lab {
    pub l: f32,
    pub a: f32,
    pub b: f32,
}

impl Lab {
    pub fn chroma(&self) -> f32 {
        (self.a * self.a + self.b * self.b).sqrt()
    }

    pub fn dist2(&self, o: &Lab) -> f32 {
        let (dl, da, db) = (self.l - o.l, self.a - o.a, self.b - o.b);
        dl * dl + da * da + db * db
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

pub fn rgb_to_lab(r: u8, g: u8, b: u8) -> Lab {
    let r = srgb_to_linear(r as f32 / 255.0);
    let g = srgb_to_linear(g as f32 / 255.0);
    let b = srgb_to_linear(b as f32 / 255.0);
    // D65
    let x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047;
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883;
    let f = |t: f32| {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    Lab { l: 116.0 * fy - 16.0, a: 500.0 * (fx - fy), b: 200.0 * (fy - fz) }
}

pub fn hex_to_rgb(hex: &str) -> (u8, u8, u8) {
    let h = hex.trim_start_matches('#');
    let p = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).expect("bad hex colour");
    (p(0), p(2), p(4))
}

#[derive(Clone, Debug)]
pub struct Pen {
    pub name: &'static str,
    pub hex: &'static str,
    pub lab: Lab,
}

/// A typical 20-colour fineliner set. Ink colours are what the pen leaves on
/// paper as a single stroke, so they are fairly saturated and mid-dark.
pub fn pen_set() -> Vec<Pen> {
    const PENS: &[(&str, &str)] = &[
        ("black", "#1e1e24"),
        ("grey", "#6e6e72"),
        ("navy", "#2c2f86"),
        ("blue", "#1f74c4"),
        ("sky", "#45a8df"),
        ("teal", "#21a99a"),
        ("turquoise", "#3cc4c4"),
        ("dark-green", "#1d6a3c"),
        ("green", "#4fae3a"),
        ("lime", "#9cc832"),
        ("olive", "#6f7a2a"),
        ("yellow", "#f0c419"),
        ("ochre", "#c98d36"),
        ("orange", "#ee7d22"),
        ("red", "#d22f2a"),
        ("crimson", "#a3203a"),
        ("pink", "#e3609a"),
        ("purple", "#6e3a9e"),
        ("lilac", "#9a85d4"),
        ("brown", "#6e4230"),
    ];
    PENS.iter()
        .map(|&(name, hex)| {
            let (r, g, b) = hex_to_rgb(hex);
            Pen { name, hex, lab: rgb_to_lab(r, g, b) }
        })
        .collect()
}

fn hue_deg(l: &Lab) -> f32 {
    l.b.atan2(l.a).to_degrees()
}

fn hue_diff(a: f32, b: f32) -> f32 {
    let d = (a - b).abs() % 360.0;
    if d > 180.0 { 360.0 - d } else { d }
}

/// Pick the pen that best represents a colour. Tone is produced by line
/// density, so hue matters most; lightness only breaks ties between pens of a
/// similar hue (navy vs blue vs sky).
pub fn choose_pen(c: &Lab, pens: &[Pen]) -> usize {
    let chroma = c.chroma();
    if chroma < 9.0 {
        // neutral: black for dark areas, grey for the rest
        let name = if c.l < 40.0 { "black" } else { "grey" };
        return pens.iter().position(|p| p.name == name).unwrap_or(0);
    }
    let h = hue_deg(c);
    let mut best = (f32::MAX, 0);
    for (i, p) in pens.iter().enumerate() {
        let pc = p.lab.chroma();
        if pc < 9.0 {
            continue;
        }
        // a pen can only darken paper, so prefer pens at least as dark as the colour
        let too_light = (p.lab.l - c.l).max(0.0);
        let score = hue_diff(h, hue_deg(&p.lab)) * 1.0
            + (p.lab.l - c.l).abs() * 0.35
            + too_light * 0.6
            + (pc - chroma).abs() * 0.12;
        if score < best.0 {
            best = (score, i);
        }
    }
    best.1
}
