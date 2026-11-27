//! hatch-sketch: turn any picture into a fineliner hatching drawing.
//!
//! Pipeline
//!  1. resize + convert to CIE Lab
//!  2. smooth, k-means colour clusters, mode filter, merge tiny regions
//!     -> a few flat shapes, like an illustrator blocking in a scene
//!  3. map every cluster to the closest pen of a fineliner set
//!     (near-white clusters stay bare paper)
//!  4. per pixel "ink coverage" = how much of that pen is needed for the tone
//!  5. per region a hatch angle (follows the shape if it is elongated)
//!  6. stack hatch layers: 1 layer for light tones, cross-hatching for darker
//!  7. every stroke is drawn with roughr so it wobbles like a hand-drawn line
//!  8. optional outlines for strong edges

mod color;
mod hatch;
mod outline;
mod segment;

use std::fmt::Write as _;
use std::path::PathBuf;

use clap::Parser;
use roughr::core::OptionsBuilder;
use roughr::generator::Generator;
use roughr::{Point2D, Srgba};

use color::{choose_pen, rgb_to_lab, Lab, Pen};
use hatch::{coverage, HatchParams, Stroke};
use segment::Grid;

#[derive(Parser, Debug)]
#[command(about = "Convert an image into a hand-drawn hatching sketch")]
struct Args {
    /// input image (png / jpg / webp)
    input: PathBuf,
    /// output svg
    #[arg(short, long, default_value = "sketch.svg")]
    output: PathBuf,
    /// also rasterise to this png
    #[arg(long)]
    png: Option<PathBuf>,
    /// working width in px (output has the same scale)
    #[arg(long, default_value_t = 700)]
    width: u32,
    /// number of colour clusters
    #[arg(short = 'k', long, default_value_t = 8)]
    colors: usize,
    /// smallest region as a fraction of the image area
    #[arg(long, default_value_t = 0.004)]
    min_area: f32,
    /// distance between hatch strokes (px)
    #[arg(long, default_value_t = 4.5)]
    gap: f32,
    /// pen width (px)
    #[arg(long, default_value_t = 1.0)]
    stroke_width: f32,
    /// roughr roughness
    #[arg(long, default_value_t = 0.4)]
    roughness: f32,
    /// roughr bowing
    #[arg(long, default_value_t = 0.35)]
    bowing: f32,
    /// >1 makes the drawing lighter, <1 darker
    #[arg(long, default_value_t = 1.3)]
    tone_gamma: f32,
    /// maximum number of hatch layers (1 = no cross-hatching)
    #[arg(long, default_value_t = 3)]
    max_layers: usize,
    /// let tone vary inside a shape (gradients, cross-hatch patches) instead
    /// of one even density per shape
    #[arg(long)]
    pixel_tone: bool,
    /// rounds off pixel steps along shape edges (blur radius, px; 0 = off)
    #[arg(long, default_value_t = 3)]
    edge_smooth: usize,
    /// draw contour lines on strong edges
    #[arg(long)]
    outlines: bool,
    /// edge strength (fraction of max) needed to start an outline
    #[arg(long, default_value_t = 0.28)]
    outline_threshold: f32,
    /// clusters lighter than this (Lab L) with little colour stay bare paper
    #[arg(long, default_value_t = 78.0)]
    paper_lightness: f32,
    /// white border around the drawing (px)
    #[arg(long, default_value_t = 30.0)]
    margin: f32,
    /// paper colour
    #[arg(long, default_value = "#f6f2ea")]
    paper: String,
    /// restrict to these pens, e.g. "teal,navy,blue,green,brown,red"
    #[arg(long, value_delimiter = ',')]
    pens: Option<Vec<String>>,
    #[arg(long, default_value_t = 7)]
    seed: u64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    // 1. load
    let img = image::open(&args.input)?.to_rgb8();
    let scale = args.width as f32 / img.width() as f32;
    let h = (img.height() as f32 * scale).round().max(1.0) as u32;
    let img = image::imageops::resize(&img, args.width, h, image::imageops::FilterType::Lanczos3);
    let (w, h) = (img.width() as usize, img.height() as usize);
    let lab = Grid {
        w,
        h,
        data: img.pixels().map(|p| rgb_to_lab(p[0], p[1], p[2])).collect(),
    };

    // 2. segmentation
    let smooth = segment::blur_lab(&lab, (w / 250).max(2), 3);
    let tone_src = segment::blur_lab(&lab, 1, 2);
    let (_, labels) = segment::kmeans(&smooth, args.colors, args.seed);
    let mut labels = segment::mode_filter(&labels, args.colors, (w / 180).max(2), 3);
    let min_area = ((w * h) as f32 * args.min_area) as usize;
    segment::merge_small(&mut labels, min_area.max(16));

    // mean colour of each cluster from the (lightly blurred) source
    let mut sums = vec![(0.0f64, 0.0f64, 0.0f64, 0usize); args.colors];
    for (i, &c) in labels.data.iter().enumerate() {
        let p = tone_src.data[i];
        let s = &mut sums[c as usize];
        s.0 += p.l as f64;
        s.1 += p.a as f64;
        s.2 += p.b as f64;
        s.3 += 1;
    }
    let centers: Vec<Lab> = sums
        .iter()
        .map(|s| {
            let n = s.3.max(1) as f64;
            Lab { l: (s.0 / n) as f32, a: (s.1 / n) as f32, b: (s.2 / n) as f32 }
        })
        .collect();

    // 3. pens
    let mut pens: Vec<Pen> = color::pen_set();
    if let Some(sel) = &args.pens {
        pens.retain(|p| sel.iter().any(|s| s.trim() == p.name));
        if pens.is_empty() {
            return Err("none of the requested pens exist".into());
        }
    }
    let cluster_pen: Vec<Option<usize>> = centers
        .iter()
        .map(|c| {
            let paper = c.l > args.paper_lightness && c.chroma() < 8.0;
            (!paper).then(|| choose_pen(c, &pens))
        })
        .collect();
    for (i, c) in centers.iter().enumerate() {
        eprintln!(
            "cluster {i}: L={:.0} C={:.0} -> {}",
            c.l,
            c.chroma(),
            cluster_pen[i].map(|p| pens[p].name).unwrap_or("paper")
        );
    }
    // neighbouring clusters that got the same pen become one shape; their
    // tonal difference is kept through the coverage map instead.
    let paper_id = pens.len() as u16;
    let pen_labels = Grid {
        w,
        h,
        data: labels.data.iter().map(|&c| cluster_pen[c as usize].map(|p| p as u16).unwrap_or(paper_id)).collect(),
    };
    let regions = segment::components(&pen_labels);
    let region_pen: Vec<usize> =
        regions.cluster.iter().map(|&p| if p == paper_id { usize::MAX } else { p as usize }).collect();

    // 4. ink coverage per pixel
    let mut cov = Grid::new(w, h, 0.0f32);
    for i in 0..w * h {
        let p = region_pen[regions.map.data[i] as usize];
        if p != usize::MAX {
            cov.data[i] = coverage(&tone_src.data[i], &pens[p], args.tone_gamma);
        }
    }
    // smooth the coverage on a large scale so layers change in broad,
    // calm gradients (like the sky in a hand drawing) instead of following
    // photo texture, which would chop strokes into dashes
    let cov = {
        let packed = Grid { w, h, data: cov.data.iter().map(|&c| Lab { l: c, a: 0.0, b: 0.0 }).collect() };
        let blurred = segment::blur_lab(&packed, (w / 90).max(2), 3);
        Grid { w, h, data: blurred.data.iter().map(|p| p.l).collect() }
    };
    let tone = Grid { w, h, data: tone_src.data.iter().map(|p| p.l).collect() };

    // 5/6. hatching
    let mut params = HatchParams {
        gap: args.gap,
        region_tone: !args.pixel_tone,
        edge_smooth: args.edge_smooth,
        ..Default::default()
    };
    params.layers.truncate(args.max_layers.max(1));
    let infos = hatch::analyse(&regions, &tone, &region_pen, &params);
    let mut strokes: Vec<Stroke> = vec![];
    for (rid, info) in infos.iter().enumerate() {
        let pen = region_pen[rid];
        if pen == usize::MAX {
            continue;
        }
        hatch::hatch_region(rid as u32, info, pen, &regions, &cov, &params, args.seed, &mut strokes);
    }
    eprintln!("{} regions, {} strokes", regions.area.len(), strokes.len());

    // 7. render with roughr
    let generator = Generator::default();
    let base = |pen: &Pen, seed: u64, width: f32, roughness: f32, pin_ends: bool| {
        let (r, g, b) = color::hex_to_rgb(pen.hex);
        OptionsBuilder::default()
            .stroke(Srgba::new(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0))
            .stroke_width(width)
            .roughness(roughness)
            .bowing(args.bowing)
            .max_randomness_offset(0.8)
            .disable_multi_stroke(true)
            // keep stroke ends exactly on the shape's edge so silhouettes stay crisp
            .preserve_vertices(pin_ends)
            .seed(seed)
            .build()
            .expect("options")
    };
    let m = args.margin;
    let mut per_pen: Vec<String> = vec![String::new(); pens.len()];
    for s in &strokes {
        let opts = Some(base(&pens[s.pen], s.seed, args.stroke_width, args.roughness, true));
        let d = generator.line(s.a.0 + m, s.a.1 + m, s.b.0 + m, s.b.1 + m, &opts);
        for p in Generator::to_paths(d) {
            per_pen[s.pen].push_str(&p.d);
        }
    }

    // 8. outlines
    let mut outline_paths: Vec<(usize, String)> = vec![];
    if args.outlines {
        let chains = outline::trace(&tone, args.outline_threshold, args.outline_threshold * 0.4, 10);
        for (ci, chain) in chains.iter().enumerate() {
            let pen = outline_pen(chain, &regions, &region_pen, &pens);
            let pts: Vec<Point2D<f32>> = chain.iter().map(|&(x, y)| Point2D::new(x + m, y + m)).collect();
            let opts = Some(base(&pens[pen], args.seed ^ ci as u64, args.stroke_width * 1.1, args.roughness * 0.6, false));
            let d = generator.linear_path(&pts, false, &opts);
            for p in Generator::to_paths(d) {
                outline_paths.push((pen, p.d));
            }
        }
        eprintln!("{} outline chains", chains.len());
    }

    let (sw, sh) = (w as f32 + 2.0 * m, h as f32 + 2.0 * m);
    let mut svg = String::new();
    writeln!(
        svg,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{sw}" height="{sh}" viewBox="0 0 {sw} {sh}">"#
    )?;
    writeln!(svg, r#"<rect width="100%" height="100%" fill="{}"/>"#, args.paper)?;
    // multiply blending makes crossing inks darken each other like real ink
    writeln!(
        svg,
        r#"<g fill="none" stroke-linecap="round" stroke-linejoin="round" stroke-width="{}" style="mix-blend-mode:multiply">"#,
        args.stroke_width
    )?;
    for (i, d) in per_pen.iter().enumerate() {
        if !d.is_empty() {
            writeln!(svg, r#"<path stroke="{}" stroke-opacity="0.88" d="{}"/>"#, pens[i].hex, d)?;
        }
    }
    for (pen, d) in &outline_paths {
        writeln!(svg, r#"<path stroke="{}" stroke-width="{}" d="{}"/>"#, pens[*pen].hex, args.stroke_width * 1.1, d)?;
    }
    writeln!(svg, "</g></svg>")?;
    std::fs::write(&args.output, &svg)?;
    eprintln!("wrote {}", args.output.display());

    if let Some(png) = &args.png {
        let tree = resvg::usvg::Tree::from_str(&svg, &resvg::usvg::Options::default())?;
        let size = tree.size().to_int_size();
        let mut pixmap = resvg::tiny_skia::Pixmap::new(size.width(), size.height()).ok_or("pixmap")?;
        resvg::render(&tree, resvg::tiny_skia::Transform::identity(), &mut pixmap.as_mut());
        pixmap.save_png(png)?;
        eprintln!("wrote {}", png.display());
    }
    Ok(())
}

/// Outline colour: the darkest inked pen on either side of the edge.
fn outline_pen(chain: &[(f32, f32)], regions: &segment::Regions, region_pen: &[usize], pens: &[Pen]) -> usize {
    let mid = chain[chain.len() / 2];
    let (w, h) = (regions.map.w as isize, regions.map.h as isize);
    let mut best: Option<usize> = None;
    for dy in -3..=3isize {
        for dx in -3..=3isize {
            let (x, y) = (mid.0 as isize + dx, mid.1 as isize + dy);
            if x < 0 || y < 0 || x >= w || y >= h {
                continue;
            }
            let p = region_pen[regions.map.get(x as usize, y as usize) as usize];
            if p == usize::MAX {
                continue;
            }
            if best.is_none_or(|b| pens[p].lab.l < pens[b].lab.l) {
                best = Some(p);
            }
        }
    }
    best.unwrap_or_else(|| pens.iter().position(|p| p.name == "grey").unwrap_or(0))
}

