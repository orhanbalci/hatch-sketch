# hatch-sketch

Turns any image into a fineliner hatching drawing: flat colour shapes filled
with parallel pen strokes, cross-hatched where the tone is darker, bare paper
for highlights. Every stroke is drawn with [roughr](https://crates.io/crates/roughr)
so it wobbles like a hand-drawn line.

```
cargo run --release -- photo.jpg -o sketch.svg --png sketch.png
cargo run --release -- photo.jpg --outlines -k 10            # detailed scenes
cargo run --release -- photo.jpg --pens teal,navy,blue,green,brown,red
```

## Example: Morning Church

| Photo | Sketch |
|---|---|
| ![Morning Church by Ngar Shun Victor Wong](https://121clicks.com/wp-content/uploads/2025/10/chromatic-awards-landscape-winners-featured.jpg) | ![](examples/morning_church_sketch.png) |

Drawn from ["Morning Church"](https://121clicks.com/inspirations/award-winning-landscape-photos-chromatic-awards/)
by **Ngar Shun Victor Wong** (Hong Kong), 1st place in the landscape
category of the 2024 Chromatic Photography Awards. All rights to the
original photo belong to the photographer; it is not included in this
repository and is shown above from its original source.

The photo is soft and low-contrast, so it was simplified first
(saturation ×1.6, 5 px median filter) and drawn with:

```
hatch-sketch church.png -k 4 --pens ochre,sky,grey --outlines \
  --outline-threshold 0.2 --paper-lightness 74 --width 900 --gap 5
```

## Algorithm

1. **Resize + Lab**: work at `--width` px in CIE Lab.
2. **Block in shapes**: box-blur, run k-means (`-k`, lightness down-weighted so
   shading stays one shape), apply a majority filter for smooth borders, then
   dissolve regions under `--min-area` into their longest-border neighbour.
3. **Pick pens**: map each cluster to the closest pen of a 20-colour fineliner
   set by hue first, lightness second. Light neutral clusters become paper
   (no ink). Neighbouring shapes that end up with the same pen are merged.
4. **Ink coverage**: per pixel,
   `max((L_paper − L) / (L_paper − L_pen), chroma / chroma_pen)`, raised to
   `--tone-gamma` and blurred broadly so tone changes as calm gradients.
5. **Hatch direction per shape**: a structure tensor of the shape silhouette
   plus tone. Elongated shapes hatch along their length (snapped to
   0/30/45/60/120/135/150°). Other shapes get a diagonal. Adjacent shapes
   with the same pen are forced at least 25° apart.
6. **Layers**: layer 1 starts at coverage 0.06, a cross layer (+90°, nudged
   off vertical) at 0.42, a third (+45°) at 0.88. By default each shape gets
   one even density from its mean coverage (`--pixel-tone` lets tone vary
   inside a shape instead). Parallel lines are clipped against a lightly
   blurred copy of the shape (`--edge-smooth`), with each crossing located to
   sub-pixel precision, so all strokes end on one smooth contour and the
   silhouette stays crisp. Tiny holes are bridged and short dashes dropped.
7. **Render**: each stroke goes through `roughr::Generator::line`
   (single stroke, low roughness, own seed, `preserve_vertices` so the ends
   stay on the contour), grouped into one `<path>` per pen,
   with multiply blending so crossings darken like ink. resvg makes the PNG.
8. **`--outlines`** (optional): Canny-style edges → chain tracing →
   Douglas–Peucker → `roughr` `linear_path`, drawn in the darker neighbouring pen.

Useful knobs: `--gap` (stroke spacing), `--max-layers`, `--tone-gamma`,
`--roughness`, `--bowing`, `--stroke-width`, `--margin`, `--paper`,
`--paper-lightness` (how light a colour must be to stay bare paper),
`--edge-smooth`, `--pixel-tone`, `--seed`.

## roughr version

`roughr` comes from git at rev `0e66e76`, which fixes `Generator::to_paths`
writing move ops as `L` instead of `M` (paths rendered as nothing). Switch
back to a crates.io version once a release with that fix is out.
