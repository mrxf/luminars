//! Source-space hair pass shared by the CPU and wgpu paths. Work in display
//! coordinates for strand contrast and swatches, composite alpha in linear light.
use crate::RenderInput;
use luminars_core::color::{linear_luma, linear_to_srgb, srgb_to_linear};
use luminars_core::{LinearImage, LuminarsError, MaskBuffer, Result};
use luminars_vision::{box_filter, guided_filter};
use rayon::prelude::*;
use std::borrow::Cow;

fn ramp(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn radius(short_edge: u32) -> usize {
    ((short_edge as f32 * 0.0035).round() as usize).clamp(2, 18)
}

pub(crate) fn halo(short_edge: u32) -> usize {
    // Guided filter (2r), interior support (6r) and strand feathering (<= r).
    9 * radius(short_edge)
}

fn display(p: [f32; 4]) -> [f32; 3] {
    [p[0], p[1], p[2]].map(linear_to_srgb)
}

fn aligned_alpha(
    input: &RenderInput<'_>,
    patch: &LinearImage,
    x0: i32,
    y0: i32,
    r: usize,
) -> Result<MaskBuffer> {
    let mask = input
        .analysis
        .and_then(|a| a.hair_mask.as_ref())
        .ok_or_else(|| LuminarsError::Vision("hair adjustment requires a hair mask".into()))?;
    let mut alpha = MaskBuffer::filled(patch.width, patch.height, 0.)?;
    let w = input.image.width;
    let h = input.image.height;
    let sx = mask.width as f32 / w as f32;
    let sy = mask.height as f32 / h as f32;
    for (i, v) in alpha.data.iter_mut().enumerate() {
        let x = (x0 + (i % patch.width as usize) as i32).clamp(0, w as i32 - 1);
        let y = (y0 + (i / patch.width as usize) as i32).clamp(0, h as i32 - 1);
        *v = mask.sample_bilinear((x as f32 + 0.5) * sx - 0.5, (y as f32 + 0.5) * sy - 0.5);
    }
    // Preserve exact full-resolution mattes. With proxy masks, never grow into
    // excluded skin, glasses, eyebrows or background on an equal-luma edge.
    if (w, h) != (mask.width, mask.height) && alpha.data.iter().any(|&v| v > 0.02) {
        let refined = guided_filter(&patch.to_luma_mask(), &alpha, r, 0.0006)?;
        for (v, q) in alpha.data.iter_mut().zip(refined.data) {
            *v = ramp(0.07, 0.93, v.min(q));
        }
    }
    for (v, p) in alpha.data.iter_mut().zip(&patch.pixels) {
        *v = v.clamp(0., 1.) * p[3].clamp(0., 1.);
    }
    Ok(alpha)
}

fn aligned_skin(input: &RenderInput<'_>, patch: &LinearImage, x0: i32, y0: i32) -> Vec<f32> {
    let n = (patch.width as usize) * (patch.height as usize);
    let Some(mask) = input.analysis.map(|a| &a.skin_mask) else {
        return vec![0.; n];
    };
    let w = input.image.width;
    let h = input.image.height;
    let sx = mask.width as f32 / w as f32;
    let sy = mask.height as f32 / h as f32;
    let mut out = vec![0.; n];
    for (i, v) in out.iter_mut().enumerate() {
        let x = (x0 + (i % patch.width as usize) as i32).clamp(0, w as i32 - 1);
        let y = (y0 + (i / patch.width as usize) as i32).clamp(0, h as i32 - 1);
        *v = mask
            .sample_bilinear((x as f32 + 0.5) * sx - 0.5, (y as f32 + 0.5) * sy - 0.5)
            .clamp(0., 1.);
    }
    out
}

// A strand must have a bright continuation on both sides along its tangent,
// and two darker donors across its normal. A lone glint or the edge of a
// broad specular band cannot provide that combination.
struct StrandProbe {
    normal: usize,
    tangent: usize,
    tx: isize,
    ty: isize,
    ux: f32,
    uy: f32,
    wide: bool,
}

struct Strands<'a> {
    src: &'a LinearImage,
    y: &'a [f32],
    mask: &'a [f32],
    probes: Vec<StrandProbe>,
    radius: usize,
    bound: usize,
}

impl<'a> Strands<'a> {
    fn new(src: &'a LinearImage, y: &'a [f32], mask: &'a [f32], r: usize) -> Self {
        let w = src.width as isize;
        let t_scale = r.max(2) as f32;
        let wide_n = (2 * r).min(r + 4);
        let normal_scales = [r.div_ceil(2).max(2), r, wide_n];
        let mut probes = Vec::with_capacity(24);
        for &n_scale in &normal_scales {
            for k in 0..8 {
                let angle = k as f32 * std::f32::consts::FRAC_PI_8;
                let (sin_a, cos_a) = angle.sin_cos();
                let nx = (cos_a * n_scale as f32).round() as isize;
                let ny = (sin_a * n_scale as f32).round() as isize;
                let tx = (sin_a * t_scale).round() as isize;
                let ty = (-cos_a * t_scale).round() as isize;
                let normal = (nx + w * ny).unsigned_abs();
                let tangent = (tx + w * ty).unsigned_abs();
                if normal == 0 || tangent == 0 {
                    continue;
                }
                if probes
                    .iter()
                    .any(|p: &StrandProbe| p.normal == normal && p.tangent == tangent)
                {
                    continue;
                }
                let t_len = (tx as f32).hypot(ty as f32).max(1.);
                probes.push(StrandProbe {
                    normal,
                    tangent,
                    tx,
                    ty,
                    ux: tx as f32 / t_len,
                    uy: ty as f32 / t_len,
                    wide: n_scale > r,
                });
            }
        }
        Self {
            src,
            y,
            mask,
            probes,
            radius: r,
            bound: wide_n.max(r),
        }
    }

    // A sliver of bright background between flyaways can look exactly like a
    // white strand. Keep strong interior containment against background while
    // allowing repairs up to skin boundaries (temples, ears, forehead hairline).
    // Splat anisotropically along the strand tangent using weighted averaging
    // from immutable source samples only (no recursive growth).
    fn repairs(&self, skin: &[f32], threshold: f32) -> Vec<[f32; 4]> {
        let (w, h) = (self.src.width as usize, self.src.height as usize);
        let r = self.radius;
        let non_bg: Vec<f32> = self
            .mask
            .iter()
            .zip(skin)
            .map(|(&hm, &sm)| (hm + sm).min(1.))
            .collect();
        let cov_r = (4 * r).min(24);
        let coverage = box_filter(&non_bg, w, h, cov_r);
        let mut acc = vec![[0.; 5]; w * h];
        let t_reach = (r + 1).clamp(2, 5) as isize;
        let n_reach = r.div_ceil(2).clamp(1, 3) as isize;
        let t_reach_f = t_reach as f32;
        let n_reach_f = n_reach as f32;
        for i in 0..self.y.len() {
            if coverage[i] < 0.80 || self.y[i] < 0.23 {
                continue;
            }
            let Some((donor, score, ux, uy)) = self.donor(i, display(self.src.pixels[i]), threshold)
            else {
                continue;
            };
            let score = score * ramp(0.80, 0.96, coverage[i]);
            let base = linear_luma(donor);
            let (x, y) = ((i % w) as isize, (i / w) as isize);
            let y_min = (y - t_reach).max(0);
            let y_max = (y + t_reach).min(h as isize - 1);
            let x_min = (x - t_reach).max(0);
            let x_max = (x + t_reach).min(w as isize - 1);
            for yy in y_min..=y_max {
                let dy = (yy - y) as f32;
                for xx in x_min..=x_max {
                    let j = (yy as usize) * w + (xx as usize);
                    let mut weight = score;
                    if j != i {
                        let dx = (xx - x) as f32;
                        let along = (dx * ux + dy * uy).abs();
                        let across = (-dx * uy + dy * ux).abs();
                        let d_ell = (along / t_reach_f).hypot(across / n_reach_f);
                        if d_ell > 1.25 || self.mask[j] < 0.55 || self.y[j] <= base + 0.015 {
                            continue;
                        }
                        let [sr, sg, sb] = display(self.src.pixels[j]);
                        let chroma = sr.max(sg).max(sb) - sr.min(sg).min(sb);
                        weight *= (1. - ramp(0.05, 0.14, chroma))
                            * (1. - ramp(0.65, 1.25, d_ell))
                            * ramp(0.015, 0.085, self.y[j] - base);
                    }
                    if weight > 1e-4 {
                        let slot = &mut acc[j];
                        slot[0] += weight * donor[0];
                        slot[1] += weight * donor[1];
                        slot[2] += weight * donor[2];
                        slot[3] += weight;
                        if slot[4] < weight {
                            slot[4] = weight;
                        }
                    }
                }
            }
        }
        acc.into_iter()
            .map(|a| {
                if a[3] > 0. {
                    [a[0] / a[3], a[1] / a[3], a[2] / a[3], a[4]]
                } else {
                    [0.; 4]
                }
            })
            .collect()
    }

    fn donor(&self, i: usize, rgb: [f32; 3], threshold: f32) -> Option<([f32; 3], f32, f32, f32)> {
        let (w, h) = (self.src.width as usize, self.src.height as usize);
        let (x, y) = (i % w, i / w);
        let bnd = self.bound;
        let m = self.radius;
        let center = self.y[i];
        if center < 0.23
            || self.mask[i] < 0.42
            || x < bnd
            || x + bnd >= w
            || y < bnd
            || y + bnd >= h
        {
            return None;
        }
        let [r, g, b] = rgb;
        let chroma = r.max(g).max(b) - r.min(g).min(b);
        let neutral = 1. - ramp(0.045, 0.16, chroma);
        let bright = ramp(0.23, 0.43, center);
        if neutral * bright <= threshold {
            return None;
        }
        let mut best = threshold;
        let mut result = None;
        for probe in &self.probes {
            let (a, b) = (i - probe.normal, i + probe.normal);
            let confidence = self.mask[a]
                .min(self.mask[b])
                .min(self.mask[i - probe.tangent])
                .min(self.mask[i + probe.tangent]);
            let base = self.y[a].max(self.y[b]);
            let contrast = center - base;
            if contrast <= 0.075 || confidence < 0.40 {
                continue;
            }
            let along = self.y[i - probe.tangent].min(self.y[i + probe.tangent]);
            let continuity = ramp(0.18, 0.63, (along - base) / contrast);
            let mut score = neutral
                * bright
                * continuity
                * ramp(0.075, 0.22, contrast)
                * ramp(0.4, 0.82, confidence)
                * (1. - ramp(0.11, 0.32, (self.y[a] - self.y[b]).abs()));
            if probe.wide {
                score *= 0.94;
            }
            if score <= best {
                continue;
            }
            // A short sparkle can also form a local ridge. Trace it farther
            // in both directions with a narrow tolerance for curved strands.
            let step = (3 * m) as f32 / (probe.tx as f32).hypot(probe.ty as f32);
            let trace = |sign: f32| {
                let xx = x as isize + (probe.tx as f32 * step * sign).round() as isize;
                let yy = y as isize + (probe.ty as f32 * step * sign).round() as isize;
                let slack = m.div_ceil(2) as isize;
                let mut peak = 0.0f32;
                for j in yy - slack..=yy + slack {
                    for k in xx - slack..=xx + slack {
                        if (0..w as isize).contains(&k) && (0..h as isize).contains(&j) {
                            let index = j as usize * w + k as usize;
                            peak = peak.max(self.y[index] * self.mask[index]);
                        }
                    }
                }
                ramp(0.22, 0.55, (peak - base) / contrast)
            };
            let backward = trace(-1.);
            let forward = trace(1.);
            let mut support = backward.min(forward);
            // At a strand tip the far sample on one side leaves the strand.
            // Require extra length on the other side and a strong local ridge.
            if support < 1. && contrast > 0.22 {
                let inward = if backward > forward { -1. } else { 1. };
                let extension = forward.max(backward).min(trace(1.5 * inward));
                support = support.max(extension * ramp(0.22, 0.35, contrast) * 0.9);
            }
            let score = score * support;
            if score > best {
                best = score;
                let left = display(self.src.pixels[a]);
                let right = display(self.src.pixels[b]);
                // Retain a small positive ridge so the restored strand doesn't
                // disappear into a flat line at maximum removal.
                let target = std::array::from_fn(|c| 0.5 * (left[c] + right[c]) + 0.045 * contrast);
                result = Some((
                    target,
                    ramp(threshold, (threshold + 0.32).min(1.), score),
                    probe.ux,
                    probe.uy,
                ));
            }
        }
        result
    }
}

fn masked_mean(y: &[f32], mask: &MaskBuffer, r: usize) -> Vec<f32> {
    let (w, h) = (mask.width as usize, mask.height as usize);
    let weighted: Vec<_> = y.iter().zip(&mask.data).map(|(v, a)| v * a).collect();
    let mut sum = box_filter(&weighted, w, h, r);
    let weights = box_filter(&mask.data, w, h, r);
    for (s, a) in sum.iter_mut().zip(weights) {
        *s /= a.max(1e-4);
    }
    sum
}

/// When the recipe only edits hair, skip the general color pipeline. Even at
/// default settings its highlight roll-off would alter bright non-hair pixels.
/// Geometry, liquify and post-crop effects are still handled by the caller.
pub(crate) fn process_patch(
    input: &RenderInput<'_>,
    src: &LinearImage,
    x0: i32,
    y0: i32,
    render: impl FnOnce(&LinearImage) -> Result<LinearImage>,
) -> Result<LinearImage> {
    let cfg = &input.recipe.retouch;
    if !cfg.hair_active() {
        return render(src);
    }
    let prepared = prepare(input, src, x0, y0)?;
    if input.recipe.color == luminars_core::ColorPipeline::default()
        && input.lut.is_none()
        && input.recipe.detail.is_noop()
        && !cfg.auto_blemish_removal.enabled
        && cfg.frequency_separation.skin_evenness == 0.
        && cfg.frequency_separation.chroma_evenness == 0.
        && cfg.skin_finish.is_noop()
        && cfg.eye_brighten == 0.
        && cfg.eye_detail.is_noop()
        && cfg.teeth_whiten == 0.
        && cfg.lip_retouch.is_noop()
    {
        return Ok(prepared.into_owned());
    }
    render(&prepared)
}

fn prepare<'a>(
    input: &RenderInput<'_>,
    src: &'a LinearImage,
    x0: i32,
    y0: i32,
) -> Result<Cow<'a, LinearImage>> {
    let cfg = &input.recipe.retouch;
    if !cfg.hair_active() {
        return Ok(Cow::Borrowed(src));
    }
    let r = radius(input.image.short_edge());
    let alpha = aligned_alpha(input, src, x0, y0, r)?;
    if !alpha.data.iter().any(|&v| v > 0.001) {
        return Ok(Cow::Borrowed(src));
    }
    let y: Vec<_> = src
        .pixels
        .iter()
        .map(|&p| linear_luma(display(p)))
        .collect();
    let strands = Strands::new(src, &y, &alpha.data, r);
    let gray = &cfg.gray_hair_removal;
    let repairs = (gray.strength > 0. && gray.threshold < 1.).then(|| {
        let skin = aligned_skin(input, src, x0, y0);
        strands.repairs(&skin, gray.threshold)
    });
    let dye = &cfg.hair_recolor;
    let swatch = dye.color_srgb.map(|v| v as f32 / 255.);
    let texture = (cfg.hair_texture != 0.).then(|| masked_mean(&y, &alpha, r.div_ceil(2)));
    let shine = (cfg.hair_shine != 0.).then(|| masked_mean(&y, &alpha, 3 * r));

    let pixels = src
        .pixels
        .par_iter()
        .enumerate()
        .map(|(i, &p)| {
            let opacity = alpha.data[i];
            if opacity <= 0.001 || p[..3].iter().any(|&v| v > 1.) {
                return p;
            }
            let mut rgb = display(p);
            let mut repair = 0.;
            if let Some(field) = &repairs {
                let target = field[i];
                repair = gray.strength * target[3];
                for c in 0..3 {
                    rgb[c] += repair * (target[c] - rgb[c]);
                }
            }
            let value = linear_luma(rgb);
            if dye.strength > 0. {
                // The swatch describes a dark midtone. Map shadows proportionally
                // and roll the upper branch toward white, preserving specular light.
                let amount = dye.strength * (1. - ramp(0.46, 0.90, value));
                for c in 0..3 {
                    let tint = if value <= 0.22 {
                        swatch[c] * (value / 0.22)
                    } else {
                        swatch[c] + (1. - swatch[c]) * ((value - 0.22) / 0.78)
                    };
                    rgb[c] += amount * (tint - rgb[c]);
                }
            }
            let mut delta = 0.;
            if let Some(local) = &shine {
                let sheen = ramp(0.09, 0.36, local[i]) * (1. - ramp(0.55, 0.95, value));
                delta += cfg.hair_shine * sheen * value * 0.34;
            }
            if let Some(local) = &texture {
                delta +=
                    cfg.hair_texture * (1. - repair) * (y[i] - local[i]).clamp(-0.08, 0.08) * 0.65;
            }
            if repair == 0. && dye.strength == 0. && delta == 0. {
                return p;
            }
            let mut out = p;
            for c in 0..3 {
                let target = srgb_to_linear((rgb[c] + delta).clamp(0., 1.));
                out[c] += opacity * (target - p[c]);
            }
            out
        })
        .collect();
    Ok(Cow::Owned(LinearImage {
        width: src.width,
        height: src.height,
        pixels,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CpuBackend, RenderBackend, RenderOptions};
    use luminars_core::Recipe;
    use luminars_vision::VisionAnalysis;

    fn scene() -> (LinearImage, VisionAnalysis) {
        let mut src = LinearImage::new(144, 128).unwrap();
        let mut hair = MaskBuffer::filled(144, 128, 0.).unwrap();
        for (i, p) in src.pixels.iter_mut().enumerate() {
            let (x, y) = (i % 144, i / 144);
            if (12..130).contains(&x) && (10..118).contains(&y) {
                hair.data[i] = 1.;
            }
            *p = match (x, y) {
                (64, _) | (85..=102, _) | (42, 44) | (14, _) => [0.61, 0.6, 0.59, 1.],
                (30, _) => [0.75, 0.32, 0.04, 1.],
                _ if x == y && y > 76 => [0.55, 0.55, 0.55, 1.],
                _ => [0.035, 0.022, 0.018, 1.],
            };
        }
        src.pixels[60 * 144 + 49][3] = 0.;
        let analysis = VisionAnalysis {
            backend_name: "fixture".into(),
            hair_mask: Some(hair),
            skin_mask: MaskBuffer::filled(144, 128, 0.).unwrap(),
            eye_mask: None,
            teeth_mask: None,
            lip_mask: None,
            blemish_mask: None,
            blemish_count: 0,
            faces: vec![],
            bodies: vec![],
        };
        (src, analysis)
    }

    fn pass(src: &LinearImage, a: &VisionAnalysis, recipe: &Recipe) -> LinearImage {
        prepare(
            &RenderInput {
                image: src,
                recipe,
                analysis: Some(a),
                lut: None,
                options: RenderOptions::default(),
            },
            src,
            0,
            0,
        )
        .unwrap()
        .into_owned()
    }

    #[test]
    fn repairs_linear_and_oblique_strands_but_not_glare_or_background() {
        let (img, a) = scene();
        let mut recipe = Recipe::default();
        recipe.retouch.gray_hair_removal.strength = 1.;
        let out = pass(&img, &a, &recipe);
        for (x, y) in [(64, 64), (105, 105)] {
            let p = out.pixels[y * 144 + x];
            assert!(p[0] < 0.12 && p[0] > p[1] && p[1] > p[2], "donor {p:?}");
        }
        for (x, y) in [(42, 44), (91, 44), (85, 44), (30, 48), (64, 3), (14, 60)] {
            let i = y * 144 + x;
            assert_eq!(out.pixels[i], img.pixels[i], "changed ({x},{y})");
        }
        recipe.retouch.gray_hair_removal.threshold = 1.;
        assert_eq!(pass(&img, &a, &recipe).pixels, img.pixels);
    }

    #[test]
    fn repairs_skin_adjacent_and_paired_parallel_strands() {
        let (mut img, mut a) = scene();
        // Place skin immediately to the left of the hair border (x < 12) so the
        // hairline strand at x = 16 is skin-bounded rather than background-bounded.
        for y in 0..128 {
            for x in 0..12 {
                a.skin_mask.data[y * 144 + x] = 1.;
            }
            // Narrow hairline gray strand 4px from the skin boundary
            img.pixels[y * 144 + 16] = [0.61, 0.6, 0.59, 1.];
            // Closely spaced parallel gray pair (2px apart) in hair interior
            img.pixels[y * 144 + 52] = [0.61, 0.6, 0.59, 1.];
            img.pixels[y * 144 + 54] = [0.61, 0.6, 0.59, 1.];
        }
        let mut recipe = Recipe::default();
        recipe.retouch.gray_hair_removal.strength = 1.;
        let out = pass(&img, &a, &recipe);
        for (x, y) in [(16, 60), (52, 60), (54, 60)] {
            let p = out.pixels[y * 144 + x];
            assert!(p[0] < 0.18, "expected repair at ({x},{y}), got {p:?}");
        }
        // Broad glare band and skin pixels must remain untouched.
        for (x, y) in [(6, 60), (85, 44), (91, 44)] {
            let i = y * 144 + x;
            assert_eq!(out.pixels[i], img.pixels[i], "changed ({x},{y})");
        }
    }

    #[test]
    fn restores_antialiased_curves_and_rejects_short_specular_streaks() {
        let (mut img, a) = scene();
        let original = 0.15;
        let mut affected = Vec::new();
        for (i, p) in img.pixels.iter_mut().enumerate() {
            let (x, y) = (i % 144, i / 144);
            let center = 60. + 0.007 * (y as f32 - 64.).powi(2);
            let coverage = (1.18 - (x as f32 - center).abs()).clamp(0., 1.);
            let mut v = original;
            if coverage > 0. {
                v += coverage * 0.6;
                if (27..100).contains(&y) {
                    affected.push(i);
                }
            } else if x == 40 && (44..51).contains(&y) {
                v = 0.75;
            }
            let linear = srgb_to_linear(v);
            *p = [linear, linear, linear, 1.];
        }
        let mut recipe = Recipe::default();
        recipe.retouch.gray_hair_removal.strength = 0.92;
        let out = pass(&img, &a, &recipe);
        let error = |image: &LinearImage| {
            affected
                .iter()
                .map(|&i| (linear_to_srgb(image.pixels[i][1]) - original).abs())
                .sum::<f32>()
        };
        assert!(error(&out) < 0.35 * error(&img));
        for y in 44..51 {
            let i = y * 144 + 40;
            assert_eq!(out.pixels[i], img.pixels[i]);
        }
    }

    #[test]
    fn dye_preserves_alpha_luminance_order_and_excluded_pixels() {
        let (mut img, mut a) = scene();
        let mut recipe = Recipe::default();
        assert_eq!(pass(&img, &a, &recipe).pixels, img.pixels);
        let i = 60 * 144 + 50;
        img.pixels[i + 1] = [0.15, 0.15, 0.15, 1.];
        img.pixels[i + 2] = [1.; 4];
        a.hair_mask.as_mut().unwrap().data[i + 3] = 0.5;
        recipe.retouch.hair_recolor.strength = 1.;
        let out = pass(&img, &a, &recipe);
        assert!(out.pixels[i][0] > 2. * out.pixels[i][1]);
        assert!(out.pixels[i][0] < out.pixels[i + 1][0]);
        assert!((out.pixels[i + 3][0] - 0.5 * (out.pixels[i][0] + img.pixels[i][0])).abs() < 1e-6);
        for j in [i - 1, i + 2, 1, 64] {
            for c in 0..4 {
                assert!((out.pixels[j][c] - img.pixels[j][c]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn shine_and_texture_work_independently() {
        let (img, a) = scene();
        let mut recipe = Recipe::default();
        for sign in [-1., 1.] {
            recipe.retouch.hair_shine = sign;
            recipe.retouch.hair_texture = 0.;
            let out = pass(&img, &a, &recipe);
            let i = 56 * 144 + 51;
            assert!((out.pixels[i][1] - img.pixels[i][1]) * sign > 1e-4);
            recipe.retouch.hair_shine = 0.;
            recipe.retouch.hair_texture = sign;
            let out = pass(&img, &a, &recipe);
            let i = 56 * 144 + 64;
            assert!((out.pixels[i][1] - img.pixels[i][1]) * sign > 1e-4);
            assert_eq!(out.pixels[64], img.pixels[64]);
        }
    }

    #[test]
    fn proxy_mask_and_full_resolution_strands_match_across_tile_seams() {
        let (mut img, mut a) = scene();
        img.pixels[1] = [1., 0.96, 0.90, 1.];
        a.hair_mask = Some(a.hair_mask.unwrap().resize_bilinear(72, 64).unwrap());
        let mut recipe = Recipe::default();
        recipe.retouch.gray_hair_removal.strength = 0.95;
        recipe.retouch.hair_recolor.strength = 0.74;
        recipe.retouch.hair_shine = 0.2;
        recipe.retouch.hair_texture = 0.3;
        let render = |size| {
            CpuBackend
                .render(&RenderInput {
                    image: &img,
                    recipe: &recipe,
                    analysis: Some(&a),
                    lut: None,
                    options: RenderOptions {
                        max_tile_size: size,
                    },
                })
                .unwrap()
        };
        let tiled = render(64);
        let whole = render(2048);
        assert_eq!(whole.pixels[1], img.pixels[1]);
        for (i, (p, q)) in tiled.pixels.iter().zip(whole.pixels).enumerate() {
            for c in 0..4 {
                assert!((p[c] - q[c]).abs() < 1e-4, "pixel {i}: {p:?} vs {q:?}");
            }
        }
    }
}
