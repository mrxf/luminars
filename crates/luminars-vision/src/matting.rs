//! ViTMatte-B runs at source scale only on uncertain borders. Overlap weights
//! avoid a hard cut where two predictions see different context.
use crate::box_filter;
use luminars_core::color::linear_to_srgb;
use luminars_core::{LinearImage, LuminarsError, MaskBuffer, Result};

const UNKNOWN: f32 = 128.0 / 255.0;

fn trimap(coarse: &MaskBuffer) -> MaskBuffer {
    let w = coarse.width as usize;
    let h = coarse.height as usize;
    let radius = ((w.min(h) as f32 * 0.012).round() as usize).clamp(1, 8);
    let fg: Vec<_> = coarse
        .data
        .iter()
        .map(|&p| if p >= 0.5 { 1. } else { 0. })
        .collect();
    let fraction = box_filter(&fg, w, h, radius);
    let mut result = coarse.clone();
    for (p, f) in result.data.iter_mut().zip(fraction) {
        *p = if *p <= 0.08 && f < 0.001 {
            0.
        } else if *p >= 0.92 && f > 0.999 {
            1.
        } else {
            UNKNOWN
        };
    }
    result
}

// A native-size tile includes real context on each side whenever possible.
fn starts(length: usize, edge: usize) -> Vec<usize> {
    if length <= edge {
        return vec![0];
    }
    let n = (length - edge).div_ceil(edge * 3 / 4);
    (0..=n).map(|i| (i * (length - edge)) / n).collect()
}

pub(crate) fn refine(
    img: &LinearImage,
    coarse: &MaskBuffer,
    edge: usize,
    mut infer: impl FnMut(Vec<f32>) -> Result<Vec<f32>>,
) -> Result<MaskBuffer> {
    if !(16..=2048).contains(&edge) {
        return Err(LuminarsError::Vision(format!(
            "invalid matte tile size {edge}"
        )));
    }
    let (w, h) = (img.width as usize, img.height as usize);
    let tri = trimap(coarse);
    if !tri.data.contains(&1.) || !tri.data.contains(&UNKNOWN) {
        return Ok(coarse.clone());
    }
    let mut alpha = MaskBuffer::filled(img.width, img.height, 0.)?;
    let sx = tri.width as f32 / w as f32;
    let sy = tri.height as f32 / h as f32;
    let label = |x: usize, y: usize| {
        tri.get_clamped(
            ((x as f32 + 0.5) * sx) as i32,
            ((y as f32 + 0.5) * sy) as i32,
        )
    };
    for y in 0..h {
        for x in 0..w {
            if label(x, y) == 1. {
                alpha.data[y * w + x] = 1.;
            }
        }
    }
    let area = edge * edge;
    let feather = |i: usize| ((i + 1).min(edge - i) as f32 / (edge as f32 * 0.125)).min(1.);
    // Every tile covering an unknown pixel runs inference. The sum of the
    // separable overlap weights factors into two short vectors, saving a
    // second full-size f32 buffer (240 MB at 60 MP).
    let axis = |length| {
        let origins = starts(length, edge);
        let mut weights = vec![0.; length];
        for &start in &origins {
            for (i, total) in weights[start..].iter_mut().take(edge).enumerate() {
                *total += feather(i);
            }
        }
        (origins, weights)
    };
    let (xs, wx) = axis(w);
    let (ys, wy) = axis(h);
    for &y0 in &ys {
        for &x0 in &xs {
            let rows = (h - y0).min(edge);
            let cols = (w - x0).min(edge);
            if !(0..rows).any(|y| (0..cols).any(|x| label(x0 + x, y0 + y) == UNKNOWN)) {
                continue;
            }
            let mut input = vec![0.; 4 * area];
            for y in 0..edge {
                for x in 0..edge {
                    let i = y * edge + x;
                    let p = img.get_clamped((x0 + x) as i32, (y0 + y) as i32);
                    for c in 0..3 {
                        input[c * area + i] = 2. * linear_to_srgb(p[c]) - 1.;
                    }
                    input[3 * area + i] = label(x0 + x, y0 + y);
                }
            }
            let pred = infer(input)?;
            if pred.len() != area
                || pred
                    .iter()
                    .any(|p| !p.is_finite() || !(-0.001..=1.001).contains(p))
            {
                return Err(LuminarsError::Vision(
                    "expected finite ViTMatte alpha in [0,1]".into(),
                ));
            }
            for y in 0..rows {
                for x in 0..cols {
                    if label(x0 + x, y0 + y) != UNKNOWN {
                        continue;
                    }
                    let i = (y0 + y) * w + x0 + x;
                    let wt = feather(x) * feather(y) / (wx[x0 + x] * wy[y0 + y]);
                    alpha.data[i] += wt * pred[y * edge + x].clamp(0., 1.);
                }
            }
        }
    }
    Ok(alpha)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_unknown_band_is_matted_at_source_scale() {
        let mut mask = MaskBuffer::filled(32, 20, 0.).unwrap();
        for row in mask.data.chunks_mut(32) {
            row[..16].fill(1.);
        }
        let mut img = LinearImage::new(65, 43).unwrap();
        img.pixels.fill([1., 0., 0., 1.]);
        let mut calls = 0;
        let alpha = refine(&img, &mask, 16, |input| {
            calls += 1;
            assert_eq!(input.len(), 1024);
            assert!((input[0] - 1.).abs() < 1e-5 && input[256] == -1.);
            assert!(input[768..].contains(&UNKNOWN));
            Ok(vec![0.36; 256])
        })
        .unwrap();
        assert!(calls > 1 && calls < starts(65, 16).len() * starts(43, 16).len());
        for row in alpha.data.chunks(65) {
            assert_eq!(row[10], 1.);
            assert_eq!(row[52], 0.);
            assert!((row[32] - 0.36).abs() < 1e-5);
        }
        assert!(refine(&img, &mask, 16, |_| Ok(vec![f32::NAN; 256])).is_err());
        assert!(refine(&img, &mask, 16, |_| Ok(vec![])).is_err());
        mask.data.fill(0.);
        assert!(refine(&img, &mask, 16, |_| panic!("empty matte must not run")).is_ok());
    }
}
