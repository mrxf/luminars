//! Conservative fallback for a single, roughly upright dark-haired portrait.
//! Do not infer hair from darkness alone: anchor the crown to a skin component,
//! reject unbounded backgrounds and restrict the result to connected, textured hair.
use crate::box_filter;
use luminars_core::color::linear_to_srgb;
use luminars_core::{LinearImage, MaskBuffer};

fn ramp(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn largest_component(mut active: Vec<bool>, w: usize) -> Vec<usize> {
    let mut best = Vec::new();
    let mut component = Vec::new();
    for i in 0..active.len() {
        if !active[i] {
            continue;
        }
        component.clear();
        component.push(i);
        active[i] = false;
        let mut cursor = 0;
        while cursor < component.len() {
            let j = component[cursor];
            cursor += 1;
            let x = j % w;
            for k in [
                j.saturating_sub(w),
                j + w,
                j - usize::from(x > 0),
                j + usize::from(x + 1 < w),
            ] {
                if k < active.len() && active[k] {
                    active[k] = false;
                    component.push(k);
                }
            }
        }
        if component.len() > best.len() {
            std::mem::swap(&mut best, &mut component);
        }
    }
    best
}

pub(crate) fn estimate_dark_hair(img: &LinearImage, skin: &MaskBuffer) -> Option<MaskBuffer> {
    let (w, h) = (img.width as usize, img.height as usize);
    let face = largest_component(skin.data.iter().map(|&p| p > 0.24).collect(), w);
    if face.len() < (w * h / 40).max(96) {
        return None;
    }
    let mut xs: Vec<_> = face.iter().map(|i| i % w).collect();
    let mut ys: Vec<_> = face.iter().map(|i| i / w).collect();
    xs.sort_unstable();
    ys.sort_unstable();
    let left = xs[xs.len() / 30] as f32;
    let right = xs[xs.len() * 29 / 30] as f32;
    let top = ys[ys.len() / 60] as f32;
    let cx = (left + right) * 0.5;
    let width = (right - left) * 1.12;
    let aspect = (ys[ys.len() * 9 / 10] as f32 - top) / width;
    if width < 12. || !(0.55..2.1).contains(&aspect) || top < 0.06 * width {
        return None;
    }

    let mut dark = vec![0.; w * h];
    let mut limit = vec![0.; w * h];
    let mut luma = vec![0.; w * h];
    for (i, px) in img.pixels.iter().enumerate() {
        let dx = ((i % w) as f32 - cx).abs() / width;
        let dy = ((i / w) as f32 - top) / width;
        let temple = ramp(0.37, 0.50, dx);
        // Stop above the brow centrally. At the sides, allow connected long hair
        // to extend down past the ears toward the jaw/neck.
        let support = (1. - ramp(0.65, 0.82, dx))
            * ramp(-0.82, -0.59, dy)
            * (1. - ramp(0.14, 0.23, dy - 1.05 * temple));
        if support <= 0. {
            continue;
        }
        let [r, g, b, _] = px.map(linear_to_srgb);
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let spread = r.max(g).max(b) - r.min(g).min(b);
        let protect = (1. - ramp(0.04, 0.28, skin.data[i]))
            * (1. - ramp(0.055, 0.145, spread))
            * px[3].clamp(0., 1.);
        limit[i] = support * protect;
        dark[i] = limit[i] * (1. - ramp(0.26, 0.49, y));
        luma[i] = y;
    }
    // Below mid-ear level, require local strand-like texture so flat dark
    // clothing or shadows near the lower frame are not pulled into the mask.
    let mut grad = vec![0.; w * h];
    for y in 1..h {
        for x in 1..w {
            let i = y * w + x;
            grad[i] = (luma[i] - luma[i - 1]).abs() + (luma[i] - luma[i - w]).abs();
        }
    }
    let radius = ((width * 0.025).round() as usize).clamp(2, 10);
    let tex_map = box_filter(&grad, w, h, radius);
    for i in 0..dark.len() {
        let dy = ((i / w) as f32 - top) / width;
        if dy > 0.52 {
            let lower = ramp(0.52, 0.72, dy);
            let tex_gate = ramp(0.012, 0.032, tex_map[i]);
            let factor = 1. - lower * (1. - tex_gate);
            limit[i] *= factor;
            dark[i] *= factor;
        }
    }
    let density = box_filter(&dark, w, h, radius);
    let mut alpha = MaskBuffer::filled(img.width, img.height, 0.).ok()?;
    for i in 0..dark.len() {
        let dy = ((i / w) as f32 - top) / width;
        // Recover narrow and clustered gray strands surrounded by dark hair,
        // using a slightly more permissive density threshold across the crown.
        let (lo, hi) = if dy < 0.08 { (0.36, 0.68) } else { (0.45, 0.76) };
        dark[i] = dark[i].max(limit[i] * ramp(lo, hi, density[i]));
    }
    let hair = largest_component(dark.iter().map(|&v| v > 0.18).collect(), w);
    let area = width * width;
    if (hair.len() as f32) < 0.045 * area || hair.len() as f32 > 1.45 * area {
        return None;
    }
    let mut crown = 0;
    let mut textured = 0;
    let mut boundary = 0;
    for &i in &hair {
        let dx = ((i % w) as f32 - cx).abs() / width;
        let dy = ((i / w) as f32 - top) / width;
        if dx < 0.35 && dy < 0.03 && dy > -0.54 {
            crown += 1;
        }
        if dx > 0.72 || i % w == 0 || i % w == w - 1 {
            boundary += 1;
        }
        if density[i] > 0.60
            && i > w
            && i % w != 0
            && (luma[i] - luma[i - 1]).abs() + (luma[i] - luma[i - w]).abs() > 0.018
        {
            textured += 1;
        }
        alpha.data[i] = dark[i] * ramp(0.08, 0.42, density[i]);
    }
    if (crown as f32) < 0.03 * area || textured * 26 < hair.len() || boundary * 10 > hair.len() {
        return None;
    }
    Some(alpha)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn needs_skin_and_crown_texture_and_excludes_brows() {
        let mut img = LinearImage::new(128, 160).unwrap();
        img.pixels.fill([0.6, 0.6, 0.6, 1.]);
        let mut skin = MaskBuffer::filled(128, 160, 0.).unwrap();
        for y in 50..130 {
            for x in 32..96 {
                skin.data[y * 128 + x] = 1.;
            }
        }
        for i in 0..img.pixels.len() {
            if (26..102).contains(&(i % 128)) && (18..50).contains(&(i / 128)) {
                img.pixels[i] = [0.02, 0.02, 0.02, 1.];
            }
        }
        assert!(estimate_dark_hair(&img, &skin).is_none());
        for y in 18..50 {
            for x in (26..102).step_by(2) {
                img.pixels[y * 128 + x] = [0.01, 0.01, 0.01, 1.];
            }
            img.pixels[y * 128 + 64] = [0.5, 0.5, 0.5, 1.];
        }
        img.pixels[74 * 128 + 55] = [0.01, 0.01, 0.01, 1.];
        let mask = estimate_dark_hair(&img, &skin).unwrap();
        assert!(mask.data[35 * 128 + 64] > 0.95);
        assert!(mask.data[50 * 128..].iter().all(|&a| a == 0.));
        skin.data.fill(0.);
        assert!(estimate_dark_hair(&img, &skin).is_none());
    }
}
