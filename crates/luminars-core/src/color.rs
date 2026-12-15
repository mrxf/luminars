//! Color space conversions and physically-grounded color primitives.
//!
//! All pixel math inside Luminars operates in **Linear Rec.709 / sRGB** (`f32`)
//! rather than gamma-encoded sRGB, preventing hue shifts on exposure adjustments
//! and haloing during spatial filtering.

/// Convert a gamma-encoded sRGB channel `[0.0, 1.0]` to linear light `[0.0, 1.0]`.
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Convert a linear light channel `[0.0, 1.0]` to gamma-encoded sRGB `[0.0, 1.0]`.
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Convert linear Rec.709 RGB to relative luminance `Y`.
#[inline]
pub fn linear_luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

/// Convert linear Rec.709 RGB to CIE XYZ (D65 reference white).
#[inline]
pub fn linear_rgb_to_xyz(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb;
    [
        0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b,
        0.212_672_9 * r + 0.715_152_2 * g + 0.072_175_0 * b,
        0.019_333_9 * r + 0.119_192_0 * g + 0.950_304_1 * b,
    ]
}

/// Convert CIE XYZ (D65) to CIE L*a*b* (`L*` in `[0, 100]`, `a*`/`b*` roughly `[-128, 127]`).
#[inline]
pub fn xyz_to_lab(xyz: [f32; 3]) -> [f32; 3] {
    // D65 reference white point
    const XN: f32 = 0.950_47;
    const YN: f32 = 1.000_00;
    const ZN: f32 = 1.088_83;

    #[inline]
    fn f(t: f32) -> f32 {
        const EPSILON: f32 = 216.0 / 24389.0; // (6/29)^3
        const KAPPA: f32 = 24389.0 / 27.0;
        if t > EPSILON {
            t.cbrt()
        } else {
            (KAPPA * t + 16.0) / 116.0
        }
    }

    let fx = f((xyz[0] / XN).max(0.0));
    let fy = f((xyz[1] / YN).max(0.0));
    let fz = f((xyz[2] / ZN).max(0.0));

    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Direct conversion from linear Rec.709 RGB to CIE L*a*b*.
#[inline]
pub fn linear_rgb_to_lab(rgb: [f32; 3]) -> [f32; 3] {
    xyz_to_lab(linear_rgb_to_xyz(rgb))
}

/// Convert CIE L*a*b* (`L*` in `[0, 100]`, `a*`/`b*` roughly `[-128, 127]`) to CIE XYZ (D65).
#[inline]
pub fn lab_to_xyz(lab: [f32; 3]) -> [f32; 3] {
    const XN: f32 = 0.950_47;
    const YN: f32 = 1.000_00;
    const ZN: f32 = 1.088_83;
    const DELTA: f32 = 6.0 / 29.0;
    const DELTA2_3: f32 = 3.0 * DELTA * DELTA;

    #[inline]
    fn f_inv(t: f32) -> f32 {
        if t > DELTA {
            t * t * t
        } else {
            DELTA2_3 * (t - 4.0 / 29.0)
        }
    }

    let fy = (lab[0] + 16.0) / 116.0;
    let fx = fy + lab[1] / 500.0;
    let fz = fy - lab[2] / 200.0;

    [XN * f_inv(fx), YN * f_inv(fy), ZN * f_inv(fz)]
}

/// Convert CIE XYZ (D65) back to linear Rec.709 RGB (clamped non-negative).
#[inline]
pub fn xyz_to_linear_rgb(xyz: [f32; 3]) -> [f32; 3] {
    let [x, y, z] = xyz;
    [
        (3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z).max(0.0),
        (-0.969_266_0 * x + 1.876_010_8 * y + 0.041_556_0 * z).max(0.0),
        (0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z).max(0.0),
    ]
}

/// Direct conversion from CIE L*a*b* back to linear Rec.709 RGB.
#[inline]
pub fn lab_to_linear_rgb(lab: [f32; 3]) -> [f32; 3] {
    xyz_to_linear_rgb(lab_to_xyz(lab))
}

/// Convert gamma-encoded RGB `[0, 1]` to HSL (`H` in `[0, 360)`, `S` in `[0, 1]`, `L` in `[0, 1]`).
#[inline]
pub fn rgb_to_hsl(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb;
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let l = 0.5 * (max + min);

    if delta <= 1e-6 {
        return [0.0, 0.0, l];
    }

    let s = delta / (1.0 - (2.0 * l - 1.0).abs()).max(1e-6);
    let mut h = if (max - r).abs() <= 1e-6 {
        60.0 * (((g - b) / delta) % 6.0)
    } else if (max - g).abs() <= 1e-6 {
        60.0 * ((b - r) / delta + 2.0)
    } else {
        60.0 * ((r - g) / delta + 4.0)
    };
    if h < 0.0 {
        h += 360.0;
    }

    [h, s.clamp(0.0, 1.0), l.clamp(0.0, 1.0)]
}

/// Convert HSL (`H` in `[0, 360)`, `S` in `[0, 1]`, `L` in `[0, 1]`) back to RGB `[0, 1]`.
#[inline]
pub fn hsl_to_rgb(hsl: [f32; 3]) -> [f32; 3] {
    let h = hsl[0].rem_euclid(360.0);
    let s = hsl[1].clamp(0.0, 1.0);
    let l = hsl[2].clamp(0.0, 1.0);

    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = l - 0.5 * c;

    let (r1, g1, b1) = match h {
        h if h < 60.0 => (c, x, 0.0),
        h if h < 120.0 => (x, c, 0.0),
        h if h < 180.0 => (0.0, c, x),
        h if h < 240.0 => (0.0, x, c),
        h if h < 300.0 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };

    [
        (r1 + m).clamp(0.0, 1.0),
        (g1 + m).clamp(0.0, 1.0),
        (b1 + m).clamp(0.0, 1.0),
    ]
}

/// Compute normalized linear RGB channel multipliers for relative temperature (`temp_offset` in
/// `[-2000, +2000]` Kelvin-like shift) and green-magenta `tint` (`[-1.0, 1.0]`).
///
/// Luminance is preserved so white-balance adjustments do not unintentionally darken/brighten skin.
#[inline]
pub fn white_balance_gains(temp_offset: f32, tint: f32) -> [f32; 3] {
    // Normalize temp_offset (~1000K shift -> ~0.25 perceptual shift)
    let t = (temp_offset / 4000.0).clamp(-0.6, 0.6);
    let m = (tint * 0.25).clamp(-0.35, 0.35);

    let r = (1.0 + t + 0.5 * m).max(0.2);
    let g = (1.0 - m).max(0.2);
    let b = (1.0 - t + 0.5 * m).max(0.2);

    // Normalize by Rec.709 luminance so neutral white stays at Y=1.0
    let y = linear_luma([r, g, b]).max(1e-5);
    [r / y, g / y, b / y]
}

/// Convert linear Rec.709 RGB to Björn Ottosson's **OkLab** perceptual color space
/// (`L` in `[0, 1]`, `a`/`b` roughly `[-0.4, 0.4]`).
///
/// OkLab avoids CIE Lab's blue-to-purple hue curvature, making it ideal for 3D optimal
/// transport color matching and filmic gamut blending.
#[inline]
pub fn linear_rgb_to_oklab(rgb: [f32; 3]) -> [f32; 3] {
    let r = rgb[0].max(0.0);
    let g = rgb[1].max(0.0);
    let b = rgb[2].max(0.0);

    let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();

    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

/// Convert **OkLab** back to linear Rec.709 RGB (clamped to `[0, +inf)`).
#[inline]
pub fn oklab_to_linear_rgb(lab: [f32; 3]) -> [f32; 3] {
    let l_ = (lab[0] + 0.396_337_78 * lab[1] + 0.215_803_76 * lab[2]).max(0.0);
    let m_ = (lab[0] - 0.105_561_346 * lab[1] - 0.063_854_17 * lab[2]).max(0.0);
    let s_ = (lab[0] - 0.089_484_18 * lab[1] - 1.291_485_5 * lab[2]).max(0.0);

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    [
        (4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s).max(0.0),
        (-1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s).max(0.0),
        (-0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s).max(0.0),
    ]
}

#[inline]
pub fn srgb_to_oklab(srgb: [f32; 3]) -> [f32; 3] {
    linear_rgb_to_oklab([
        srgb_to_linear(srgb[0]),
        srgb_to_linear(srgb[1]),
        srgb_to_linear(srgb[2]),
    ])
}

#[inline]
pub fn oklab_to_srgb(lab: [f32; 3]) -> [f32; 3] {
    let lin = oklab_to_linear_rgb(lab);
    [
        linear_to_srgb(lin[0]),
        linear_to_srgb(lin[1]),
        linear_to_srgb(lin[2]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_roundtrip() {
        for i in 0..=255 {
            let v = i as f32 / 255.0;
            let back = linear_to_srgb(srgb_to_linear(v));
            assert!((v - back).abs() < 1e-5, "failed at {v}: got {back}");
        }
    }

    #[test]
    fn white_maps_to_lab_100_0_0() {
        let lab = linear_rgb_to_lab([1.0, 1.0, 1.0]);
        assert!((lab[0] - 100.0).abs() < 0.05);
        assert!(lab[1].abs() < 0.05);
        assert!(lab[2].abs() < 0.05);
    }

    #[test]
    fn lab_linear_rgb_roundtrip() {
        for rgb in [
            [0.36, 0.19, 0.12],
            [0.05, 0.08, 0.22],
            [0.85, 0.72, 0.65],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        ] {
            let lab = linear_rgb_to_lab(rgb);
            let back = lab_to_linear_rgb(lab);
            for i in 0..3 {
                assert!(
                    (rgb[i] - back[i]).abs() < 1e-3,
                    "Lab roundtrip mismatch for {rgb:?}: got {back:?}"
                );
            }
        }
    }

    #[test]
    fn oklab_roundtrip() {
        let samples = [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.72, 0.48, 0.34],
            [0.12, 0.45, 0.68],
            [0.85, 0.20, 0.30],
        ];
        for s in samples {
            let back = oklab_to_srgb(srgb_to_oklab(s));
            for c in 0..3 {
                assert!(
                    (s[c] - back[c]).abs() < 1e-4,
                    "oklab roundtrip failed for {s:?}: got {back:?}"
                );
            }
        }
    }

    #[test]
    fn hsl_roundtrip() {
        let rgb = [0.78, 0.54, 0.42];
        let back = hsl_to_rgb(rgb_to_hsl(rgb));
        for i in 0..3 {
            assert!((rgb[i] - back[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn white_balance_preserves_luma() {
        let gains = white_balance_gains(-400.0, 0.2);
        assert!((linear_luma(gains) - 1.0).abs() < 1e-5);
    }
}
