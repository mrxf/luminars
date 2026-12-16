//! Pure-Rust camera RAW decoding (`rawler`) directly into linear-light [`LinearImage`].
//!
//! Enabled via `--features raw`. Supports Sony (`.arw`), Canon (`.cr2`/`.cr3`), Nikon (`.nef`),
//! Fujifilm (`.raf`, including X-Trans), Olympus (`.orf`), Panasonic (`.rw2`), Leica/Adobe (`.dng`),
//! Pentax (`.pef`), Samsung (`.srw`), Hasselblad (`.3fr`), and Phase One (`.iiq`).
//!
//! Crucially, Luminars runs `rawler::imgop::develop::RawDevelop` **without** `ProcessingStep::SRgb`,
//! feeding sensor-demosaiced, white-balanced, Bradford-calibrated **linear Rec.709 `f32`** values
//! directly into [`LinearImage`] with zero gamma-quantization roundtrip.

use crate::error::{LuminarsError, Result};
use crate::image_buf::LinearImage;
#[cfg(feature = "raw")]
use rayon::prelude::*;
use std::path::Path;

/// Case-insensitive file extensions recognized as camera RAW formats.
pub const RAW_EXTENSIONS: &[&str] = &[
    "arw", "srf", "sr2", // Sony
    "cr2", "cr3", "crw", // Canon
    "nef", "nrw",        // Nikon
    "dng",               // Adobe / Leica / Apple ProRAW
    "raf",               // Fujifilm (Bayer & X-Trans)
    "orf",               // Olympus / OM System
    "rw2",               // Panasonic
    "pef", "ptx",        // Pentax
    "srw",               // Samsung
    "3fr", "fff",        // Hasselblad
    "iiq",               // Phase One
    "mrw", "x3f", "erf", "mef", "mos", "kdc", "dcr", "rwl",
];

/// Returns `true` if `path` has a recognized camera RAW file extension.
pub fn is_raw_path(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .map(|ext| {
            let lower = ext.to_ascii_lowercase();
            RAW_EXTENSIONS.iter().any(|&r| r == lower)
        })
        .unwrap_or(false)
}

/// Whether this binary was compiled with `--features raw`.
pub const fn is_raw_enabled() -> bool {
    cfg!(feature = "raw")
}

/// Decode a camera RAW file directly into a calibrated Rec.709 `f32` [`LinearImage`],
/// applying DNG `OpcodeList2` (`GainMap` lens shading), post-demosaic sensor chroma/shadow denoise,
/// `BaselineExposure`, and RAW base tone curve.
#[cfg(feature = "raw")]
pub fn decode_raw_linear(path: &Path) -> Result<LinearImage> {
    let loaded = load_raw_image(path)?;
    let mut linear = develop_raw_with_gain_maps(loaded.raw_image, &loaded.meta.gain_maps)?;
    denoise_and_tone_map_raw(&mut linear, &loaded.meta);
    Ok(linear)
}

/// Fast RAW preview decoder for thumbnails and face-detection proxies (`max_long_edge` px).
///
/// For standard 3-plane RGB Bayer sensors whose half-resolution dimensions still exceed
/// `max_long_edge`, uses 2x2 Bayer superpixel debayering (1/4 pixel count, zero PPG gradient
/// overhead) before white balance & Bradford D65 color calibration, then applies the exact
/// same DNG photometric calibration (`GainMap`, `BaselineExposure`, base tone curve) and downscales.
#[cfg(feature = "raw")]
pub fn decode_raw_preview_linear(path: &Path, max_long_edge: u32) -> Result<LinearImage> {
    use rawler::imgop::{
        Dim2, Point, Rect,
        develop::{Intermediate, ProcessingStep, RawDevelop},
        sensor::{Demosaic, SensorType, bayer::superpixel::Superpixel3Channel},
    };
    use rawler::pixarray::PixF32;
    use rawler::rawimage::{RawImageData, RawPhotometricInterpretation};

    let loaded = load_raw_image(path)?;
    let mut raw_image = loaded.raw_image;
    let meta = loaded.meta;

    if raw_image.cpp == 1
        && raw_image.fuji_rotation_width.is_none()
        && let RawPhotometricInterpretation::Cfa(config) = raw_image.photometric.clone()
        && config.cfa.is_rgb()
        && config.sensor == SensorType::Bayer
        && config.colors.plane_count() == 3
    {
        let full_rect = Rect::new(Point::default(), Dim2::new(raw_image.width, raw_image.height));
        let roi = raw_image.active_area.unwrap_or(full_rect);
        if (roi.width().max(roi.height()) / 2) >= max_long_edge as usize
            && raw_image.apply_scaling().is_ok()
        {
            apply_dng_gain_maps(&mut raw_image, &meta.gain_maps);
            let pixels = PixF32::new_with(
                raw_image.data.as_f32().into_owned(),
                raw_image.width,
                raw_image.height,
            );
            let mut rgb =
                Superpixel3Channel::new().demosaic(&pixels, &config.cfa, &config.colors, roi);
            drop(pixels);

            if let Some(mut crop) = raw_image.crop_area {
                if let Some(ref active) = raw_image.active_area {
                    crop = crop.adapt(active);
                }
                crop.scale(0.5);
                if crop.d.w > 0
                    && crop.d.h > 0
                    && crop.x() + crop.width() <= rgb.dim().w
                    && crop.y() + crop.height() <= rgb.dim().h
                    && crop.d != rgb.dim()
                {
                    rgb = rgb.crop(crop);
                }
            }

            let super_w = rgb.dim().w;
            let super_h = rgb.dim().h;
            let orientation = raw_image.orientation;
            raw_image.width = super_w;
            raw_image.height = super_h;
            raw_image.cpp = 3;
            raw_image.photometric = RawPhotometricInterpretation::LinearRaw;
            raw_image.active_area = None;
            raw_image.crop_area = None;
            raw_image.data = RawImageData::Float(rgb.flatten());

            let developer = RawDevelop::new_with(&[
                ProcessingStep::WhiteBalance,
                ProcessingStep::Calibrate,
            ]);
            if let Ok(Intermediate::ThreeColor(calibrated)) =
                developer.develop_intermediate(&raw_image)
            {
                let dim = calibrated.dim();
                let linear_pixels: Vec<[f32; 4]> = calibrated
                    .into_inner()
                    .into_par_iter()
                    .map(|[r, g, b]| [r.max(0.0), g.max(0.0), b.max(0.0), 1.0])
                    .collect();
                let linear = LinearImage::from_pixels(dim.w as u32, dim.h as u32, linear_pixels)?;
                let mut oriented = apply_orientation(linear, orientation)?;
                denoise_and_tone_map_raw(&mut oriented, &meta);
                return oriented.downscale_to_max_edge(max_long_edge);
            }
        }
    }

    let mut full = develop_raw_with_gain_maps(raw_image, &meta.gain_maps)?;
    denoise_and_tone_map_raw(&mut full, &meta);
    full.downscale_to_max_edge(max_long_edge)
}

#[cfg(feature = "raw")]
#[derive(Debug, Clone)]
struct DngGainMap {
    top: usize,
    left: usize,
    bottom: usize,
    right: usize,
    plane: usize,
    planes: usize,
    row_pitch: usize,
    col_pitch: usize,
    map_points_v: usize,
    map_points_h: usize,
    map_spacing_v: f64,
    map_spacing_h: f64,
    map_origin_v: f64,
    map_origin_h: f64,
    map_planes: usize,
    gains: Vec<f32>,
}

#[cfg(feature = "raw")]
#[derive(Debug, Clone, Default)]
struct DngPhotometricMeta {
    baseline_exposure_ev: f32,
    profile_tone_lut: Option<Box<[f32; 1025]>>,
    gain_maps: Vec<DngGainMap>,
}

#[cfg(feature = "raw")]
struct LoadedRawImage {
    raw_image: rawler::RawImage,
    meta: DngPhotometricMeta,
}

#[cfg(feature = "raw")]
fn load_raw_image(path: &Path) -> Result<LoadedRawImage> {
    use rawler::decoders::{RawDecodeParams, WellKnownIFD};
    use rawler::rawsource::RawSource;
    use rawler::tags::DngTag;

    let source = RawSource::new(path).map_err(|e| {
        LuminarsError::RawDecode(format!("failed to open RAW {}: {e}", path.display()))
    })?;
    let decoder = rawler::get_decoder(&source).map_err(|e| {
        LuminarsError::RawDecode(format!("unsupported RAW format {}: {e}", path.display()))
    })?;
    let mut raw_image = decoder
        .raw_image(&source, &RawDecodeParams::default(), false)
        .map_err(|e| {
            LuminarsError::RawDecode(format!("failed to decode RAW {}: {e}", path.display()))
        })?;

    // Some Sony ARW / SubIFD RAWs leave `raw_image.orientation` as Normal/Unknown even when
    // TIFF IFD0 carries EXIF Orientation (tag 0x0112, e.g. 6 = Rotate90, 8 = Rotate270).
    if matches!(
        raw_image.orientation,
        rawler::Orientation::Normal | rawler::Orientation::Unknown
    ) && let Some(ifd0_orient) = read_tiff_ifd0_orientation(path)
    {
        raw_image.orientation = ifd0_orient;
    }

    let mut meta = DngPhotometricMeta::default();
    if let Ok(Some(root_tags)) = decoder.ifd(WellKnownIFD::VirtualDngRootTags) {
        let base_ev = root_tags
            .get_entry(DngTag::BaselineExposure)
            .and_then(entry_first_f32)
            .unwrap_or(0.0);
        let offset_ev = root_tags
            .get_entry(DngTag::BaselineExposureOffset)
            .and_then(entry_first_f32)
            .unwrap_or(0.0);
        if base_ev.is_finite() {
            meta.baseline_exposure_ev += base_ev;
        }
        if offset_ev.is_finite() {
            meta.baseline_exposure_ev += offset_ev;
        }
        if let Some(curve_entry) = root_tags.get_entry(DngTag::ProfileToneCurve) {
            meta.profile_tone_lut = parse_profile_tone_curve_lut(curve_entry);
        }
    }
    if let Ok(Some(raw_tags)) = decoder.ifd(WellKnownIFD::VirtualDngRawTags)
        && let Some(op2) = raw_tags.get_entry(DngTag::OpcodeList2)
    {
        meta.gain_maps = parse_opcode_list_gain_maps(op2);
    }

    Ok(LoadedRawImage { raw_image, meta })
}

#[cfg(feature = "raw")]
fn entry_first_f32(entry: &rawler::formats::tiff::Entry) -> Option<f32> {
    use rawler::formats::tiff::Value;
    let val = match &entry.value {
        Value::Float(v) => *v.first()?,
        Value::Double(v) => *v.first()? as f32,
        Value::Rational(v) => {
            let r = v.first()?;
            if r.d == 0 {
                return None;
            }
            r.n as f32 / r.d as f32
        }
        Value::SRational(v) => {
            let r = v.first()?;
            if r.d == 0 {
                return None;
            }
            r.n as f32 / r.d as f32
        }
        Value::Short(v) => *v.first()? as f32,
        Value::SShort(v) => *v.first()? as f32,
        Value::Long(v) => *v.first()? as f32,
        Value::SLong(v) => *v.first()? as f32,
        _ => return None,
    };
    val.is_finite().then_some(val)
}

#[cfg(feature = "raw")]
fn parse_profile_tone_curve_lut(entry: &rawler::formats::tiff::Entry) -> Option<Box<[f32; 1025]>> {
    use rawler::formats::tiff::Value;
    let raw_floats: Vec<f32> = match &entry.value {
        Value::Float(v) => v.clone(),
        Value::Double(v) => v.iter().map(|&x| x as f32).collect(),
        Value::Rational(v) => v
            .iter()
            .filter(|r| r.d != 0)
            .map(|r| r.n as f32 / r.d as f32)
            .collect(),
        _ => return None,
    };
    if raw_floats.len() < 4 || raw_floats.len() % 2 != 0 {
        return None;
    }
    let mut knots: Vec<[f32; 2]> = Vec::with_capacity(raw_floats.len() / 2);
    for pair in raw_floats.chunks_exact(2) {
        if !pair[0].is_finite() || !pair[1].is_finite() {
            return None;
        }
        knots.push([pair[0].clamp(0.0, 1.0), pair[1].clamp(0.0, 1.0)]);
    }
    knots.sort_by(|a, b| a[0].total_cmp(&b[0]));

    let mut lut = Box::new([0.0f32; 1025]);
    let mut seg = 0usize;
    for i in 0..=1024 {
        let x = i as f32 / 1024.0;
        while seg + 1 < knots.len() && knots[seg + 1][0] < x {
            seg += 1;
        }
        let y = if x <= knots[0][0] {
            knots[0][1]
        } else if seg + 1 >= knots.len() {
            knots[knots.len() - 1][1]
        } else {
            let [x0, y0] = knots[seg];
            let [x1, y1] = knots[seg + 1];
            let dx = x1 - x0;
            if dx <= 1e-6 {
                y1
            } else {
                y0 + (y1 - y0) * ((x - x0) / dx).clamp(0.0, 1.0)
            }
        };
        lut[i] = y.clamp(0.0, 1.0);
    }
    Some(lut)
}

/// Parse Adobe DNG 1.4+ big-endian `OpcodeList2` for `GainMap` opcodes (`opcode_id == 9`).
#[cfg(feature = "raw")]
fn parse_opcode_list_gain_maps(entry: &rawler::formats::tiff::Entry) -> Vec<DngGainMap> {
    use rawler::formats::tiff::Value;
    let bytes = match &entry.value {
        Value::Undefined(b) | Value::Byte(b) => b.as_slice(),
        _ => return Vec::new(),
    };
    parse_opcode_list_gain_maps_bytes(bytes)
}

#[cfg(feature = "raw")]
fn parse_opcode_list_gain_maps_bytes(bytes: &[u8]) -> Vec<DngGainMap> {
    let read_u32 = |buf: &[u8], off: usize| -> Option<u32> {
        Some(u32::from_be_bytes(buf.get(off..off + 4)?.try_into().ok()?))
    };
    let read_f64 = |buf: &[u8], off: usize| -> Option<f64> {
        let v = f64::from_be_bytes(buf.get(off..off + 8)?.try_into().ok()?);
        v.is_finite().then_some(v)
    };

    let Some(count) = read_u32(bytes, 0) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut cursor = 4usize;

    for _ in 0..count.min(64) {
        let Some(opcode_id) = read_u32(bytes, cursor) else {
            break;
        };
        let Some(_version) = read_u32(bytes, cursor + 4) else {
            break;
        };
        let Some(_flags) = read_u32(bytes, cursor + 8) else {
            break;
        };
        let Some(param_len) = read_u32(bytes, cursor + 12) else {
            break;
        };
        let Some(param_start) = cursor.checked_add(16) else {
            break;
        };
        let Some(next_cursor) = param_start.checked_add(param_len as usize) else {
            break;
        };
        let Some(params) = bytes.get(param_start..next_cursor) else {
            break;
        };
        cursor = next_cursor;

        if opcode_id != 9 || params.len() < 76 {
            continue;
        }
        let Some(top) = read_u32(params, 0) else { continue };
        let Some(left) = read_u32(params, 4) else { continue };
        let Some(bottom) = read_u32(params, 8) else { continue };
        let Some(right) = read_u32(params, 12) else { continue };
        let Some(plane) = read_u32(params, 16) else { continue };
        let Some(planes) = read_u32(params, 20) else { continue };
        let Some(row_pitch) = read_u32(params, 24) else { continue };
        let Some(col_pitch) = read_u32(params, 28) else { continue };
        let Some(map_points_v) = read_u32(params, 32) else { continue };
        let Some(map_points_h) = read_u32(params, 36) else { continue };
        let Some(map_spacing_v) = read_f64(params, 40) else { continue };
        let Some(map_spacing_h) = read_f64(params, 48) else { continue };
        let Some(map_origin_v) = read_f64(params, 56) else { continue };
        let Some(map_origin_h) = read_f64(params, 64) else { continue };
        let Some(map_planes) = read_u32(params, 72) else { continue };

        if row_pitch == 0
            || col_pitch == 0
            || planes == 0
            || map_points_v == 0
            || map_points_h == 0
            || map_planes == 0
            || bottom <= top
            || right <= left
            || map_spacing_v <= 1e-9
            || map_spacing_h <= 1e-9
        {
            continue;
        }

        let Some(total_floats) = (map_points_v as usize)
            .checked_mul(map_points_h as usize)
            .and_then(|n| n.checked_mul(map_planes as usize))
        else {
            continue;
        };
        let Some(byte_len) = total_floats.checked_mul(4) else {
            continue;
        };
        let Some(gain_bytes) = params.get(76..76 + byte_len) else {
            continue;
        };
        let mut gains = Vec::with_capacity(total_floats);
        for chunk in gain_bytes.chunks_exact(4) {
            let g = f32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            gains.push(if g.is_finite() { g.clamp(0.25, 8.0) } else { 1.0 });
        }

        out.push(DngGainMap {
            top: top as usize,
            left: left as usize,
            bottom: bottom as usize,
            right: right as usize,
            plane: plane as usize,
            planes: planes as usize,
            row_pitch: row_pitch as usize,
            col_pitch: col_pitch as usize,
            map_points_v: map_points_v as usize,
            map_points_h: map_points_h as usize,
            map_spacing_v,
            map_spacing_h,
            map_origin_v,
            map_origin_h,
            map_planes: map_planes as usize,
            gains,
        });
    }

    out
}

#[cfg(feature = "raw")]
impl DngGainMap {
    #[inline]
    fn sample(&self, v_rel: f64, h_rel: f64, map_plane: usize) -> f32 {
        let mp = map_plane.min(self.map_planes - 1);
        let gv = if self.map_points_v <= 1 {
            0.0f32
        } else {
            (((v_rel - self.map_origin_v) / self.map_spacing_v) as f32)
                .clamp(0.0, (self.map_points_v - 1) as f32)
        };
        let gh = if self.map_points_h <= 1 {
            0.0f32
        } else {
            (((h_rel - self.map_origin_h) / self.map_spacing_h) as f32)
                .clamp(0.0, (self.map_points_h - 1) as f32)
        };

        let r0 = (gv.floor() as usize).min(self.map_points_v - 1);
        let c0 = (gh.floor() as usize).min(self.map_points_h - 1);
        let r1 = (r0 + 1).min(self.map_points_v - 1);
        let c1 = (c0 + 1).min(self.map_points_h - 1);
        let fr = gv - r0 as f32;
        let fc = gh - c0 as f32;

        let stride_row = self.map_points_h * self.map_planes;
        let at = |r: usize, c: usize| self.gains[r * stride_row + c * self.map_planes + mp];
        let top = at(r0, c0) + (at(r0, c1) - at(r0, c0)) * fc;
        let bot = at(r1, c0) + (at(r1, c1) - at(r1, c0)) * fc;
        top + (bot - top) * fr
    }
}

#[cfg(feature = "raw")]
fn apply_dng_gain_maps(raw_image: &mut rawler::RawImage, gain_maps: &[DngGainMap]) {
    use rawler::rawimage::RawImageData;
    if gain_maps.is_empty() || raw_image.width == 0 || raw_image.height == 0 || raw_image.cpp == 0 {
        return;
    }
    let width = raw_image.width;
    let height = raw_image.height;
    let cpp = raw_image.cpp;
    let (act_x0, act_y0, act_w, act_h) = raw_image
        .active_area
        .map(|r| (r.p.x, r.p.y, r.d.w.max(1), r.d.h.max(1)))
        .unwrap_or((0, 0, width, height));

    let RawImageData::Float(ref mut data) = raw_image.data else {
        return;
    };
    if data.len() != width * height * cpp {
        return;
    }

    data.par_chunks_mut(width * cpp)
        .enumerate()
        .for_each(|(y_sensor, row_slice)| {
            for gm in gain_maps {
                let (base_y, base_x, ref_h, ref_w) =
                    if gm.bottom <= act_h && gm.right <= act_w {
                        (act_y0, act_x0, act_h, act_w)
                    } else {
                        (0, 0, height, width)
                    };
                if y_sensor < base_y + gm.top || y_sensor >= (base_y + gm.bottom).min(height) {
                    continue;
                }
                let y_rel = y_sensor - base_y;
                if (y_rel - gm.top) % gm.row_pitch != 0 {
                    continue;
                }
                let v_rel = (y_rel as f64 + 0.5) / (ref_h as f64);
                let x_start = base_x + gm.left;
                let x_end = (base_x + gm.right).min(width);
                let p_end = (gm.plane + gm.planes).min(cpp);

                let mut x_sensor = x_start;
                while x_sensor < x_end {
                    let x_rel = x_sensor - base_x;
                    let h_rel = (x_rel as f64 + 0.5) / (ref_w as f64);
                    for p in gm.plane..p_end {
                        let gain = gm.sample(v_rel, h_rel, p - gm.plane);
                        row_slice[x_sensor * cpp + p] *= gain;
                    }
                    x_sensor += gm.col_pitch;
                }
            }
        });
}

#[cfg(feature = "raw")]
fn develop_raw_with_gain_maps(
    mut raw_image: rawler::RawImage,
    gain_maps: &[DngGainMap],
) -> Result<LinearImage> {
    use rawler::imgop::develop::{ProcessingStep, RawDevelop};

    if !gain_maps.is_empty() && raw_image.apply_scaling().is_ok() {
        apply_dng_gain_maps(&mut raw_image, gain_maps);
        let developer = RawDevelop::new_with(&[
            ProcessingStep::Demosaic,
            ProcessingStep::FujiRotate,
            ProcessingStep::CropActiveArea,
            ProcessingStep::WhiteBalance,
            ProcessingStep::Calibrate,
            ProcessingStep::CropDefault,
        ]);
        return develop_with_developer(&raw_image, &developer);
    }

    develop_raw_image_linear(&raw_image)
}

#[cfg(feature = "raw")]
fn raw_box_filter(src: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || width == 0 || height == 0 {
        return src.to_vec();
    }
    let n = width * height;
    let mut horiz = vec![0.0f32; n];
    let mut out = vec![0.0f32; n];
    let r = radius as isize;
    let w_isize = width as isize;
    let h_isize = height as isize;
    let inv = 1.0 / (2 * radius + 1) as f32;

    horiz
        .par_chunks_mut(width)
        .zip(src.par_chunks(width))
        .for_each(|(out_row, row)| {
            let mut acc = 0.0f32;
            for dx in -r..=r {
                acc += row[dx.clamp(0, w_isize - 1) as usize];
            }
            out_row[0] = acc * inv;
            for x in 1..width {
                let add_i = ((x as isize) + r).clamp(0, w_isize - 1) as usize;
                let sub_i = ((x as isize) - r - 1).clamp(0, w_isize - 1) as usize;
                acc += row[add_i] - row[sub_i];
                out_row[x] = acc * inv;
            }
        });

    let threads = rayon::current_num_threads().max(1);
    let band_rows = height.div_ceil(threads).max(64);
    out.par_chunks_mut(width * band_rows)
        .enumerate()
        .for_each(|(band_idx, out_band)| {
            let y_start = band_idx * band_rows;
            let band_h = out_band.len() / width;
            if band_h == 0 {
                return;
            }
            let mut acc = vec![0.0f32; width];
            let y0 = y_start as isize;
            for dy in -r..=r {
                let idx = (y0 + dy).clamp(0, h_isize - 1) as usize;
                let s_row = &horiz[idx * width..(idx + 1) * width];
                for x in 0..width {
                    acc[x] += s_row[x];
                }
            }
            for x in 0..width {
                out_band[x] = acc[x] * inv;
            }
            for local_y in 1..band_h {
                let y = (y_start + local_y) as isize;
                let add_y = (y + r).clamp(0, h_isize - 1) as usize;
                let sub_y = (y - r - 1).clamp(0, h_isize - 1) as usize;
                let add_row = &horiz[add_y * width..(add_y + 1) * width];
                let sub_row = &horiz[sub_y * width..(sub_y + 1) * width];
                let dst_row = &mut out_band[local_y * width..(local_y + 1) * width];
                for x in 0..width {
                    acc[x] += add_row[x] - sub_row[x];
                    dst_row[x] = acc[x] * inv;
                }
            }
        });

    out
}

/// Separable 3x3 binomial `[1, 2, 1] / 4` filter with an exact frequency-response zero
/// at the Bayer 2x2 CFA Nyquist frequency (`(-1)^x`, `(-1)^y`) and tighter edge spread
/// (`sigma = 0.707 px`) than a 3x3 box filter.
#[cfg(feature = "raw")]
fn raw_binomial_3x3(src: &[f32], width: usize, height: usize) -> Vec<f32> {
    if width < 2 || height < 2 {
        return src.to_vec();
    }
    let n = width * height;
    let mut horiz = vec![0.0f32; n];
    let mut out = vec![0.0f32; n];

    horiz
        .par_chunks_mut(width)
        .zip(src.par_chunks(width))
        .for_each(|(dst, row)| {
            dst[0] = 0.75 * row[0] + 0.25 * row[1];
            for x in 1..width - 1 {
                dst[x] = 0.5 * row[x] + 0.25 * (row[x - 1] + row[x + 1]);
            }
            dst[width - 1] = 0.25 * row[width - 2] + 0.75 * row[width - 1];
        });

    out.par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, dst)| {
            let ym1 = y.saturating_sub(1);
            let yp1 = (y + 1).min(height - 1);
            let r_prev = &horiz[ym1 * width..(ym1 + 1) * width];
            let r_curr = &horiz[y * width..(y + 1) * width];
            let r_next = &horiz[yp1 * width..(yp1 + 1) * width];
            for x in 0..width {
                dst[x] = 0.5 * r_curr[x] + 0.25 * (r_prev[x] + r_next[x]);
            }
        });

    out
}

#[cfg(feature = "raw")]
struct GuidedLinearCoeffs {
    mean_a1: Vec<f32>,
    mean_b1: Vec<f32>,
    mean_a2: Vec<f32>,
    mean_b2: Vec<f32>,
}

#[cfg(feature = "raw")]
fn raw_guided_filter_coeffs_pair(
    guide: &[f32],
    p1: &[f32],
    p2: &[f32],
    width: usize,
    height: usize,
    radius: usize,
    eps: f32,
) -> GuidedLinearCoeffs {
    let n = width * height;
    let mean_i = raw_box_filter(guide, width, height, radius);
    let ii: Vec<f32> = guide.par_iter().map(|&g| g * g).collect();
    let mean_ii = raw_box_filter(&ii, width, height, radius);
    drop(ii);
    let inv_denom: Vec<f32> = mean_ii
        .par_iter()
        .zip(mean_i.par_iter())
        .map(|(&mii, &mi)| 1.0 / ((mii - mi * mi).max(0.0) + eps))
        .collect();
    drop(mean_ii);

    let solve_ab = |p: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let mean_p = raw_box_filter(p, width, height, radius);
        let ip: Vec<f32> = guide.par_iter().zip(p.par_iter()).map(|(&g, &v)| g * v).collect();
        let mean_ip = raw_box_filter(&ip, width, height, radius);
        drop(ip);

        let mut a = vec![0.0f32; n];
        let mut b = vec![0.0f32; n];
        a.par_iter_mut()
            .zip(b.par_iter_mut())
            .enumerate()
            .for_each(|(idx, (ao, bo))| {
                let mi = mean_i[idx];
                let mp = mean_p[idx];
                let av = (mean_ip[idx] - mi * mp) * inv_denom[idx];
                *ao = av;
                *bo = mp - av * mi;
            });
        drop(mean_p);
        drop(mean_ip);

        let mean_a = raw_box_filter(&a, width, height, radius);
        let mean_b = raw_box_filter(&b, width, height, radius);
        (mean_a, mean_b)
    };

    let (mean_a1, mean_b1) = solve_ab(p1);
    let (mean_a2, mean_b2) = solve_ab(p2);
    GuidedLinearCoeffs {
        mean_a1,
        mean_b1,
        mean_a2,
        mean_b2,
    }
}

#[cfg(feature = "raw")]
#[inline]
fn raw_smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(feature = "raw")]
fn compute_dng_exposure_stats(img: &LinearImage, meta: &DngPhotometricMeta) -> (f32, f32) {
    let baseline_gain = 2.0f32.powf(meta.baseline_exposure_ev.clamp(-4.0, 6.0));
    let n = img.pixels.len();
    if n == 0 {
        return (baseline_gain, 0.12);
    }
    let step = (n / 16_384).max(1);
    let sample_cap = n / step + 1;
    let mut lumas = Vec::with_capacity(sample_cap);
    let mut peaks = Vec::with_capacity(sample_cap);

    for idx in (0..n).step_by(step) {
        let px = img.pixels[idx];
        let r = (px[0] * baseline_gain).max(0.0);
        let g = (px[1] * baseline_gain).max(0.0);
        let b = (px[2] * baseline_gain).max(0.0);
        lumas.push(0.2126 * r + 0.7152 * g + 0.0722 * b);
        peaks.push(r.max(g).max(b));
    }

    let (headroom_gain, p50_post) = if lumas.len() >= 16 {
        let mid_idx = lumas.len() / 2;
        let p50 = *lumas.select_nth_unstable_by(mid_idx, f32::total_cmp).1;
        let hi_idx = (peaks.len() * 995 / 1000).min(peaks.len() - 1);
        let p995 = *peaks.select_nth_unstable_by(hi_idx, f32::total_cmp).1;

        // Recover smartphone multi-frame HDR-AE highlight headroom without clipping p99.5 peaks.
        let hg = if p995 < 0.82 && p50 < 0.13 {
            let max_safe = 0.82 / p995.max(0.05);
            let target_mid = 0.125 / p50.max(0.012);
            max_safe.min(target_mid).clamp(1.0, 3.0)
        } else {
            1.0
        };
        (hg, p50 * hg)
    } else {
        (1.0, 0.12)
    };

    (baseline_gain * headroom_gain, p50_post)
}

/// Suppress single-frame Bayer demosaic red/blue worm streaks (`PPGDemosaic` directional artifacts)
/// and high-ISO shadow chroma blotches using scale-invariant Bayer-quad chromaticity
/// (`u_r = (R - E) / (E + eps_e)`, `u_b = (B - E) / (E + eps_e)`) and a Fast Luminance-Guided Filter,
/// eliminating luminance-noise-to-chroma coupling on colored surfaces while preserving 1-pixel edges.
#[cfg(feature = "raw")]
fn denoise_raw_chroma_and_shadows(img: &mut LinearImage, pre_gain: f32) {
    const EPS_E: f32 = 0.0022;

    let w = img.width as usize;
    let h = img.height as usize;
    if w < 8 || h < 8 {
        if (pre_gain - 1.0).abs() > 1e-6 {
            img.pixels.par_iter_mut().for_each(|px| {
                px[0] = (px[0] * pre_gain).max(0.0);
                px[1] = (px[1] * pre_gain).max(0.0);
                px[2] = (px[2] * pre_gain).max(0.0);
            });
        }
        return;
    }
    let n = w * h;

    // 1. Perceptual Anscombe `sqrt(Y)` luminance at full resolution
    let mut y_raw = vec![0.0f32; n];
    y_raw
        .par_iter_mut()
        .zip(img.pixels.par_iter())
        .for_each(|(yo, px)| {
            let r = (px[0] * pre_gain).max(0.0);
            let g = (px[1] * pre_gain).max(0.0);
            let b = (px[2] * pre_gain).max(0.0);
            *yo = (0.2126 * r + 0.7152 * g + 0.0722 * b).sqrt();
        });

    // 2. Full-resolution 3x3 binomial luminance guide (nulls 2x2 Bayer Nyquist zippering)
    let y_guide = raw_binomial_3x3(&y_raw, w, h);

    // 3. Fast Guided Filter (He & Sun 2015): linearly average RGB over `sub x sub` blocks
    //    (collapsing Bayer RGGB quads without nonlinear ratio bias) before computing scale-invariant
    //    chromaticity `(u_r, u_b)`, despike worm outliers, and solve guided linear coefficients.
    let sub = if w >= 128 && h >= 128 {
        4usize
    } else if w >= 32 && h >= 32 {
        2usize
    } else {
        1usize
    };
    let sw = w / sub;
    let sh = h / sub;
    let sn = sw * sh;
    let inv_area = 1.0 / (sub * sub) as f32;

    let mut y_sub = vec![0.0f32; sn];
    let mut ur_sub = vec![0.0f32; sn];
    let mut ub_sub = vec![0.0f32; sn];

    y_sub
        .par_chunks_mut(sw)
        .zip(ur_sub.par_chunks_mut(sw))
        .zip(ub_sub.par_chunks_mut(sw))
        .enumerate()
        .for_each(|(sy, ((y_row, ur_row), ub_row))| {
            let y0 = sy * sub;
            for sx in 0..sw {
                let x0 = sx * sub;
                let mut sum_yg = 0.0f32;
                let mut sum_r = 0.0f32;
                let mut sum_g = 0.0f32;
                let mut sum_b = 0.0f32;
                for dy in 0..sub {
                    let row_off = (y0 + dy) * w + x0;
                    for dx in 0..sub {
                        let idx = row_off + dx;
                        sum_yg += y_guide[idx];
                        let px = img.pixels[idx];
                        sum_r += (px[0] * pre_gain).max(0.0);
                        sum_g += (px[1] * pre_gain).max(0.0);
                        sum_b += (px[2] * pre_gain).max(0.0);
                    }
                }
                let r_m = sum_r * inv_area;
                let g_m = sum_g * inv_area;
                let b_m = sum_b * inv_area;
                let e_raw = 0.25 * r_m + 0.50 * g_m + 0.25 * b_m;
                let inv_e = 1.0 / (e_raw + EPS_E);
                y_row[sx] = sum_yg * inv_area;
                ur_row[sx] = (r_m - e_raw) * inv_e;
                ub_row[sx] = (b_m - e_raw) * inv_e;
            }
        });

    let sub_short = sw.min(sh) as f32;
    let r_despike = ((sub_short * 0.008).round() as usize).clamp(2, 6);
    let y_med = raw_box_filter(&y_sub, sw, sh, r_despike);
    let ur_med = raw_box_filter(&ur_sub, sw, sh, r_despike);
    let ub_med = raw_box_filter(&ub_sub, sw, sh, r_despike);
    ur_sub
        .par_iter_mut()
        .zip(ub_sub.par_iter_mut())
        .enumerate()
        .for_each(|(i, (uro, ubo))| {
            let luma_contrast = (y_sub[i] - y_med[i]).abs();
            let band = 0.045 + 3.5 * luma_contrast;
            *uro = uro.clamp(ur_med[i] - band, ur_med[i] + band);
            *ubo = ubo.clamp(ub_med[i] - band, ub_med[i] + band);
        });
    drop(y_med);
    drop(ur_med);
    drop(ub_med);

    let r_chroma = ((sub_short * 0.022).round() as usize).clamp(3, 20);
    let coeffs =
        raw_guided_filter_coeffs_pair(&y_sub, &ur_sub, &ub_sub, sw, sh, r_chroma, 0.0055);
    drop(y_sub);
    drop(ur_sub);
    drop(ub_sub);

    // 4. Full-res edge-preserving chromaticity evaluation + exact luminance reconstruction
    let use_sub = sub > 1;
    let scale_x = sw as f32 / w as f32;
    let scale_y = sh as f32 / h as f32;
    let max_sx = (sw - 1) as f32;
    let max_sy = (sh - 1) as f32;

    img.pixels
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let row_off = y * w;
            let gy = if use_sub {
                (((y as f32 + 0.5) * scale_y) - 0.5).clamp(0.0, max_sy)
            } else {
                y as f32
            };
            let sy0 = (gy.floor() as usize).min(sh - 1);
            let sy1 = (sy0 + 1).min(sh - 1);
            let fy = gy - sy0 as f32;
            let r0 = sy0 * sw;
            let r1 = sy1 * sw;

            for (x, px) in out_row.iter_mut().enumerate() {
                let idx = row_off + x;
                let y0 = y_raw[idx];
                let yg = y_guide[idx];
                let edge_keep = raw_smoothstep(0.022, 0.080, (y0 - yg).abs());
                let shadow_w = 0.72 * (1.0 - raw_smoothstep(0.12, 0.44, yg)) * (1.0 - edge_keep);
                let y_clean_sqrt = y0 + shadow_w * (yg - y0);
                let y_clean_lin = y_clean_sqrt * y_clean_sqrt;
                let y_edge = yg + edge_keep * (y0 - yg);

                let (ur_s, ub_s) = if use_sub {
                    let gx = (((x as f32 + 0.5) * scale_x) - 0.5).clamp(0.0, max_sx);
                    let sx0 = (gx.floor() as usize).min(sw - 1);
                    let sx1 = (sx0 + 1).min(sw - 1);
                    let fx = gx - sx0 as f32;
                    let bilerp = |buf: &[f32]| -> f32 {
                        let t = buf[r0 + sx0] + (buf[r0 + sx1] - buf[r0 + sx0]) * fx;
                        let b = buf[r1 + sx0] + (buf[r1 + sx1] - buf[r1 + sx0]) * fx;
                        t + (b - t) * fy
                    };
                    (
                        bilerp(&coeffs.mean_a1) * y_edge + bilerp(&coeffs.mean_b1),
                        bilerp(&coeffs.mean_a2) * y_edge + bilerp(&coeffs.mean_b2),
                    )
                } else {
                    (
                        coeffs.mean_a1[idx] * y_edge + coeffs.mean_b1[idx],
                        coeffs.mean_a2[idx] * y_edge + coeffs.mean_b2[idx],
                    )
                };

                let r_rat = (1.0 + ur_s).max(0.0);
                let b_rat = (1.0 + ub_s).max(0.0);
                let g_rat = (1.0 - 0.5 * (ur_s + ub_s)).max(0.0);
                let denom = (0.2126 * r_rat + 0.7152 * g_rat + 0.0722 * b_rat).max(1e-4);
                let k = y_clean_lin / denom;
                px[0] = k * r_rat;
                px[1] = k * g_rat;
                px[2] = k * b_rat;
            }
        });
}

#[cfg(feature = "raw")]
fn apply_dng_tone_curve(
    img: &mut LinearImage,
    meta: &DngPhotometricMeta,
    pre_gain: f32,
    p50_post: f32,
) {
    if img.pixels.is_empty() {
        return;
    }

    #[inline(always)]
    fn soft_raw_shoulder(x: f32) -> f32 {
        if x <= 0.90 {
            x.max(0.0)
        } else {
            0.90 + 0.10 * ((x - 0.90) / (x - 0.90 + 0.10))
        }
    }

    if let Some(ref lut) = meta.profile_tone_lut {
        img.pixels.par_iter_mut().for_each(|px| {
            let r = (px[0] * pre_gain).max(0.0);
            let g = (px[1] * pre_gain).max(0.0);
            let b = (px[2] * pre_gain).max(0.0);
            let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            // Lower-bound by max-channel so pure blue (0.0722 weight) or red never gets over-amplified
            let ref_level = y.max(0.45 * r.max(g).max(b));
            if ref_level > 1e-6 {
                let yc = ref_level.clamp(0.0, 1.0) * 1024.0;
                let i0 = (yc.floor() as usize).min(1024);
                let i1 = (i0 + 1).min(1024);
                let frac = yc - i0 as f32;
                let y_lut = lut[i0] + (lut[i1] - lut[i0]) * frac;
                let toe = ref_level / (ref_level + 0.0020);
                let y_out = (y_lut + (ref_level - 1.0).max(0.0) * 0.35) * toe;
                let scale = y_out / ref_level;
                px[0] = soft_raw_shoulder(r * scale);
                px[1] = soft_raw_shoulder(g * scale);
                px[2] = soft_raw_shoulder(b * scale);
            }
        });
    } else {
        // ACR-style adaptive filmic base curve mapping scene-linear RAW midtones to display-ready linear
        // (`f(0) = 0`, `f(1) = 1` strictly monotonic, bounded to [0.35, 2.55] so low-key night stays moody).
        let y_target = (0.148 + 0.35 * p50_post).clamp(0.168, 0.23);
        let k_lift = if p50_post > 1e-4 && p50_post < y_target {
            ((y_target - p50_post) / (p50_post * (1.0 - y_target))).clamp(0.35, 2.55)
        } else {
            0.35
        };
        img.pixels.par_iter_mut().for_each(|px| {
            let r = (px[0] * pre_gain).max(0.0);
            let g = (px[1] * pre_gain).max(0.0);
            let b = (px[2] * pre_gain).max(0.0);
            let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let ref_level = y.max(0.45 * r.max(g).max(b));
            if ref_level > 1e-6 {
                let yc = ref_level.min(1.0);
                let toe = ref_level / (ref_level + 0.0020);
                let y_out = ((yc * (1.0 + k_lift)) / (1.0 + k_lift * yc)
                    + (ref_level - yc).max(0.0) * 0.35)
                    * toe;
                let scale = y_out / ref_level;
                px[0] = soft_raw_shoulder(r * scale);
                px[1] = soft_raw_shoulder(g * scale);
                px[2] = soft_raw_shoulder(b * scale);
            }
        });
    }
}

#[cfg(feature = "raw")]
fn denoise_and_tone_map_raw(img: &mut LinearImage, meta: &DngPhotometricMeta) {
    if img.pixels.is_empty() {
        return;
    }
    let (total_gain, p50_post) = compute_dng_exposure_stats(img, meta);
    denoise_raw_chroma_and_shadows(img, total_gain);
    apply_dng_tone_curve(img, meta, 1.0, p50_post);
}

/// Apply DNG `BaselineExposure`, highlight-safe smartphone HDR-AE headroom normalization,
/// and either the embedded DNG `ProfileToneCurve` or an ACR-style filmic RAW base tone curve
/// so developed camera DNGs match hardware viewfinder / ISP JPEG midtone exposure.
#[cfg(feature = "raw")]
#[cfg(test)]
fn apply_dng_photometric_tone(img: &mut LinearImage, meta: &DngPhotometricMeta) {
    let (total_gain, p50_post) = compute_dng_exposure_stats(img, meta);
    apply_dng_tone_curve(img, meta, total_gain, p50_post);
}

/// Fast zero-allocation TIFF IFD0 EXIF Orientation (tag `0x0112`) reader for RAW files
/// whose decoder only inspects SubIFD metadata.
#[cfg(feature = "raw")]
fn read_tiff_ifd0_orientation(path: &Path) -> Option<rawler::Orientation> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut buf = vec![0u8; 65536];
    let n = f.read(&mut buf).ok()?;
    buf.truncate(n);
    if buf.len() < 16 {
        return None;
    }
    let le = match &buf[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let read_u16 = |off: usize| -> Option<u16> {
        let bytes: [u8; 2] = buf.get(off..off + 2)?.try_into().ok()?;
        Some(if le {
            u16::from_le_bytes(bytes)
        } else {
            u16::from_be_bytes(bytes)
        })
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let bytes: [u8; 4] = buf.get(off..off + 4)?.try_into().ok()?;
        Some(if le {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        })
    };
    let ifd_off = read_u32(4)? as usize;
    let count = read_u16(ifd_off)? as usize;
    for i in 0..count {
        let off = ifd_off + 2 + i * 12;
        let tag = read_u16(off)?;
        if tag == 0x0112 {
            // Orientation is a SHORT (u16) stored in the first 2 bytes of the 4-byte value field.
            let val = read_u16(off + 8)?;
            let orient = rawler::Orientation::from_u16(val);
            if !matches!(
                orient,
                rawler::Orientation::Normal | rawler::Orientation::Unknown
            ) {
                return Some(orient);
            }
            return None;
        }
    }
    None
}

/// Develop an already-decoded `rawler::RawImage` into linear Rec.709 `f32` [`LinearImage`]
/// (skipping sRGB gamma encoding) and apply EXIF orientation.
#[cfg(feature = "raw")]
pub fn develop_raw_image_linear(raw_image: &rawler::RawImage) -> Result<LinearImage> {
    use rawler::imgop::develop::{ProcessingStep, RawDevelop};

    // Stop right before `ProcessingStep::SRgb` so pixels stay true linear Rec.709 f32!
    let developer = RawDevelop::new_with(&[
        ProcessingStep::Rescale,
        ProcessingStep::Demosaic,
        ProcessingStep::FujiRotate,
        ProcessingStep::CropActiveArea,
        ProcessingStep::WhiteBalance,
        ProcessingStep::Calibrate,
        ProcessingStep::CropDefault,
    ]);
    develop_with_developer(raw_image, &developer)
}

#[cfg(feature = "raw")]
fn develop_with_developer(
    raw_image: &rawler::RawImage,
    developer: &rawler::imgop::develop::RawDevelop,
) -> Result<LinearImage> {
    use rawler::imgop::develop::Intermediate;

    let intermediate = developer.develop_intermediate(raw_image).map_err(|e| {
        LuminarsError::RawDecode(format!("RAW linear development failed: {e}"))
    })?;

    let linear = match intermediate {
        Intermediate::ThreeColor(img) => {
            let dim = img.dim();
            let pixels = img
                .into_inner()
                .into_par_iter()
                .map(|[r, g, b]| [r.max(0.0), g.max(0.0), b.max(0.0), 1.0])
                .collect();
            LinearImage::from_pixels(dim.w as u32, dim.h as u32, pixels)?
        }
        Intermediate::FourColor(img) => {
            let dim = img.dim();
            let pixels = img
                .into_inner()
                .into_par_iter()
                .map(|[r, g, b, _]| [r.max(0.0), g.max(0.0), b.max(0.0), 1.0])
                .collect();
            LinearImage::from_pixels(dim.w as u32, dim.h as u32, pixels)?
        }
        Intermediate::Monochrome(img) => {
            let dim = img.dim();
            let pixels = img
                .into_inner()
                .into_par_iter()
                .map(|v| {
                    let y = v.max(0.0);
                    [y, y, y, 1.0]
                })
                .collect();
            LinearImage::from_pixels(dim.w as u32, dim.h as u32, pixels)?
        }
    };

    apply_orientation(linear, raw_image.orientation)
}

#[cfg(feature = "raw")]
fn apply_orientation(img: LinearImage, orientation: rawler::Orientation) -> Result<LinearImage> {
    use rawler::Orientation;

    let w = img.width as usize;
    let h = img.height as usize;

    match orientation {
        Orientation::Normal | Orientation::Unknown => Ok(img),
        Orientation::HorizontalFlip => {
            let mut out = vec![[0.0; 4]; w * h];
            out.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
                let src_row = &img.pixels[y * w..(y + 1) * w];
                for x in 0..w {
                    out_row[w - 1 - x] = src_row[x];
                }
            });
            LinearImage::from_pixels(img.width, img.height, out)
        }
        Orientation::Rotate180 => {
            let mut out = img.pixels;
            out.reverse();
            LinearImage::from_pixels(img.width, img.height, out)
        }
        Orientation::VerticalFlip => {
            let mut out = vec![[0.0; 4]; w * h];
            out.par_chunks_mut(w).enumerate().for_each(|(out_y, out_row)| {
                let src_y = h - 1 - out_y;
                out_row.copy_from_slice(&img.pixels[src_y * w..(src_y + 1) * w]);
            });
            LinearImage::from_pixels(img.width, img.height, out)
        }
        Orientation::Rotate90 => {
            let mut out = vec![[0.0; 4]; w * h];
            let new_w = h;
            out.par_chunks_mut(new_w).enumerate().for_each(|(x, out_row)| {
                for y in 0..h {
                    out_row[h - 1 - y] = img.pixels[y * w + x];
                }
            });
            LinearImage::from_pixels(img.height, img.width, out)
        }
        Orientation::Rotate270 => {
            let mut out = vec![[0.0; 4]; w * h];
            let new_w = h;
            out.par_chunks_mut(new_w).enumerate().for_each(|(out_y, out_row)| {
                let x = w - 1 - out_y;
                for y in 0..h {
                    out_row[y] = img.pixels[y * w + x];
                }
            });
            LinearImage::from_pixels(img.height, img.width, out)
        }
        Orientation::Transpose => {
            let mut out = vec![[0.0; 4]; w * h];
            let new_w = h;
            out.par_chunks_mut(new_w).enumerate().for_each(|(x, out_row)| {
                for y in 0..h {
                    out_row[y] = img.pixels[y * w + x];
                }
            });
            LinearImage::from_pixels(img.height, img.width, out)
        }
        Orientation::Transverse => {
            let mut out = vec![[0.0; 4]; w * h];
            let new_w = h;
            out.par_chunks_mut(new_w).enumerate().for_each(|(out_y, out_row)| {
                let x = w - 1 - out_y;
                for y in 0..h {
                    out_row[h - 1 - y] = img.pixels[y * w + x];
                }
            });
            LinearImage::from_pixels(img.height, img.width, out)
        }
    }
}

#[cfg(not(feature = "raw"))]
pub fn decode_raw_linear(path: &Path) -> Result<LinearImage> {
    Err(LuminarsError::RawDecode(format!(
        "camera RAW file '{}' requires compiling Luminars with `--features raw`",
        path.display()
    )))
}

#[cfg(not(feature = "raw"))]
pub fn decode_raw_preview_linear(path: &Path, _max_long_edge: u32) -> Result<LinearImage> {
    decode_raw_linear(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_common_camera_raw_extensions() {
        assert!(is_raw_path(Path::new("DSC01024.ARW")));
        assert!(is_raw_path(Path::new("IMG_0001.CR3")));
        assert!(is_raw_path(Path::new("DSC_9999.nef")));
        assert!(is_raw_path(Path::new("portrait.dng")));
        assert!(is_raw_path(Path::new("fuji.RAF")));
        assert!(!is_raw_path(Path::new("portrait.jpg")));
        assert!(!is_raw_path(Path::new("portrait.png")));
        assert!(!is_raw_path(Path::new("portrait.tif")));
    }

    #[cfg(feature = "raw")]
    #[test]
    fn develops_synthetic_bayer_raw_image_to_linear_rec709() {
        use rawler::decoders::Camera;
        use rawler::pixarray::PixU16;
        use rawler::rawimage::{BlackLevel, CFAConfig, RawPhotometricInterpretation, WhiteLevel};
        use rawler::{CFA, Orientation, RawImage};

        // Synthesize a 16x16 RGGB 14-bit Bayer sensor image with uniform mid-tone values
        let w = 16usize;
        let h = 16usize;
        let raw_data = vec![4096u16; w * h];

        let mut camera = Camera::new();
        camera.make = "Synthetic".into();
        camera.model = "TestCam".into();
        camera.cfa = CFA::new("RGGB");

        let photometric = RawPhotometricInterpretation::Cfa(CFAConfig::new_from_camera(&camera));
        let mut raw_img = RawImage::new(
            camera,
            PixU16::new_with(raw_data, w, h),
            1,
            [1.0, 1.0, 1.0, 1.0],
            photometric,
            Some(BlackLevel::new(&[0u16, 0, 0, 0], 2, 2, 1)),
            Some(WhiteLevel(vec![16383u32; 4])),
            false,
        );
        raw_img.orientation = Orientation::Rotate90;

        let linear = develop_raw_image_linear(&raw_img).unwrap();
        assert_eq!(linear.width, h as u32);
        assert_eq!(linear.height, w as u32);

        // Center pixel should be roughly 4096 / 16383 ≈ 0.25 in linear light (NOT gamma-encoded ~0.53!)
        let center = linear.pixels[(8 * h + 8) as usize];
        assert!(
            (center[0] - 0.25).abs() < 0.05 && (center[1] - 0.25).abs() < 0.05,
            "expected linear ~0.25 (un-gamma'd), got {:?}",
            center
        );
    }

    #[cfg(feature = "raw")]
    #[test]
    fn dng_gain_map_and_smartphone_headroom_normalization_restore_natural_exposure() {
        // 1. Build a big-endian OpcodeList2 containing one 2x2 GainMap (opcode 9) with 2.0x corner gain
        let mut op2 = Vec::new();
        op2.extend_from_slice(&1u32.to_be_bytes()); // 1 opcode
        op2.extend_from_slice(&9u32.to_be_bytes()); // GainMap
        op2.extend_from_slice(&0x0104_0000u32.to_be_bytes()); // DNG 1.4
        op2.extend_from_slice(&0u32.to_be_bytes()); // flags
        op2.extend_from_slice(&(76u32 + 16u32).to_be_bytes()); // param_len = 92
        for v in [0u32, 0, 16, 16, 0, 1, 1, 1, 2, 2] {
            op2.extend_from_slice(&v.to_be_bytes());
        }
        for v in [1.0f64, 1.0, 0.0, 0.0] {
            op2.extend_from_slice(&v.to_be_bytes());
        }
        op2.extend_from_slice(&1u32.to_be_bytes()); // map_planes = 1
        for g in [2.0f32, 2.0, 2.0, 2.0] {
            op2.extend_from_slice(&g.to_be_bytes());
        }

        let maps = parse_opcode_list_gain_maps_bytes(&op2);
        assert_eq!(maps.len(), 1);
        assert!((maps[0].sample(0.5, 0.5, 0) - 2.0).abs() < 1e-5);

        // 2. Simulate an under-metered smartphone HDR-AE DNG (p50 = 0.035 linear, highlight peak = 0.28 linear)
        let mut img = LinearImage::new(32, 32).unwrap();
        for (i, px) in img.pixels.iter_mut().enumerate() {
            let v = if i % 64 == 0 { 0.28 } else { 0.035 };
            *px = [v, v * 0.95, v * 0.90, 1.0];
        }
        let meta = DngPhotometricMeta {
            baseline_exposure_ev: 0.25,
            profile_tone_lut: None,
            gain_maps: Vec::new(),
        };
        apply_dng_photometric_tone(&mut img, &meta);

        let mid = img.pixels[1];
        let peak = img.pixels[0];
        // Midtone should lift from ~0.035 linear (sRGB 52) up to healthy middle gray (~0.17 linear / sRGB ~115)
        assert!(
            mid[0] > 0.14 && mid[0] < 0.30,
            "expected lifted midtone in [0.14, 0.30], got {:?}",
            mid
        );
        // Highlight peak must stay unclipped <= 1.0
        assert!(
            peak[0] > 0.70 && peak[0] <= 1.0,
            "expected unclipped highlight in (0.70, 1.0], got {:?}",
            peak
        );
    }

    #[cfg(feature = "raw")]
    #[test]
    fn raw_chroma_denoiser_suppresses_red_blue_streaks_while_preserving_sharp_edges() {
        let w = 64u32;
        let h = 64u32;
        let mut noisy = LinearImage::new(w, h).unwrap();

        // Left half: dark neutral shadow (0.025 linear) contaminated by strong +/- red & blue worms.
        // Right half (x >= 32, y < 48): bright neutral wall (0.22 linear) with red & blue worms.
        // Bottom-right patch (x >= 36, y >= 48): saturated deep-blue neon sign [0.004, 0.012, 0.095].
        for y in 0..h as usize {
            for x in 0..w as usize {
                let px = if x >= 36 && y >= 48 {
                    [0.004, 0.012, 0.095, 1.0]
                } else {
                    let base = if x < 32 { 0.025f32 } else { 0.22f32 };
                    // Simulate zero-mean 2-4px directional PPG red/blue streak oscillations
                    let phase = (((x / 2) + (y / 3)) % 4) as i32;
                    let (dr, db) = match phase {
                        0 => (0.55 * base, -0.85 * base),
                        1 => (-0.40 * base, 0.90 * base),
                        2 => (0.35 * base, -0.90 * base),
                        _ => (-0.50 * base, 0.85 * base),
                    };
                    let r = (base + dr).max(0.0005);
                    let b = (base + db).max(0.0005);
                    let g = ((base - 0.2126 * r - 0.0722 * b) / 0.7152).max(0.0005);
                    [r, g, b, 1.0]
                };
                noisy.pixels[y * (w as usize) + x] = px;
            }
        }

        let chroma_rms = |img: &LinearImage, x_range: std::ops::Range<usize>, y_range: std::ops::Range<usize>| -> (f32, f32) {
            let mut sum_ry2 = 0.0f32;
            let mut sum_by2 = 0.0f32;
            let mut count = 0.0f32;
            for y in y_range {
                for x in x_range.clone() {
                    let p = img.pixels[y * (w as usize) + x];
                    let yl = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                    sum_ry2 += (p[0] - yl).powi(2);
                    sum_by2 += (p[2] - yl).powi(2);
                    count += 1.0;
                }
            }
            ((sum_ry2 / count).sqrt(), (sum_by2 / count).sqrt())
        };

        let meta = DngPhotometricMeta::default();
        let mut uncleaned = noisy.clone();
        apply_dng_photometric_tone(&mut uncleaned, &meta);
        let (ry_before_shadow, by_before_shadow) = chroma_rms(&uncleaned, 4..28, 4..34);
        let (ry_before_bright, by_before_bright) = chroma_rms(&uncleaned, 36..60, 4..34);

        let mut cleaned = noisy;
        denoise_and_tone_map_raw(&mut cleaned, &meta);
        let (ry_after_shadow, by_after_shadow) = chroma_rms(&cleaned, 4..28, 4..34);
        let (ry_after_bright, by_after_bright) = chroma_rms(&cleaned, 36..60, 4..34);

        assert!(
            ry_after_shadow < ry_before_shadow * 0.18 && by_after_shadow < by_before_shadow * 0.18,
            "expected >5.5x shadow R/B streak RMS reduction: before=({ry_before_shadow:.4}, {by_before_shadow:.4}), after=({ry_after_shadow:.4}, {by_after_shadow:.4})"
        );
        assert!(
            ry_after_bright < ry_before_bright * 0.18 && by_after_bright < by_before_bright * 0.18,
            "expected >5.5x midtone R/B streak RMS reduction: before=({ry_before_bright:.4}, {by_before_bright:.4}), after=({ry_after_bright:.4}, {by_after_bright:.4})"
        );

        // Sharp vertical luminance edge at x=31 vs x=32 must remain crisp
        let left_edge = cleaned.pixels[20 * (w as usize) + 31];
        let right_edge = cleaned.pixels[20 * (w as usize) + 32];
        let y_left = 0.2126 * left_edge[0] + 0.7152 * left_edge[1] + 0.0722 * left_edge[2];
        let y_right = 0.2126 * right_edge[0] + 0.7152 * right_edge[1] + 0.0722 * right_edge[2];
        assert!(
            y_right > y_left * 2.5,
            "sharp vertical step edge at x=31..32 must stay crisp: y_left={y_left:.4}, y_right={y_right:.4}"
        );

        // Saturated deep-blue patch must retain strong genuine blue chroma (B >> R)
        let blue_sign = cleaned.pixels[56 * (w as usize) + 50];
        assert!(
            blue_sign[2] > blue_sign[0] * 4.0 && blue_sign[2] > 0.12,
            "saturated deep-blue feature must remain vivid blue, got {:?}",
            blue_sign
        );
    }
}
