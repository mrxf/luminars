//! Image I/O traits, standard raster codecs, and Adobe `.cube` 3D LUT support.

use crate::error::{LuminarsError, Result};
use crate::image_buf::LinearImage;
use image::{DynamicImage, ImageBuffer, Rgba, RgbaImage};
use std::path::Path;

/// Output bit depth and format configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    Jpeg { quality: u8 },
    Png8,
    Png16,
    Tiff16,
    Webp,
}

impl OutputFormat {
    /// Infer an appropriate format from the destination file extension.
    pub fn from_path(path: &Path, jpeg_quality: u8, bit_depth_16: bool) -> Self {
        match path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("jpg") | Some("jpeg") => Self::Jpeg {
                quality: jpeg_quality.clamp(1, 100),
            },
            Some("tif") | Some("tiff") => Self::Tiff16,
            Some("webp") => Self::Webp,
            Some("png") if bit_depth_16 => Self::Png16,
            _ => Self::Png8,
        }
    }
}

/// Pluggable decoder trait (extendable to RAW decoders such as `rawler` / LibRaw).
pub trait ImageDecoder: Send + Sync {
    fn decode_path(&self, path: &Path) -> Result<LinearImage>;
}

/// Pluggable encoder trait.
pub trait ImageEncoder: Send + Sync {
    fn encode_path(&self, image: &LinearImage, path: &Path, format: OutputFormat) -> Result<()>;
}

/// Default raster I/O implementation supporting JPEG, PNG (8/16-bit), TIFF (8/16-bit), and WebP.
#[derive(Debug, Default, Clone)]
pub struct StandardImageIo;

impl ImageDecoder for StandardImageIo {
    fn decode_path(&self, path: &Path) -> Result<LinearImage> {
        if crate::raw::is_raw_path(path) {
            return crate::raw::decode_raw_linear(path);
        }
        // Sniff actual magic bytes so misnamed uploads (e.g. JPEG saved as .png) decode cleanly.
        let reader = image::ImageReader::open(path).map_err(|source| LuminarsError::Io {
            path: Some(path.to_path_buf()),
            source,
        })?;
        let dyn_img = reader
            .with_guessed_format()
            .map_err(|source| LuminarsError::Io {
                path: Some(path.to_path_buf()),
                source,
            })?
            .decode()?;
        match dyn_img {
            DynamicImage::ImageRgb16(_)
            | DynamicImage::ImageRgba16(_)
            | DynamicImage::ImageLuma16(_)
            | DynamicImage::ImageLumaA16(_) => {
                let rgba16 = dyn_img.to_rgba16();
                LinearImage::from_srgb_u16(rgba16.width(), rgba16.height(), rgba16.as_raw())
            }
            _ => {
                let rgba8 = dyn_img.to_rgba8();
                LinearImage::from_srgb_u8(rgba8.width(), rgba8.height(), rgba8.as_raw())
            }
        }
    }
}

impl ImageEncoder for StandardImageIo {
    fn encode_path(&self, image: &LinearImage, path: &Path, format: OutputFormat) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|source| LuminarsError::Io {
                path: Some(parent.to_path_buf()),
                source,
            })?;
        }

        match format {
            OutputFormat::Jpeg { quality } => {
                let rgba = image.to_srgb_u8();
                let mut rgb = Vec::with_capacity((image.width as usize) * (image.height as usize) * 3);
                for px in rgba.chunks_exact(4) {
                    rgb.extend_from_slice(&px[..3]);
                }
                let file = std::fs::File::create(path).map_err(|source| LuminarsError::Io {
                    path: Some(path.to_path_buf()),
                    source,
                })?;
                let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(file, quality);
                encoder.encode(&rgb, image.width, image.height, image::ExtendedColorType::Rgb8)?;
            }
            OutputFormat::Png8 | OutputFormat::Webp => {
                let rgba = image.to_srgb_u8();
                let buf: RgbaImage = ImageBuffer::from_raw(image.width, image.height, rgba)
                    .ok_or(LuminarsError::InvalidDimensions {
                        width: image.width,
                        height: image.height,
                    })?;
                buf.save(path)?;
            }
            OutputFormat::Png16 | OutputFormat::Tiff16 => {
                let rgba16 = image.to_srgb_u16();
                let buf: ImageBuffer<Rgba<u16>, Vec<u16>> =
                    ImageBuffer::from_raw(image.width, image.height, rgba16).ok_or(
                        LuminarsError::InvalidDimensions {
                            width: image.width,
                            height: image.height,
                        },
                    )?;
                buf.save(path)?;
            }
        }
        Ok(())
    }
}

/// 3D Lookup Table parsed from standard Adobe `.cube` format.
#[derive(Debug, Clone)]
pub struct Lut3D {
    pub title: Option<String>,
    pub size: usize,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    /// Stored in `.cube` ordering: R varies fastest, then G, then B.
    pub table: Vec<[f32; 3]>,
}

impl Lut3D {
    pub fn from_cube_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|source| LuminarsError::Io {
            path: Some(path.to_path_buf()),
            source,
        })?;
        Self::parse_cube(&text)
    }

    pub fn parse_cube(text: &str) -> Result<Self> {
        let mut title = None;
        let mut size: Option<usize> = None;
        let mut domain_min = [0.0f32; 3];
        let mut domain_max = [1.0f32; 3];
        let mut table = Vec::new();

        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(rest) = line.strip_prefix("TITLE") {
                title = Some(rest.trim().trim_matches('"').to_string());
            } else if let Some(rest) = line.strip_prefix("LUT_3D_SIZE") {
                let parsed: usize = rest
                    .trim()
                    .parse()
                    .map_err(|_| LuminarsError::InvalidLut(format!("bad LUT_3D_SIZE: {line}")))?;
                if !(2..=128).contains(&parsed) {
                    return Err(LuminarsError::InvalidLut(format!(
                        "unsupported LUT_3D_SIZE {parsed}"
                    )));
                }
                size = Some(parsed);
            } else if let Some(rest) = line.strip_prefix("DOMAIN_MIN") {
                domain_min = parse_vec3(rest)?;
            } else if let Some(rest) = line.strip_prefix("DOMAIN_MAX") {
                domain_max = parse_vec3(rest)?;
            } else if line.starts_with("LUT_1D_SIZE") {
                return Err(LuminarsError::InvalidLut(
                    "1D LUTs are not supported; expected LUT_3D_SIZE".to_string(),
                ));
            } else {
                table.push(parse_vec3(line)?);
            }
        }

        let size = size.ok_or_else(|| LuminarsError::InvalidLut("missing LUT_3D_SIZE".into()))?;
        let expected = size * size * size;
        if table.len() != expected {
            return Err(LuminarsError::InvalidLut(format!(
                "expected {expected} entries for size {size}, found {}",
                table.len()
            )));
        }

        Ok(Self {
            title,
            size,
            domain_min,
            domain_max,
            table,
        })
    }

    /// Trilinear interpolation of an sRGB `[0, 1]` triplet.
    #[inline]
    pub fn sample(&self, rgb: [f32; 3]) -> [f32; 3] {
        let n = self.size;
        let max_idx = (n - 1) as f32;

        let coords = [
            ((rgb[0] - self.domain_min[0]) / (self.domain_max[0] - self.domain_min[0]).max(1e-6))
                .clamp(0.0, 1.0)
                * max_idx,
            ((rgb[1] - self.domain_min[1]) / (self.domain_max[1] - self.domain_min[1]).max(1e-6))
                .clamp(0.0, 1.0)
                * max_idx,
            ((rgb[2] - self.domain_min[2]) / (self.domain_max[2] - self.domain_min[2]).max(1e-6))
                .clamp(0.0, 1.0)
                * max_idx,
        ];

        let r0 = (coords[0].floor() as usize).min(n - 1);
        let g0 = (coords[1].floor() as usize).min(n - 1);
        let b0 = (coords[2].floor() as usize).min(n - 1);
        let r1 = (r0 + 1).min(n - 1);
        let g1 = (g0 + 1).min(n - 1);
        let b1 = (b0 + 1).min(n - 1);

        let fr = coords[0] - r0 as f32;
        let fg = coords[1] - g0 as f32;
        let fb = coords[2] - b0 as f32;

        let at = |r: usize, g: usize, b: usize| self.table[(b * n + g) * n + r];
        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]
        };

        let c00 = lerp3(at(r0, g0, b0), at(r1, g0, b0), fr);
        let c10 = lerp3(at(r0, g1, b0), at(r1, g1, b0), fr);
        let c01 = lerp3(at(r0, g0, b1), at(r1, g0, b1), fr);
        let c11 = lerp3(at(r0, g1, b1), at(r1, g1, b1), fr);

        let c0 = lerp3(c00, c10, fg);
        let c1 = lerp3(c01, c11, fg);
        lerp3(c0, c1, fb)
    }
}

fn parse_vec3(s: &str) -> Result<[f32; 3]> {
    let mut parts = s.split_whitespace();
    let x: f32 = parts
        .next()
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| LuminarsError::InvalidLut(format!("invalid vec3: {s}")))?;
    let y: f32 = parts
        .next()
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| LuminarsError::InvalidLut(format!("invalid vec3: {s}")))?;
    let z: f32 = parts
        .next()
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| LuminarsError::InvalidLut(format!("invalid vec3: {s}")))?;
    Ok([x, y, z])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_identity_cube_lut() {
        let cube = r#"
TITLE "Identity 2x2x2"
LUT_3D_SIZE 2
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
1.0 1.0 0.0
0.0 0.0 1.0
1.0 0.0 1.0
0.0 1.0 1.0
1.0 1.0 1.0
"#;
        let lut = Lut3D::parse_cube(cube).unwrap();
        let sampled = lut.sample([0.25, 0.5, 0.75]);
        assert!((sampled[0] - 0.25).abs() < 1e-5);
        assert!((sampled[1] - 0.50).abs() < 1e-5);
        assert!((sampled[2] - 0.75).abs() < 1e-5);
    }
}
