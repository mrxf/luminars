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

/// Decode a camera RAW file directly into a scene-linear Rec.709 `f32` [`LinearImage`].
#[cfg(feature = "raw")]
pub fn decode_raw_linear(path: &Path) -> Result<LinearImage> {
    use rawler::decoders::RawDecodeParams;
    use rawler::rawsource::RawSource;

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

    develop_raw_image_linear(&raw_image)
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
    use rawler::imgop::develop::{Intermediate, ProcessingStep, RawDevelop};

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

    let intermediate = developer.develop_intermediate(raw_image).map_err(|e| {
        LuminarsError::RawDecode(format!("RAW linear development failed: {e}"))
    })?;

    let linear = match intermediate {
        Intermediate::ThreeColor(img) => {
            let dim = img.dim();
            let pixels = img
                .data
                .into_iter()
                .map(|[r, g, b]| [r.max(0.0), g.max(0.0), b.max(0.0), 1.0])
                .collect();
            LinearImage::from_pixels(dim.w as u32, dim.h as u32, pixels)?
        }
        Intermediate::FourColor(img) => {
            let dim = img.dim();
            let pixels = img
                .data
                .into_iter()
                .map(|[r, g, b, _]| [r.max(0.0), g.max(0.0), b.max(0.0), 1.0])
                .collect();
            LinearImage::from_pixels(dim.w as u32, dim.h as u32, pixels)?
        }
        Intermediate::Monochrome(img) => {
            let dim = img.dim();
            let pixels = img
                .data
                .into_iter()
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
            for y in 0..h {
                for x in 0..w {
                    out[y * w + (w - 1 - x)] = img.pixels[y * w + x];
                }
            }
            LinearImage::from_pixels(img.width, img.height, out)
        }
        Orientation::Rotate180 => {
            let mut out = img.pixels;
            out.reverse();
            LinearImage::from_pixels(img.width, img.height, out)
        }
        Orientation::VerticalFlip => {
            let mut out = vec![[0.0; 4]; w * h];
            for y in 0..h {
                for x in 0..w {
                    out[(h - 1 - y) * w + x] = img.pixels[y * w + x];
                }
            }
            LinearImage::from_pixels(img.width, img.height, out)
        }
        Orientation::Rotate90 => {
            let mut out = vec![[0.0; 4]; w * h];
            let new_w = h;
            for y in 0..h {
                for x in 0..w {
                    out[x * new_w + (h - 1 - y)] = img.pixels[y * w + x];
                }
            }
            LinearImage::from_pixels(img.height, img.width, out)
        }
        Orientation::Rotate270 => {
            let mut out = vec![[0.0; 4]; w * h];
            let new_w = h;
            for y in 0..h {
                for x in 0..w {
                    out[(w - 1 - x) * new_w + y] = img.pixels[y * w + x];
                }
            }
            LinearImage::from_pixels(img.height, img.width, out)
        }
        Orientation::Transpose => {
            let mut out = vec![[0.0; 4]; w * h];
            let new_w = h;
            for y in 0..h {
                for x in 0..w {
                    out[x * new_w + y] = img.pixels[y * w + x];
                }
            }
            LinearImage::from_pixels(img.height, img.width, out)
        }
        Orientation::Transverse => {
            let mut out = vec![[0.0; 4]; w * h];
            let new_w = h;
            for y in 0..h {
                for x in 0..w {
                    out[(w - 1 - x) * new_w + (h - 1 - y)] = img.pixels[y * w + x];
                }
            }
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
}
