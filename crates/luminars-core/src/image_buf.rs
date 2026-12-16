//! High-precision linear-light image buffer and single-channel spatial masks.

use crate::color::{linear_luma, linear_to_srgb, srgb_to_linear};
use crate::error::{LuminarsError, Result};
use rayon::prelude::*;

/// Linear-light `f32` RGBA image buffer.
///
/// Storing pixels in linear `f32` allows negative/HDR intermediate values during
/// frequency separation and exposure compensation without 8-bit quantization artifacts.
#[derive(Debug, Clone)]
pub struct LinearImage {
    pub width: u32,
    pub height: u32,
    /// Interleaved `[r, g, b, a]` pixels in row-major order (`len == width * height`).
    pub pixels: Vec<[f32; 4]>,
}

impl LinearImage {
    pub fn new(width: u32, height: u32) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(LuminarsError::InvalidDimensions { width, height });
        }
        Ok(Self {
            width,
            height,
            pixels: vec![[0.0, 0.0, 0.0, 1.0]; (width as usize) * (height as usize)],
        })
    }

    pub fn from_pixels(width: u32, height: u32, pixels: Vec<[f32; 4]>) -> Result<Self> {
        if width == 0 || height == 0 || pixels.len() != (width as usize) * (height as usize) {
            return Err(LuminarsError::InvalidDimensions { width, height });
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Convert an 8-bit sRGB RGBA buffer to linear `f32`.
    pub fn from_srgb_u8(width: u32, height: u32, data: &[u8]) -> Result<Self> {
        let expected = (width as usize) * (height as usize) * 4;
        if width == 0 || height == 0 || data.len() != expected {
            return Err(LuminarsError::InvalidDimensions { width, height });
        }
        let pixels: Vec<[f32; 4]> = data
            .par_chunks_exact(4)
            .map(|px| {
                [
                    srgb_to_linear(px[0] as f32 / 255.0),
                    srgb_to_linear(px[1] as f32 / 255.0),
                    srgb_to_linear(px[2] as f32 / 255.0),
                    px[3] as f32 / 255.0,
                ]
            })
            .collect();
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Convert a 16-bit sRGB RGBA buffer to linear `f32`.
    pub fn from_srgb_u16(width: u32, height: u32, data: &[u16]) -> Result<Self> {
        let expected = (width as usize) * (height as usize) * 4;
        if width == 0 || height == 0 || data.len() != expected {
            return Err(LuminarsError::InvalidDimensions { width, height });
        }
        let pixels: Vec<[f32; 4]> = data
            .par_chunks_exact(4)
            .map(|px| {
                [
                    srgb_to_linear(px[0] as f32 / 65535.0),
                    srgb_to_linear(px[1] as f32 / 65535.0),
                    srgb_to_linear(px[2] as f32 / 65535.0),
                    px[3] as f32 / 65535.0,
                ]
            })
            .collect();
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Encode linear `f32` back to 8-bit sRGB RGBA (with subtle deterministic Bayer dithering
    /// to prevent banding in smooth skin gradients).
    pub fn to_srgb_u8(&self) -> Vec<u8> {
        const BAYER_4X4: [[f32; 4]; 4] = [
            [0.0 / 16.0, 8.0 / 16.0, 2.0 / 16.0, 10.0 / 16.0],
            [12.0 / 16.0, 4.0 / 16.0, 14.0 / 16.0, 6.0 / 16.0],
            [3.0 / 16.0, 11.0 / 16.0, 1.0 / 16.0, 9.0 / 16.0],
            [15.0 / 16.0, 7.0 / 16.0, 13.0 / 16.0, 5.0 / 16.0],
        ];

        let w = self.width as usize;
        let mut out = vec![0u8; self.pixels.len() * 4];
        if w == 0 {
            return out;
        }
        out.par_chunks_mut(w * 4)
            .enumerate()
            .for_each(|(y, out_row)| {
                let src_row = &self.pixels[y * w..(y + 1) * w];
                let bayer_row = &BAYER_4X4[y & 3];
                for (x, (dst, px)) in out_row.chunks_exact_mut(4).zip(src_row.iter()).enumerate() {
                    let dither = (bayer_row[x & 3] - 0.5) / 255.0;
                    dst[0] =
                        ((linear_to_srgb(px[0]) + dither).clamp(0.0, 1.0) * 255.0).round() as u8;
                    dst[1] =
                        ((linear_to_srgb(px[1]) + dither).clamp(0.0, 1.0) * 255.0).round() as u8;
                    dst[2] =
                        ((linear_to_srgb(px[2]) + dither).clamp(0.0, 1.0) * 255.0).round() as u8;
                    dst[3] = (px[3].clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            });
        out
    }

    /// Encode linear `f32` directly to 3-channel 8-bit sRGB RGB (with identical deterministic
    /// 4x4 Bayer dithering as [`Self::to_srgb_u8`], avoiding an intermediate RGBA allocation).
    pub fn to_srgb_rgb_u8(&self) -> Vec<u8> {
        const BAYER_4X4: [[f32; 4]; 4] = [
            [0.0 / 16.0, 8.0 / 16.0, 2.0 / 16.0, 10.0 / 16.0],
            [12.0 / 16.0, 4.0 / 16.0, 14.0 / 16.0, 6.0 / 16.0],
            [3.0 / 16.0, 11.0 / 16.0, 1.0 / 16.0, 9.0 / 16.0],
            [15.0 / 16.0, 7.0 / 16.0, 13.0 / 16.0, 5.0 / 16.0],
        ];

        let w = self.width as usize;
        let mut out = vec![0u8; self.pixels.len() * 3];
        if w == 0 {
            return out;
        }
        out.par_chunks_mut(w * 3)
            .enumerate()
            .for_each(|(y, out_row)| {
                let src_row = &self.pixels[y * w..(y + 1) * w];
                let bayer_row = &BAYER_4X4[y & 3];
                for (x, (dst, px)) in out_row.chunks_exact_mut(3).zip(src_row.iter()).enumerate() {
                    let dither = (bayer_row[x & 3] - 0.5) / 255.0;
                    dst[0] =
                        ((linear_to_srgb(px[0]) + dither).clamp(0.0, 1.0) * 255.0).round() as u8;
                    dst[1] =
                        ((linear_to_srgb(px[1]) + dither).clamp(0.0, 1.0) * 255.0).round() as u8;
                    dst[2] =
                        ((linear_to_srgb(px[2]) + dither).clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            });
        out
    }

    /// Encode linear `f32` back to 16-bit sRGB RGBA for commercial retouching exports (TIFF/PNG16).
    pub fn to_srgb_u16(&self) -> Vec<u16> {
        let mut out = Vec::with_capacity(self.pixels.len() * 4);
        for px in &self.pixels {
            out.push((linear_to_srgb(px[0]) * 65535.0).round() as u16);
            out.push((linear_to_srgb(px[1]) * 65535.0).round() as u16);
            out.push((linear_to_srgb(px[2]) * 65535.0).round() as u16);
            out.push((px[3].clamp(0.0, 1.0) * 65535.0).round() as u16);
        }
        out
    }

    #[inline]
    pub fn short_edge(&self) -> u32 {
        self.width.min(self.height)
    }

    #[inline]
    pub fn long_edge(&self) -> u32 {
        self.width.max(self.height)
    }

    #[inline]
    pub fn get_clamped(&self, x: i32, y: i32) -> [f32; 4] {
        let cx = x.clamp(0, self.width as i32 - 1) as usize;
        let cy = y.clamp(0, self.height as i32 - 1) as usize;
        self.pixels[cy * self.width as usize + cx]
    }

    /// Bilinear sampling in pixel coordinate space `(x, y)`.
    #[inline]
    pub fn sample_bilinear(&self, x: f32, y: f32) -> [f32; 4] {
        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;

        let p00 = self.get_clamped(x0, y0);
        let p10 = self.get_clamped(x0 + 1, y0);
        let p01 = self.get_clamped(x0, y0 + 1);
        let p11 = self.get_clamped(x0 + 1, y0 + 1);

        let mut out = [0.0f32; 4];
        for c in 0..4 {
            let top = p00[c] + (p10[c] - p00[c]) * fx;
            let bot = p01[c] + (p11[c] - p01[c]) * fx;
            out[c] = top + (bot - top) * fy;
        }
        out
    }

    /// Catmull-Rom bicubic sampling in pixel coordinate space for crisp inverse-warping.
    pub fn sample_bicubic(&self, x: f32, y: f32) -> [f32; 4] {
        #[inline]
        fn catmull_rom(t: f32) -> [f32; 4] {
            let t2 = t * t;
            let t3 = t2 * t;
            [
                -0.5 * t + t2 - 0.5 * t3,
                1.0 - 2.5 * t2 + 1.5 * t3,
                0.5 * t + 2.0 * t2 - 1.5 * t3,
                -0.5 * t2 + 0.5 * t3,
            ]
        }

        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let wx = catmull_rom(x - x0 as f32);
        let wy = catmull_rom(y - y0 as f32);

        let mut out = [0.0f32; 4];
        for j in 0..4 {
            let mut row = [0.0f32; 4];
            for i in 0..4 {
                let p = self.get_clamped(x0 + i as i32 - 1, y0 + j as i32 - 1);
                for c in 0..4 {
                    row[c] += p[c] * wx[i];
                }
            }
            for c in 0..4 {
                out[c] += row[c] * wy[j];
            }
        }
        out
    }

    /// Resize while preserving aspect ratio so the longest edge equals `max_long_edge`.
    /// Returns a clone if the image is already within the limit.
    pub fn downscale_to_max_edge(&self, max_long_edge: u32) -> Result<Self> {
        let long = self.long_edge();
        if long <= max_long_edge {
            return Ok(self.clone());
        }
        let scale = max_long_edge as f32 / long as f32;
        let new_w = ((self.width as f32 * scale).round() as u32).max(1);
        let new_h = ((self.height as f32 * scale).round() as u32).max(1);
        self.resize(new_w, new_h)
    }

    /// Area-averaged / bilinear resize in linear light (free of gamma-darkening artifacts).
    pub fn resize(&self, new_w: u32, new_h: u32) -> Result<Self> {
        if new_w == 0 || new_h == 0 {
            return Err(LuminarsError::InvalidDimensions {
                width: new_w,
                height: new_h,
            });
        }
        let sx = self.width as f32 / new_w as f32;
        let sy = self.height as f32 / new_h as f32;
        let downscaling = sx > 1.5 || sy > 1.5;
        let nw = new_w as usize;
        let mut out = vec![[0.0f32; 4]; nw * (new_h as usize)];

        out.par_chunks_mut(nw)
            .enumerate()
            .for_each(|(y_usize, out_row)| {
                let y = y_usize as u32;
                if downscaling {
                    // Box-average over source footprint to avoid aliasing during proxy generation
                    let y_start = (y as f32 * sy).floor() as u32;
                    let y_end = (((y + 1) as f32 * sy).ceil() as u32)
                        .min(self.height)
                        .max(y_start + 1);
                    for (x_usize, dst) in out_row.iter_mut().enumerate() {
                        let x = x_usize as u32;
                        let x_start = (x as f32 * sx).floor() as u32;
                        let x_end = (((x + 1) as f32 * sx).ceil() as u32)
                            .min(self.width)
                            .max(x_start + 1);

                        let mut acc = [0.0f32; 4];
                        let mut count = 0.0f32;
                        for sy_i in y_start..y_end {
                            let row_off = sy_i as usize * self.width as usize;
                            for sx_i in x_start..x_end {
                                let p = self.pixels[row_off + sx_i as usize];
                                for c in 0..4 {
                                    acc[c] += p[c];
                                }
                                count += 1.0;
                            }
                        }
                        let inv = 1.0 / count.max(1.0);
                        *dst = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
                    }
                } else {
                    let src_y = (y as f32 + 0.5) * sy - 0.5;
                    for (x_usize, dst) in out_row.iter_mut().enumerate() {
                        let src_x = (x_usize as f32 + 0.5) * sx - 0.5;
                        *dst = self.sample_bilinear(src_x, src_y);
                    }
                }
            });
        Ok(Self {
            width: new_w,
            height: new_h,
            pixels: out,
        })
    }

    /// Extract a sub-rectangle with edge clamping (supports negative offsets for tile halos).
    pub fn extract_region(&self, x0: i32, y0: i32, w: u32, h: u32) -> Result<Self> {
        let w_usize = w as usize;
        let mut pixels = vec![[0.0f32; 4]; w_usize * (h as usize)];
        if pixels.len() >= 16_384 && w_usize > 0 {
            pixels
                .par_chunks_mut(w_usize)
                .enumerate()
                .for_each(|(dy, out_row)| {
                    let sy = y0 + dy as i32;
                    for (dx, dst) in out_row.iter_mut().enumerate() {
                        *dst = self.get_clamped(x0 + dx as i32, sy);
                    }
                });
        } else {
            for dy in 0..h as i32 {
                let row_off = (dy as usize) * w_usize;
                for dx in 0..w as i32 {
                    pixels[row_off + dx as usize] = self.get_clamped(x0 + dx, y0 + dy);
                }
            }
        }
        Self::from_pixels(w, h, pixels)
    }

    /// Extract single-channel relative luminance `[0, 1+]` (used as guidance image for Guided Filter).
    pub fn to_luma_mask(&self) -> MaskBuffer {
        let data = self
            .pixels
            .par_iter()
            .map(|p| linear_luma([p[0], p[1], p[2]]))
            .collect();
        MaskBuffer {
            width: self.width,
            height: self.height,
            data,
        }
    }
}

/// Single-channel floating-point spatial map (`[0.0, 1.0]` for masks, or signed for displacements).
#[derive(Debug, Clone)]
pub struct MaskBuffer {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
}

impl MaskBuffer {
    pub fn filled(width: u32, height: u32, value: f32) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(LuminarsError::InvalidDimensions { width, height });
        }
        Ok(Self {
            width,
            height,
            data: vec![value; (width as usize) * (height as usize)],
        })
    }

    #[inline]
    pub fn get_clamped(&self, x: i32, y: i32) -> f32 {
        let cx = x.clamp(0, self.width as i32 - 1) as usize;
        let cy = y.clamp(0, self.height as i32 - 1) as usize;
        self.data[cy * self.width as usize + cx]
    }

    #[inline]
    pub fn sample_bilinear(&self, x: f32, y: f32) -> f32 {
        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;

        let p00 = self.get_clamped(x0, y0);
        let p10 = self.get_clamped(x0 + 1, y0);
        let p01 = self.get_clamped(x0, y0 + 1);
        let p11 = self.get_clamped(x0 + 1, y0 + 1);

        let top = p00 + (p10 - p00) * fx;
        let bot = p01 + (p11 - p01) * fx;
        top + (bot - top) * fy
    }

    /// Bilinearly resize mask to `(new_w, new_h)`.
    pub fn resize_bilinear(&self, new_w: u32, new_h: u32) -> Result<Self> {
        if new_w == 0 || new_h == 0 {
            return Err(LuminarsError::InvalidDimensions {
                width: new_w,
                height: new_h,
            });
        }
        let sx = self.width as f32 / new_w as f32;
        let sy = self.height as f32 / new_h as f32;
        let nw = new_w as usize;
        let mut data = vec![0.0f32; nw * (new_h as usize)];
        if data.len() >= 16_384 {
            data.par_chunks_mut(nw).enumerate().for_each(|(y, out_row)| {
                let src_y = (y as f32 + 0.5) * sy - 0.5;
                for (x, dst) in out_row.iter_mut().enumerate() {
                    let src_x = (x as f32 + 0.5) * sx - 0.5;
                    *dst = self.sample_bilinear(src_x, src_y);
                }
            });
        } else {
            for y in 0..new_h as usize {
                let src_y = (y as f32 + 0.5) * sy - 0.5;
                for x in 0..nw {
                    let src_x = (x as f32 + 0.5) * sx - 0.5;
                    data[y * nw + x] = self.sample_bilinear(src_x, src_y);
                }
            }
        }
        Ok(Self {
            width: new_w,
            height: new_h,
            data,
        })
    }

    pub fn extract_region(&self, x0: i32, y0: i32, w: u32, h: u32) -> Self {
        let mut data = Vec::with_capacity((w as usize) * (h as usize));
        for dy in 0..h as i32 {
            for dx in 0..w as i32 {
                data.push(self.get_clamped(x0 + dx, y0 + dy));
            }
        }
        Self {
            width: w,
            height: h,
            data,
        }
    }
}
