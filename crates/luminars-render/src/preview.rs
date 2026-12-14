//! Visual feedback utilities for VLM agents (Before/After comparison strips).

use luminars_core::{LinearImage, LuminarsError, Result};

/// Compose a side-by-side `Before | After` comparison image with a thin neutral divider.
///
/// Designed for multimodal AI agents inspecting preview outputs to verify natural skin
/// texture, color balance, and absence of background warp distortion.
pub fn compose_before_after(before: &LinearImage, after: &LinearImage) -> Result<LinearImage> {
    if before.width != after.width || before.height != after.height {
        return Err(LuminarsError::InvalidDimensions {
            width: after.width,
            height: after.height,
        });
    }

    let divider_w = 4u32;
    let out_w = before.width * 2 + divider_w;
    let out_h = before.height;
    let mut out = LinearImage::new(out_w, out_h)?;

    let divider_px = [0.75f32, 0.75, 0.75, 1.0];
    for y in 0..out_h as usize {
        let out_row = y * out_w as usize;
        let in_row = y * before.width as usize;

        out.pixels[out_row..out_row + before.width as usize]
            .copy_from_slice(&before.pixels[in_row..in_row + before.width as usize]);

        for dx in 0..divider_w as usize {
            out.pixels[out_row + before.width as usize + dx] = divider_px;
        }

        let right_off = out_row + before.width as usize + divider_w as usize;
        out.pixels[right_off..right_off + after.width as usize]
            .copy_from_slice(&after.pixels[in_row..in_row + after.width as usize]);
    }

    Ok(out)
}
