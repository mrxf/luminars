//! BiSeNet (CelebAMask-HQ 19-class face parsing) pre- and post-processing.
//!
//! Converts linear-light proxy images into ImageNet-normalized NCHW/NHWC tensors and
//! decodes 19-class logits via numerically-stable Softmax into soft commercial masks
//! (`skin_mask`, `hair_mask`, `eye_mask`, `teeth_mask`) plus a tight face bounding box for 2-stage
//! FaceMesh ROI cropping.

use crate::mask_ops::guided_filter;
use luminars_core::color::linear_to_srgb;
use luminars_core::{LinearImage, LuminarsError, MaskBuffer, NormalizedRect, Result};

/// Standard CelebAMask-HQ / `face-parsing.PyTorch` 19-class index mapping.
#[repr(usize)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CelebAClass {
    Background = 0,
    Skin = 1,
    LeftBrow = 2,
    RightBrow = 3,
    LeftEye = 4,
    RightEye = 5,
    EyeGlasses = 6,
    LeftEar = 7,
    RightEar = 8,
    EarRing = 9,
    Nose = 10,
    MouthInterior = 11,
    UpperLip = 12,
    LowerLip = 13,
    Neck = 14,
    Necklace = 15,
    Cloth = 16,
    Hair = 17,
    Hat = 18,
}

pub const BISENET_NUM_CLASSES: usize = 19;

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Tensor memory layout expected by an ONNX vision model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorLayout {
    Nchw,
    Nhwc,
}

/// Decoded soft semantic masks from a BiSeNet face-parsing forward pass.
#[derive(Debug, Clone)]
pub struct BiSeNetMasks {
    /// Skin probability `[0, 1]` (skin + nose + neck + attenuated ears; excludes eyes/brows/lips/hair).
    pub skin_mask: MaskBuffer,
    /// Soft class 17 probability. Binary skin-only models cannot supply hair.
    pub hair_mask: Option<MaskBuffer>,
    /// Combined left/right eye sclera/iris mask `[0, 1]`.
    pub eye_mask: MaskBuffer,
    /// Inner mouth / teeth region mask `[0, 1]`.
    pub teeth_mask: MaskBuffer,
    /// Upper + lower lip mask `[0, 1]`.
    pub lip_mask: MaskBuffer,
    /// Tight normalized face bounding box derived from facial classes (for FaceMesh ROI crop).
    pub face_bbox: Option<NormalizedRect>,
}

/// Preprocess a linear proxy image into an ImageNet-normalized `f32` buffer for BiSeNet.
///
/// Output length is `3 * input_h * input_w` in either NCHW `[1, 3, H, W]` or NHWC `[1, H, W, 3]`.
pub fn preprocess_bisenet(
    proxy: &LinearImage,
    input_w: u32,
    input_h: u32,
    layout: TensorLayout,
) -> Result<Vec<f32>> {
    let resized = if proxy.width == input_w && proxy.height == input_h {
        proxy.clone()
    } else {
        proxy.resize(input_w, input_h)?
    };

    let hw = (input_w as usize) * (input_h as usize);
    let mut tensor = vec![0.0f32; 3 * hw];

    match layout {
        TensorLayout::Nchw => {
            for (idx, px) in resized.pixels.iter().enumerate() {
                let r = (linear_to_srgb(px[0]) - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
                let g = (linear_to_srgb(px[1]) - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
                let b = (linear_to_srgb(px[2]) - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
                tensor[idx] = r;
                tensor[hw + idx] = g;
                tensor[2 * hw + idx] = b;
            }
        }
        TensorLayout::Nhwc => {
            for (idx, px) in resized.pixels.iter().enumerate() {
                let base = idx * 3;
                tensor[base] = (linear_to_srgb(px[0]) - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
                tensor[base + 1] = (linear_to_srgb(px[1]) - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
                tensor[base + 2] = (linear_to_srgb(px[2]) - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
            }
        }
    }

    Ok(tensor)
}

/// Post-process BiSeNet logits into edge-refined soft masks aligned with `proxy`.
///
/// Supports both NCHW (`[1, C, H, W]`) and NHWC (`[1, H, W, C]`) logit layouts with `C >= 19`
/// (or gracefully degrades if a custom slim skin-only model has `C == 2`).
pub fn postprocess_bisenet(
    logits: &[f32],
    num_classes: usize,
    out_w: u32,
    out_h: u32,
    layout: TensorLayout,
    proxy: &LinearImage,
) -> Result<BiSeNetMasks> {
    let hw = (out_w as usize) * (out_h as usize);
    if hw == 0 || (num_classes != 2 && num_classes < BISENET_NUM_CLASSES) || logits.len() < num_classes * hw {
        return Err(LuminarsError::Vision(format!(
            "unexpected BiSeNet logits shape: classes={num_classes}, out={out_w}x{out_h}, len={}",
            logits.len()
        )));
    }

    let mut hair_raw = vec![0.0f32; hw];
    let mut skin_raw = vec![0.0f32; hw];
    let mut eye_raw = vec![0.0f32; hw];
    let mut teeth_raw = vec![0.0f32; hw];
    let mut lip_raw = vec![0.0f32; hw];

    // Face bounding box accumulator in model output pixel coordinates
    let mut min_x = out_w;
    let mut min_y = out_h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut face_pixels = 0usize;

    let mut probs = vec![0.0f32; num_classes];

    for y in 0..out_h as usize {
        for x in 0..out_w as usize {
            let idx = y * out_w as usize + x;

            // Numerically-stable softmax across classes for pixel (x, y)
            let mut max_logit = f32::NEG_INFINITY;
            for c in 0..num_classes {
                let v = match layout {
                    TensorLayout::Nchw => logits[c * hw + idx],
                    TensorLayout::Nhwc => logits[idx * num_classes + c],
                };
                if v > max_logit {
                    max_logit = v;
                }
                probs[c] = v;
            }
            let mut sum_exp = 0.0f32;
            for p in &mut probs {
                *p = (*p - max_logit).exp();
                sum_exp += *p;
            }
            let inv_sum = 1.0 / sum_exp.max(1e-12);
            for p in &mut probs {
                *p *= inv_sum;
            }

            if num_classes >= BISENET_NUM_CLASSES {
                hair_raw[idx] = probs[CelebAClass::Hair as usize];
                let p_skin = probs[CelebAClass::Skin as usize];
                let p_nose = probs[CelebAClass::Nose as usize];
                let p_neck = probs[CelebAClass::Neck as usize];
                let p_ears = probs[CelebAClass::LeftEar as usize]
                    + probs[CelebAClass::RightEar as usize];
                let p_eyes = probs[CelebAClass::LeftEye as usize]
                    + probs[CelebAClass::RightEye as usize];
                let p_brows = probs[CelebAClass::LeftBrow as usize]
                    + probs[CelebAClass::RightBrow as usize];
                let p_lips = probs[CelebAClass::UpperLip as usize]
                    + probs[CelebAClass::LowerLip as usize];
                let p_mouth = probs[CelebAClass::MouthInterior as usize];

                // Commercial skin mask: face skin + nose + neck + gently attenuated ears
                let features = p_eyes + p_brows + p_lips + p_mouth
                    + probs[CelebAClass::EyeGlasses as usize];
                let keep = (1.0 - 2.0 * features).clamp(0.0, 1.0);
                skin_raw[idx] = (p_skin + p_nose + p_neck + 0.5 * p_ears).clamp(0.0, 1.0) * keep;
                eye_raw[idx] = p_eyes.clamp(0.0, 1.0);
                teeth_raw[idx] = p_mouth.clamp(0.0, 1.0);
                lip_raw[idx] = p_lips.clamp(0.0, 1.0);

                // Core face region (excludes neck/hair/cloth) for accurate FaceMesh ROI crop
                let core_face = p_skin + p_nose + p_eyes + p_brows + p_lips + p_mouth;
                if core_face > 0.5 {
                    let xu = x as u32;
                    let yu = y as u32;
                    min_x = min_x.min(xu);
                    min_y = min_y.min(yu);
                    max_x = max_x.max(xu);
                    max_y = max_y.max(yu);
                    face_pixels += 1;
                }
            } else {
                // Binary 2-class fallback: class 1 = foreground skin
                skin_raw[idx] = probs[1].clamp(0.0, 1.0);
                if probs[1] > 0.5 {
                    min_x = min_x.min(x as u32);
                    min_y = min_y.min(y as u32);
                    max_x = max_x.max(x as u32);
                    max_y = max_y.max(y as u32);
                    face_pixels += 1;
                }
            }
        }
    }

    let face_bbox = if face_pixels >= (hw / 400).max(16) && max_x > min_x && max_y > min_y {
        Some(NormalizedRect {
            x: min_x as f32 / out_w as f32,
            y: min_y as f32 / out_h as f32,
            width: (max_x - min_x + 1) as f32 / out_w as f32,
            height: (max_y - min_y + 1) as f32 / out_h as f32,
        })
    } else {
        None
    };

    let skin_buf = MaskBuffer {
        width: out_w,
        height: out_h,
        data: skin_raw,
    }
    .resize_bilinear(proxy.width, proxy.height)?;
    let eye_buf = MaskBuffer {
        width: out_w,
        height: out_h,
        data: eye_raw,
    }
    .resize_bilinear(proxy.width, proxy.height)?;
    let teeth_buf = MaskBuffer {
        width: out_w,
        height: out_h,
        data: teeth_raw,
    }
    .resize_bilinear(proxy.width, proxy.height)?;
    let lip_buf = MaskBuffer {
        width: out_w,
        height: out_h,
        data: lip_raw,
    }
    .resize_bilinear(proxy.width, proxy.height)?;

    // Edge-snap semantic masks against proxy luminance via O(N) Guided Filter
    let guidance = proxy.to_luma_mask();
    let radius = ((proxy.short_edge() as f32 * 0.012).round() as usize).clamp(2, 12);
    let fine_radius = ((proxy.short_edge() as f32 * 0.006).round() as usize).clamp(1, 6);
    let mut skin_mask = guided_filter(&guidance, &skin_buf, radius, 1.5e-3)?;
    // Keep high-confidence exclusions even if adjacent skin has the same luma.
    for (sw, raw) in skin_mask.data.iter_mut().zip(&skin_buf.data) {
        *sw = sw.min(*raw);
    }
    let eye_mask = guided_filter(&guidance, &eye_buf, fine_radius, 1e-3)?;
    let teeth_mask = guided_filter(&guidance, &teeth_buf, fine_radius, 1e-3)?;
    let lip_mask = guided_filter(&guidance, &lip_buf, fine_radius, 1e-3)?;

    // A single confident pixel should not enable a whole-frame dye operation.
    let support = hair_raw.iter().filter(|&&p| p >= 0.65).count();
    let hair_mask = if support >= (hw / 2000).max(1) {
        Some(
            MaskBuffer {
                width: out_w,
                height: out_h,
                data: hair_raw,
            }
            .resize_bilinear(proxy.width, proxy.height)?,
        )
    } else {
        None
    };

    Ok(BiSeNetMasks {
        hair_mask,
        skin_mask,
        eye_mask,
        teeth_mask,
        lip_mask,
        face_bbox,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_17_is_hair_and_binary_skin_is_not_hair() {
        let proxy = LinearImage::new(16, 16).unwrap();
        for layout in [TensorLayout::Nchw, TensorLayout::Nhwc] {
            let mut logits = vec![-9.0; 19 * 256];
            for i in 0..256 {
                let class = if i < 128 { 17 } else { 18 };
                logits[match layout {
                    TensorLayout::Nchw => class * 256 + i,
                    TensorLayout::Nhwc => i * 19 + class,
                }] = 9.0;
            }
            let m = postprocess_bisenet(&logits, 19, 16, 16, layout, &proxy).unwrap();
            let hair = m.hair_mask.unwrap();
            assert!(hair.data[127] > 0.99 && hair.data[128] < 1e-5);
            assert!(postprocess_bisenet(&[0.; 512], 2, 16, 16, layout, &proxy)
                .unwrap().hair_mask.is_none());
        }
    }

    #[test]
    fn semantic_exclusions_survive_equal_luminance_in_both_layouts() {
        let proxy = LinearImage::new(16, 16).unwrap();
        let classes = [
            CelebAClass::LeftEye, CelebAClass::RightBrow, CelebAClass::UpperLip,
            CelebAClass::LowerLip, CelebAClass::MouthInterior, CelebAClass::EyeGlasses,
        ];
        for layout in [TensorLayout::Nchw, TensorLayout::Nhwc] {
            let mut logits = vec![-9.0; 256 * BISENET_NUM_CLASSES];
            for i in 0usize..256 {
                let class = match i.checked_sub(132).and_then(|j| classes.get(j)) {
                    Some(c) => *c as usize,
                    None => CelebAClass::Skin as usize,
                };
                let index = match layout {
                    TensorLayout::Nchw => class * 256 + i,
                    TensorLayout::Nhwc => i * BISENET_NUM_CLASSES + class,
                };
                logits[index] = 9.0;
            }
            let m = postprocess_bisenet(&logits, BISENET_NUM_CLASSES, 16, 16, layout, &proxy).unwrap();
            assert!(m.skin_mask.data[0] > 0.99);
            assert!(m.skin_mask.data[132..138].iter().all(|sw| *sw < 1e-5));
        }
    }

    #[test]
    fn bisenet_softmax_separates_skin_eyes_and_teeth() {
        // Create proxy with distinct luminance regions so Guided Filter snaps cleanly to edges
        let mut proxy = LinearImage::new(16, 16).unwrap();
        for y in 0..16u32 {
            for x in 0..16u32 {
                let gx = x / 2;
                let gy = y / 2;
                let luma = if (2..6).contains(&gx) && (2..6).contains(&gy) {
                    if gx == 3 && gy == 3 {
                        0.85 // bright eye sclera
                    } else if gx == 4 && gy == 5 {
                        0.92 // bright teeth
                    } else {
                        0.35 // skin tone
                    }
                } else {
                    0.05 // dark background
                };
                proxy.pixels[(y * 16 + x) as usize] = [luma, luma, luma, 1.0];
            }
        }

        let w = 8u32;
        let h = 8u32;
        let hw = (w * h) as usize;
        let mut logits = vec![-6.0f32; BISENET_NUM_CLASSES * hw];

        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = y * w as usize + x;
                let class = if (2..6).contains(&x) && (2..6).contains(&y) {
                    if x == 3 && y == 3 {
                        CelebAClass::LeftEye as usize
                    } else if x == 4 && y == 5 {
                        CelebAClass::MouthInterior as usize
                    } else {
                        CelebAClass::Skin as usize
                    }
                } else {
                    CelebAClass::Background as usize
                };
                logits[class * hw + idx] = 6.0;
            }
        }

        let masks =
            postprocess_bisenet(&logits, BISENET_NUM_CLASSES, w, h, TensorLayout::Nchw, &proxy)
                .unwrap();

        assert!(masks.face_bbox.is_some());
        let bbox = masks.face_bbox.unwrap();
        assert!((bbox.x - 0.25).abs() < 0.05);
        assert!((bbox.width - 0.5).abs() < 0.05);

        let max_skin = masks.skin_mask.data.iter().copied().fold(0.0f32, f32::max);
        let max_eye = masks.eye_mask.data.iter().copied().fold(0.0f32, f32::max);
        let max_teeth = masks.teeth_mask.data.iter().copied().fold(0.0f32, f32::max);
        assert!(max_skin > 0.7, "expected high skin probability, got {max_skin}");
        assert!(max_eye > 0.4, "expected eye signal, got {max_eye}");
        assert!(max_teeth > 0.4, "expected teeth signal, got {max_teeth}");
    }
}
