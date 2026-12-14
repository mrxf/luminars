//! Tile scheduler with halo overlap for bounded-memory 60MP+ rendering.
//!
//! Avoids GPU `max_texture_dimension_2d` panics (e.g., 8192px limits vs 9504x6336 60MP sensors)
//! and caps peak VRAM/RAM while guaranteeing zero seam artifacts across tile boundaries.

/// Describes a single render tile in full-image pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileSpec {
    /// Destination core rectangle (without halo).
    pub dst_x: u32,
    pub dst_y: u32,
    pub dst_w: u32,
    pub dst_h: u32,
    /// Padded source extraction rectangle (may extend outside image bounds; clamped on read).
    pub src_x: i32,
    pub src_y: i32,
    pub src_w: u32,
    pub src_h: u32,
    /// Offset of the valid core region inside the padded tile buffer.
    pub pad_left: u32,
    pub pad_top: u32,
}

/// Partition an image of `(width, height)` into tiles of at most `tile_size x tile_size`
/// with a spatial filter halo of `halo` pixels on each side.
pub fn plan_tiles(width: u32, height: u32, tile_size: u32, halo: u32) -> Vec<TileSpec> {
    let tile_size = tile_size.max(64);
    let mut tiles = Vec::new();

    let mut y = 0u32;
    while y < height {
        let dst_h = (height - y).min(tile_size);
        let mut x = 0u32;
        while x < width {
            let dst_w = (width - x).min(tile_size);
            tiles.push(TileSpec {
                dst_x: x,
                dst_y: y,
                dst_w,
                dst_h,
                src_x: x as i32 - halo as i32,
                src_y: y as i32 - halo as i32,
                src_w: dst_w + halo * 2,
                src_h: dst_h + halo * 2,
                pad_left: halo,
                pad_top: halo,
            });
            x += dst_w;
        }
        y += dst_h;
    }

    tiles
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_60mp_image_exactly() {
        let w = 9504u32;
        let h = 6336u32;
        let tiles = plan_tiles(w, h, 2048, 32);
        let covered_area: u64 = tiles.iter().map(|t| t.dst_w as u64 * t.dst_h as u64).sum();
        assert_eq!(covered_area, w as u64 * h as u64);
        assert!(tiles.iter().all(|t| t.dst_w <= 2048 && t.dst_h <= 2048));
    }
}
