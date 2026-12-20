//! MXFP4 dequantization — the hands that lift Ergo's weights off the disk.
//!
//! MXFP4 (OCP Microscaling FP4) stores 32 elements per block: 16 packed
//! bytes of E2M1 values (two 4-bit elements per byte) and one E8M0 scale
//! byte shared by the block. Ergo's 626 GB checkpoint is in this format.
//!
//! This module works block by block into caller-provided buffers, so the
//! streaming reader never needs a whole tensor in memory — the memory law
//! applies at the kernel level, not just the cache level.
//!
//! Nibble order within a packed byte (low nibble = first element) follows
//! the common OCP/GGUF packing; it is asserted in tests as implemented and
//! will be re-verified against the real checkpoint at the reader stage.

/// The 8 magnitudes of E2M1 (1 sign bit, 2 exponent bits, 1 mantissa bit).
const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Decode one 4-bit E2M1 value.
pub fn e2m1_value(nibble: u8) -> f32 {
    let mag = E2M1_MAGNITUDES[(nibble & 0x07) as usize];
    if nibble & 0x08 != 0 {
        -mag
    } else {
        mag
    }
}

/// Decode one E8M0 scale byte: a pure power of two, `2^(byte - 127)`.
/// Byte 0xFF is the OCP NaN encoding and yields NaN.
pub fn e8m0_scale(byte: u8) -> f32 {
    if byte == 0xFF {
        f32::NAN
    } else {
        f32::exp2(byte as f32 - 127.0)
    }
}

/// Elements per MXFP4 block.
pub const BLOCK_ELEMS: usize = 32;
/// Packed bytes per MXFP4 block.
pub const BLOCK_BYTES: usize = 16;

/// Dequantize one block of 32 elements into `out`.
pub fn dequantize_block(packed: &[u8; BLOCK_BYTES], scale_byte: u8, out: &mut [f32; BLOCK_ELEMS]) {
    let scale = e8m0_scale(scale_byte);
    for i in 0..BLOCK_ELEMS {
        let byte = packed[i / 2];
        let nibble = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
        out[i] = e2m1_value(nibble) * scale;
    }
}

/// Dequantize a whole tensor's worth of blocks.
///
/// `packed.len()` must be `16 * scales.len()`. Returns the element count
/// written. The streaming reader calls [`dequantize_block`] directly; this
/// helper exists for tests and small tensors.
pub fn dequantize(packed: &[u8], scales: &[u8], out: &mut [f32]) -> Result<usize, String> {
    if packed.len() != scales.len() * BLOCK_BYTES {
        return Err(format!(
            "packed length {} does not match {} scale blocks",
            packed.len(),
            scales.len()
        ));
    }
    if out.len() < scales.len() * BLOCK_ELEMS {
        return Err(format!(
            "output buffer {} too small for {} elements",
            out.len(),
            scales.len() * BLOCK_ELEMS
        ));
    }
    let mut block = [0u8; BLOCK_BYTES];
    let mut elems = [0f32; BLOCK_ELEMS];
    for (b, &scale) in scales.iter().enumerate() {
        block.copy_from_slice(&packed[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES]);
        dequantize_block(&block, scale, &mut elems);
        out[b * BLOCK_ELEMS..(b + 1) * BLOCK_ELEMS].copy_from_slice(&elems);
    }
    Ok(scales.len() * BLOCK_ELEMS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e2m1_table() {
        assert_eq!(e2m1_value(0b0000), 0.0);
        assert_eq!(e2m1_value(0b0001), 0.5);
        assert_eq!(e2m1_value(0b0010), 1.0);
        assert_eq!(e2m1_value(0b0011), 1.5);
        assert_eq!(e2m1_value(0b0100), 2.0);
        assert_eq!(e2m1_value(0b0101), 3.0);
        assert_eq!(e2m1_value(0b0110), 4.0);
        assert_eq!(e2m1_value(0b0111), 6.0);
        assert_eq!(e2m1_value(0b1111), -6.0);
        assert_eq!(e2m1_value(0b1001), -0.5);
    }

    #[test]
    fn e8m0_scales() {
        assert_eq!(e8m0_scale(127), 1.0);
        assert_eq!(e8m0_scale(128), 2.0);
        assert_eq!(e8m0_scale(126), 0.5);
        assert_eq!(e8m0_scale(130), 8.0);
        assert!(e8m0_scale(0xFF).is_nan());
    }

    #[test]
    fn block_round_trip_by_hand() {
        // First byte 0x10: low nibble 0 -> 0.0, high nibble 1 -> 0.5.
        // Second byte 0xFE: low nibble 0xE -> -4.0, high nibble 0xF -> -6.0.
        let mut packed = [0u8; BLOCK_BYTES];
        packed[0] = 0x10;
        packed[1] = 0xFE;
        let mut out = [0f32; BLOCK_ELEMS];
        dequantize_block(&packed, 127, &mut out); // scale 1.0
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 0.5);
        assert_eq!(out[2], -4.0);
        assert_eq!(out[3], -6.0);
        assert!(out[4..].iter().all(|&v| v == 0.0));

        // Same block at scale byte 129 (x4): values quadruple.
        dequantize_block(&packed, 129, &mut out);
        assert_eq!(out[1], 2.0);
        assert_eq!(out[3], -24.0);
    }

    #[test]
    fn nan_scale_poisons_block() {
        let packed = [0x77u8; BLOCK_BYTES];
        let mut out = [0f32; BLOCK_ELEMS];
        dequantize_block(&packed, 0xFF, &mut out);
        assert!(out.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn tensor_level_checks_lengths() {
        let packed = [0u8; BLOCK_BYTES * 2];
        let scales = [127u8, 127];
        let mut out = [0f32; BLOCK_ELEMS * 2];
        assert_eq!(dequantize(&packed, &scales, &mut out), Ok(64));
        assert!(dequantize(&packed[..BLOCK_BYTES], &scales, &mut out).is_err());
        let mut small = [0f32; 8];
        assert!(dequantize(&packed, &scales, &mut small).is_err());
    }
}
