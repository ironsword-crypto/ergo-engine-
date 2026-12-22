#version 450
// Ergo GPU lane — MXFP4 matvec for one routed expert matrix,
// reproducing model::expert_compute's accumulation exactly.
//
// The CPU dequantizes each packed row (32-element blocks: one
// E8M0 scale byte + 16 packed bytes of E2M1 nibbles) and runs a
// strict f32 chain per output row: acc += w[j] * x[j], j
// ascending. This kernel does the same, element for element:
//   * E2M1 magnitudes are the CPU table's exact constants.
//   * The E8M0 scale is built by BITS (exponent field = the
//     byte), never by exp2(): for byte b in 1..254 the scale is
//     exactly 2^(b-127); byte 0 is 2^-127 (subnormal, mantissa
//     bit 22); byte 0xFF is a quiet NaN, as the CPU's table has
//     it. Dequant is therefore exact — the product of an exact
//     magnitude and an exact power of two.
//   * `precise` on the accumulator forbids FMA contraction, so
//     each multiply and each add rounds separately, as on CPU.
// apply_relu2 mirrors expert_compute's up-projection epilogue.
layout(local_size_x = 128) in;

layout(set = 0, binding = 0) readonly buffer Packed { uint packed[]; };
layout(set = 0, binding = 1) readonly buffer Scales { uint scales[]; };
layout(set = 0, binding = 2) readonly buffer Xbuf { float xv[]; };
layout(set = 0, binding = 3) buffer Outbuf { float outv[]; };
layout(set = 0, binding = 4) uniform Params {
    uint in_dim;
    uint out_rows;
    uint apply_relu2;
    uint packed_words_per_row;
};

float e2m1_mag(uint code) {
    if (code == 0u) return 0.0;
    if (code == 1u) return 0.5;
    if (code == 2u) return 1.0;
    if (code == 3u) return 1.5;
    if (code == 4u) return 2.0;
    if (code == 5u) return 3.0;
    if (code == 6u) return 4.0;
    return 6.0;
}

float e8m0_scale(uint b) {
    if (b == 255u) return uintBitsToFloat(0x7fc00000u);
    if (b == 0u) return uintBitsToFloat(0x00400000u);
    return uintBitsToFloat(b << 23u);
}

void main() {
    uint r = gl_GlobalInvocationID.x;
    if (r >= out_rows) return;
    uint blocks = in_dim / 32u;
    uint packed_per_row = in_dim / 2u;      // bytes
    uint scales_per_row = blocks;           // bytes
    precise float acc = 0.0;
    for (uint blk = 0u; blk < blocks; blk++) {
        uint sidx = r * scales_per_row + blk;
        uint sword = scales[sidx >> 2u];
        float scale = e8m0_scale((sword >> (8u * (sidx & 3u))) & 0xffu);
        uint byte0 = r * packed_per_row + blk * 16u;
        for (uint hb = 0u; hb < 16u; hb++) {
            uint bidx = byte0 + hb;
            uint pword = packed[bidx >> 2u];
            uint bytev = (pword >> (8u * (bidx & 3u))) & 0xffu;
            uint j = blk * 32u + hb * 2u;
            float w0 = e2m1_mag(bytev & 7u);
            if ((bytev & 8u) != 0u) w0 = -w0;
            acc += (w0 * scale) * xv[j];
            float w1 = e2m1_mag((bytev >> 4u) & 7u);
            if ((bytev & 128u) != 0u) w1 = -w1;
            acc += (w1 * scale) * xv[j + 1u];
        }
    }
    float v = acc;
    if (apply_relu2 != 0u) {
        float m = max(v, 0.0);
        v = m * m;
    }
    outv[r] = v;
}
