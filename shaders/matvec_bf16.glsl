#version 450
// Ergo GPU lane — BF16 matvec with contraction disabled.
//
// The CPU path computes each output row as a strict sequence of
// separately-rounded operations: p = fl(w * x); acc = fl(acc + p).
// A GPU compiler left to itself contracts the multiply into the
// add (FMA — one rounding), which is faster and WRONG for this
// lane: the lane carries traffic only where it reproduces the
// CPU path bit-for-bit. The `precise` qualifier on the
// accumulator is GLSL's mechanism for forbidding that
// contraction (it emits SPIR-V NoContraction on the operations
// that feed it). Measured verdict lives in PORT-PLAN.md (M1).
layout(local_size_x = 64) in;

layout(set = 0, binding = 0) readonly buffer Weights { uint weights[]; };
layout(set = 0, binding = 1) readonly buffer Xbuf { float xv[]; };
layout(set = 0, binding = 2) buffer Outbuf { float outv[]; };
layout(set = 0, binding = 3) uniform Params {
    uint out_base_row;
    uint rows_in_chunk;
    uint cols;
    uint words_per_row;
};

void main() {
    uint row = gl_GlobalInvocationID.x;
    if (row >= rows_in_chunk) return;
    precise float acc = 0.0;
    uint base = row * words_per_row;
    for (uint j = 0; j < cols; j++) {
        uint word = weights[base + (j >> 1)];
        uint h = ((j & 1u) == 0u) ? (word & 0xffffu) : (word >> 16);
        float w = uintBitsToFloat(h << 16);
        acc += w * xv[j];
    }
    outv[out_base_row + row] = acc;
}
