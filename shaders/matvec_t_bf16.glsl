#version 450
// Ergo GPU lane — BF16 matvec over a TRANSPOSED matrix
// (W stored [in_dim, out_dim] row-major), reproducing
// model::matvec_bf16_t's accumulation exactly.
//
// The CPU splits the input rows across `threads` slices
// (slice_rows = ceil(in_dim / threads)); each thread accumulates
// its slice's rows, in ascending order, into a private partial
// vector; the partials are then joined in slice order on CPU.
// This kernel computes exactly those slice partials: invocation
// (o, s) owns output o of slice s and walks the slice's input
// rows in the same ascending order, with `precise` forbidding
// the FMA contraction that would change the rounding. The join
// stays on CPU, in the engine's own code, so the only thing the
// GPU must prove is the partials — bitwise.
layout(local_size_x = 128, local_size_y = 1) in;

layout(set = 0, binding = 0) readonly buffer Weights { uint weights[]; };
layout(set = 0, binding = 1) readonly buffer Xbuf { float xv[]; };
layout(set = 0, binding = 2) buffer Partials { float partials[]; };
layout(set = 0, binding = 3) uniform Params {
    uint in_dim;
    uint out_dim;
    uint slice_rows;
    uint n_slices;
};

void main() {
    uint o = gl_GlobalInvocationID.x;
    if (o >= out_dim) return;
    uint s = gl_GlobalInvocationID.y;
    if (s >= n_slices) return;
    uint i0 = s * slice_rows;
    uint i1 = min(i0 + slice_rows, in_dim);
    precise float acc = 0.0;
    for (uint i = i0; i < i1; i++) {
        uint idx = i * out_dim + o;
        uint word = weights[idx >> 1];
        uint h = ((idx & 1u) == 0u) ? (word & 0xffffu) : (word >> 16);
        float w = uintBitsToFloat(h << 16);
        acc += w * xv[i];
    }
    partials[s * out_dim + o] = acc;
}
