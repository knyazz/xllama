// Experimental four-column prefill, opt-in; see docs/gguf-gpu-decode.md.
// ggml backend d3d12: Q6_K x q8_K matmul (decode and per-column prefill).
// block_q6_K = { uint8 ql[128]; uint8 qh[64]; int8 scales[16]; half d; } = 210 B.
// dequantize_row_q6_K: per 128-element half v (ql += 64v, qh += 32v, sc += 8v),
// for l in 0..31 with is = l/16:
//   y[l]    = d*sc[is+0] * ((ql[l]    & 0xF) | ((qh[l]>>0)&3)<<4) - 32)
//   y[l+32] = d*sc[is+2] * ((ql[l+32] & 0xF) | ((qh[l]>>2)&3)<<4) - 32)
//   y[l+64] = d*sc[is+4] * ((ql[l]    >> 4 ) | ((qh[l]>>4)&3)<<4) - 32)
//   y[l+96] = d*sc[is+6] * ((ql[l+32] >> 4 ) | ((qh[l]>>6)&3)<<4) - 32)
// Thread itid: v = itid/8, l0 = 4*(itid%8), l = l0..l0+3 (Vulkan mul_mat_vec_q6_k).
// Per super-block, like ggml_vec_dot_q6_K_q8_K: (d * d_y) * sum(sc * (q6 - 32) * q8);
// Bias each byte before subtracting so no borrow crosses a byte boundary.

#include "ggml_d3d12_multicolumn.hlsli"

// Four 6-bit values (0..63) packed one per byte.
uint q6pack(uint ql, uint qh, uint ql_shift, uint qh_shift) {
    const uint u = ((ql >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_shift) & 0x03030303u) << 4);
    return ((u | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}

int sbyte(uint word, uint i) {
    return asint(((word >> (8u * i)) & 0xffu) << 24) >> 24;
}

#define STRIPES (NUM_THREADS / 8)
groupshared float2 tile[8][NUM_THREADS];
groupshared float partial[NUM_COLS][NUM_ROWS][STRIPES];

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row0 = gid.x * NUM_ROWS;
    const uint col0 = gid.y * NUM_COLS;
    const uint ix = tid >> 4;
    const uint itid = tid & 15u;
    const uint v = itid >> 3;
    const uint l0 = 4u * (itid & 7u);
    const uint is = l0 >> 4;
    const uint e = 128u * v + l0;

    float acc[NUM_COLS][NUM_ROWS];
    [unroll]
    for (uint c = 0; c < NUM_COLS; ++c)
        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r)
            acc[c][r] = 0.0;

    for (uint blk = ix; blk < nchunk; blk += IN_FLIGHT) {

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
            const uint bb = row * w_row_bytes + blk * 210u;
            const uint ql_a = ld32(bb + 64u * v + l0);
            const uint ql_b = ld32(bb + 64u * v + 32u + l0);
            const uint qh = ld32(bb + 128u + 32u * v + l0);
            const uint sc0 = ld32(bb + 192u + 8u * v);      // sc[8v+0..3]
            const uint sc1 = ld32(bb + 192u + 8u * v + 4u); // sc[8v+4..7]
            const float d = f16tof32(ld16(bb + 208u));
            [unroll]
            for (uint c = 0; c < NUM_COLS; ++c) {
                const uint col = min(col0 + c, ncols - 1u);
                const uint xb = col * x_stride + blk * 292u;
                const float dy = asfloat(X.Load(xb));
                const uint x1 = X.Load(xb + 4u + e);
                const uint x2 = X.Load(xb + 4u + e + 32u);
                const uint x3 = X.Load(xb + 4u + e + 64u);
                const uint x4 = X.Load(xb + 4u + e + 96u);
                const int t = sbyte(sc0, is) * (dot4(q6pack(ql_a, qh, 0u, 0u), x1)) +
                              sbyte(sc0, is + 2u) * (dot4(q6pack(ql_b, qh, 0u, 2u), x2)) +
                              sbyte(sc1, is) * (dot4(q6pack(ql_a, qh, 4u, 4u), x3)) +
                              sbyte(sc1, is + 2u) * (dot4(q6pack(ql_b, qh, 4u, 6u), x4));
                acc[c][r] += (d * dy) * (float)t;
            }
        }
    }
    // Two pairs of rows per column. Preserve the descending-stride addition tree.
    [unroll]
    for (uint c = 0; c < NUM_COLS; ++c) {
        tile[c * 2][tid] = float2(acc[c][0], acc[c][1]);
        tile[c * 2 + 1][tid] = float2(acc[c][2], acc[c][3]);
    }
    GroupMemoryBarrierWithGroupSync();
    const uint pairId = tid / STRIPES;
    const uint stripe = tid % STRIPES;
    float2 pairs[4];
    [unroll]
    for (uint j = 0; j < 4; ++j) {
        const uint t = stripe + j * STRIPES;
        pairs[j] = tile[pairId][t] + tile[pairId][t + NUM_THREADS / 2];
    }
    const float2 sum = (pairs[0] + pairs[2]) + (pairs[1] + pairs[3]);
    const uint rowPair = (pairId & 1u) * 2u;
    partial[pairId / 2][rowPair][stripe] = sum.x;
    partial[pairId / 2][rowPair + 1][stripe] = sum.y;
    GroupMemoryBarrierWithGroupSync();
    // Each writer completes one scalar tree. No cross-wave lane assumptions.
    if (tid < NUM_COLS * NUM_ROWS) {
        const uint c = tid / NUM_ROWS;
        const uint r = tid % NUM_ROWS;
        float values[STRIPES];
        [unroll]
        for (uint j = 0; j < STRIPES; ++j)
            values[j] = partial[c][j][r];
        [unroll]
        for (uint step = STRIPES / 2; step > 0; step >>= 1) {
            [unroll]
            for (uint j = 0; j < step; ++j)
                values[j] += values[j + step];
        }
        if (col0 + c < ncols && row0 + r < n)
            Y[(col0 + c) * y_stride + row0 + r] = values[0];
    }
}
