// Experimental four-column prefill, opt-in; see docs/gguf-gpu-decode.md.
// ggml backend d3d12: Q4_K x q8_K matmul (decode and per-column prefill).
// Lane mapping of shaders/gpugemv_q4k_rows.hlsl (H6.3) plus tensor strides and
// the column index. block_q4_K = 144 B; block_q8_K = { float d; int8 qs[256];
// int16 bsums[16]; } = 292 B, both 4-byte aligned. Per super-block, like
// ggml_vec_dot_q4_K_q8_K: (d * d_y) * sum(sc * q4 * q8) - (dmin * d_y) * sum(m * q8).

#include "ggml_d3d12_multicolumn.hlsli"

#define STRIPES (NUM_THREADS / 8)
groupshared float2 tile[8][NUM_THREADS];
groupshared float partial[NUM_COLS][NUM_ROWS][STRIPES];

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row0 = gid.x * NUM_ROWS;
    const uint col0 = gid.y * NUM_COLS;
    const uint ix = tid >> 4;
    const uint itid = tid & 15u;
    const uint il = itid >> 2;
    const uint ir = itid & 3u;
    const uint qs_byte = 16u + il * 32u + ir * 8u;
    const uint e_lo = il * 64u + ir * 8u;
    const uint e_hi = e_lo + 32u;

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
            const uint bb = row * w_row_bytes + blk * 144u;
            const uint4 hdr = W.Load4(bb);
            const uint2 q = W.Load2(bb + qs_byte);

            const float d = f16tof32(hdr.x & 0xffffu);
            const float dmin = f16tof32(hdr.x >> 16);
            // Decode a pair of adjacent six-bit scales and minima together.
            const uint shift = (il & 1u) * 16u;
            const uint a = hdr.y >> shift;
            const uint b = hdr.z >> shift;
            const uint h = hdr.w >> shift;
            const uint sc = il < 2u ? (a & 0x3f3fu) : ((h & 0x0f0fu) | ((a >> 2) & 0x3030u));
            const uint mn = il < 2u ? (b & 0x3f3fu) : (((h >> 4) & 0x0f0fu) | ((b >> 2) & 0x3030u));
            const uint sc1 = sc & 63u, sc2 = sc >> 8;
            const uint m1 = mn & 63u, m2 = mn >> 8;

            [unroll]
            for (uint c = 0; c < NUM_COLS; ++c) {
                const uint col = min(col0 + c, ncols - 1u);
                const uint xb = col * x_stride + blk * 292u;
                const float dy = asfloat(X.Load(xb));
                const uint2 xl = X.Load2(xb + 4u + e_lo);
                const uint2 xh = X.Load2(xb + 4u + e_hi);
                const int sl = sum4(xl.x) + sum4(xl.y);
                const int sh = sum4(xh.x) + sum4(xh.y);
                const int lo = dot4(q.x & 0x0F0F0F0Fu, xl.x) + dot4(q.y & 0x0F0F0F0Fu, xl.y);
                const int hi = dot4((q.x >> 4) & 0x0F0F0F0Fu, xh.x) + dot4((q.y >> 4) & 0x0F0F0F0Fu, xh.y);
                acc[c][r] += (d * dy) * (float)((int)sc1 * lo + (int)sc2 * hi) -
                          (dmin * dy) * (float)((int)m1 * sl + (int)m2 * sh);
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
            values[j] = partial[c][r][j];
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
