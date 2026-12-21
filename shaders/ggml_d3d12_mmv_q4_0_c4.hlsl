// Experimental four-column prefill, opt-in; see docs/gguf-gpu-decode.md (#778).
// ggml backend d3d12: Q4_0 x q8_0 matmul, four activation columns per group.
// block_q4_0 = { half d; uint8 qs[16]; } = 18 B, value = (nibble - 8) * d;
// low nibbles are elements 0..15, high nibbles 16..31 (dequantize_row_q4_0).
// block_q8_0 = { half d; int8 qs[32]; } = 34 B. One 256-element chunk is 8
// blocks; thread itid takes block b = itid/2 and half h = itid%2: qs[8h..8h+7]
// → elements 8h+i (lo) and 16+8h+i (hi). Per block, like
// ggml_vec_dot_q4_0_q8_0: (d_w * d_x) * sum((nibble - 8) * q8).
//
// Each column's q8_0 block is loaded and converted once per chunk and
// reused across the NUM_ROWS weight rows, as the single-column kernel does.
// #414 read it inside the row loop (NUM_ROWS times per chunk), which made the
// Q4_0 tile slower than four single-column dispatches (#421). Every acc[c][r]
// still adds the same terms in the same order as the single-column kernel.
// The selftest checks against the CPU (gate A); identity with the
// single-column output is a #778 control check, not assumed here.

#include "ggml_d3d12_multicolumn.hlsli"

// Bias each byte independently. Adding 120 to 0..15 cannot carry, and
// flipping the sign bit maps the result to signed -8..7 for packed dots.
uint centered(uint x) {
    return ((x & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
}

// Keep the single-column reduction order, sharing each synchronization
// across all four columns. At most 8 KiB for 128 threads.
groupshared float4 tile_sum[NUM_COLS][NUM_THREADS];

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row0 = gid.x * NUM_ROWS;
    const uint col0 = gid.y * NUM_COLS;
    const uint ix = tid >> 4;
    const uint itid = tid & 15u;
    const uint b = itid >> 1;
    const uint h = itid & 1u;

    float acc[NUM_COLS][NUM_ROWS];
    [unroll]
    for (uint c = 0; c < NUM_COLS; ++c)
        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r)
            acc[c][r] = 0.0;

    for (uint blk = ix; blk < nchunk; blk += IN_FLIGHT) {
        float dx[NUM_COLS];
        uint xl0[NUM_COLS], xl1[NUM_COLS], xh0[NUM_COLS], xh1[NUM_COLS];
        [unroll]
        for (uint c = 0; c < NUM_COLS; ++c) {
            const uint col = min(col0 + c, ncols - 1u);
            const uint xb = col * x_stride + (blk * 8u + b) * 34u;
            dx[c] = f16tof32(xld16(xb));
            xl0[c] = xld32(xb + 2u + 8u * h);
            xl1[c] = xld32(xb + 6u + 8u * h);
            xh0[c] = xld32(xb + 18u + 8u * h);
            xh1[c] = xld32(xb + 22u + 8u * h);
        }

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
            const uint bb = row * w_row_bytes + (blk * 8u + b) * 18u;
            const float d = f16tof32(ld16(bb));
            const uint q0 = ld32(bb + 2u + 8u * h);
            const uint q1 = ld32(bb + 6u + 8u * h);
            const uint lo0 = centered(q0);
            const uint lo1 = centered(q1);
            const uint hi0 = centered(q0 >> 4);
            const uint hi1 = centered(q1 >> 4);
            [unroll]
            for (uint c = 0; c < NUM_COLS; ++c) {
                int lo = dot4add_i8packed(lo1, xl1[c], dot4(lo0, xl0[c]));
                int hi = dot4add_i8packed(hi1, xh1[c], dot4(hi0, xh0[c]));
                acc[c][r] += (d * dx[c]) * (float)(lo + hi);
            }
        }
    }

    [unroll]
    for (uint c = 0; c < NUM_COLS; ++c)
        tile_sum[c][tid] = float4(acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stride = NUM_THREADS / 2u; stride > 1u; stride >>= 1u) {
        if (tid < stride) {
            [unroll]
            for (uint c = 0; c < NUM_COLS; ++c)
                tile_sum[c][tid] += tile_sum[c][tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    // Distribute the final pair across the 16 writers. All lanes above
    // participated even when this tile clips a row or column boundary.
    if (tid < NUM_COLS * NUM_ROWS) {
        uint c = tid / NUM_ROWS;
        uint r = tid % NUM_ROWS;
        if (col0 + c < ncols && row0 + r < n)
            Y[(col0 + c) * y_stride + row0 + r] = tile_sum[c][0][r] + tile_sum[c][1][r];
    }
}
