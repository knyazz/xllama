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

#if defined(C8) || defined(C16)
#undef NUM_COLS
#ifdef C16
#define NUM_COLS 16
#else
#define NUM_COLS 8
#endif
// For an aligned pair, read the preceding word and the pair. For a
// half-aligned pair, read the three words it spans. The scale precedes
// the payload, so the first address is safe even in the first block.
// Neither case reads beyond the final block of the allocation.
uint2 pair8(uint3 words, uint a) {
    return (a & 2u) ? ((words.xy >> 16) | (words.yz << 16)) : words.yz;
}
uint2 activation8(uint a) {
    return pair8(X.Load3((a - 2u) & ~3u), a);
}
#endif

// Bias each byte independently. Adding 120 to 0..15 cannot carry, and
// flipping the sign bit maps the result to signed -8..7 for packed dots.
uint centered(uint x) {
    return ((x & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
}

// Keep the single-column reduction order, sharing each synchronization
// across all columns. At most 32 KiB for 128 threads.
#ifdef STRIPED
// Each column gets 8 or 16 lanes. Pad the pitch by one vector so
// independent columns at a shared offset map to different LDS banks.
#define STRIPES (NUM_THREADS / NUM_COLS)
groupshared float4 tile_sum[NUM_COLS][NUM_THREADS + 1];
groupshared float partial[NUM_COLS][STRIPES + 1][NUM_ROWS];
#else
groupshared float4 tile_sum[NUM_COLS][NUM_THREADS];
#endif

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
#if defined(C16) || defined(STREAM_X)
        // Keep four unpacked weight rows live. Stream one activation column
        // at a time instead of retaining all sets of Q8 words and scales.
        uint4 w[NUM_ROWS];
        float scale[NUM_ROWS];
        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
            const uint bb = row * w_row_bytes + (blk * 8u + b) * 18u;
            scale[r] = f16tof32(ld16(bb));
            const uint a = bb + 2u + 8u * h;
            const uint2 q = pair8(W.Load3((a - 2u) & ~3u), a);
            w[r] = uint4(centered(q.x), centered(q.y), centered(q.x >> 4), centered(q.y >> 4));
        }
        [unroll]
        for (uint c = 0; c < NUM_COLS; ++c) {
            const uint col = min(col0 + c, ncols - 1u);
            const uint xb = col * x_stride + (blk * 8u + b) * 34u;
            const float dx = f16tof32(xld16(xb));
            const uint2 low = activation8(xb + 2u + 8u * h);
            const uint2 high = activation8(xb + 18u + 8u * h);
            [unroll]
            for (uint r = 0; r < NUM_ROWS; ++r) {
                int lo = dot4add_i8packed(w[r].y, low.y, dot4(w[r].x, low.x));
                int hi = dot4add_i8packed(w[r].w, high.y, dot4(w[r].z, high.x));
                acc[c][r] += (scale[r] * dx) * (float)(lo + hi);
            }
        }
#else
        float dx[NUM_COLS];
        uint xl0[NUM_COLS], xl1[NUM_COLS], xh0[NUM_COLS], xh1[NUM_COLS];
        [unroll]
        for (uint c = 0; c < NUM_COLS; ++c) {
            const uint col = min(col0 + c, ncols - 1u);
            const uint xb = col * x_stride + (blk * 8u + b) * 34u;
#ifdef PACK_X
            const uint chunk = col * x_stride + blk * 272u;
            dx[c] = f16tof32(xld16(chunk + b * 2u));
            const uint4 v = X.Load4(chunk + 16u + itid * 16u);
            xl0[c] = v.x;
            xl1[c] = v.y;
            xh0[c] = v.z;
            xh1[c] = v.w;
#else
            dx[c] = f16tof32(xld16(xb));
#ifdef C8
            uint2 low = activation8(xb + 2u + 8u * h);
            uint2 high = activation8(xb + 18u + 8u * h);
            xl0[c] = low.x;
            xl1[c] = low.y;
            xh0[c] = high.x;
            xh1[c] = high.y;
#else
            xl0[c] = xld32(xb + 2u + 8u * h);
            xl1[c] = xld32(xb + 6u + 8u * h);
            xh0[c] = xld32(xb + 18u + 8u * h);
            xh1[c] = xld32(xb + 22u + 8u * h);
#endif
#endif
        }

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
            const uint bb = row * w_row_bytes + (blk * 8u + b) * 18u;
            const float d = f16tof32(ld16(bb));
#ifdef C8
            const uint a = bb + 2u + 8u * h;
            const uint2 pair = pair8(W.Load3((a - 2u) & ~3u), a);
            const uint q0 = pair.x;
            const uint q1 = pair.y;
#else
            const uint q0 = ld32(bb + 2u + 8u * h);
            const uint q1 = ld32(bb + 6u + 8u * h);
#endif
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
#endif
    }

    [unroll]
    for (uint c = 0; c < NUM_COLS; ++c)
        tile_sum[c][tid] = float4(acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
    GroupMemoryBarrierWithGroupSync();
#ifdef STRIPED
    // First three levels of the same descending-stride tree in registers.
    // Every lane reduces eight vectors for one (column, stripe) pair.
    const uint column = tid / STRIPES;
    const uint stripe = tid % STRIPES;
    float4 v[4];
    [unroll]
    for (uint j = 0; j < 4; ++j) {
        const uint t = stripe + j * STRIPES;
        v[j] = tile_sum[column][t] + tile_sum[column][t + NUM_THREADS / 2];
    }
    const float4 sum = (v[0] + v[2]) + (v[1] + v[3]);
    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r)
        partial[column][stripe][r] = sum[r];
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
#else
    [unroll]
    for (uint stride = NUM_THREADS / 2u; stride > 1u; stride >>= 1u) {
        if (tid < stride) {
            [unroll]
            for (uint c = 0; c < NUM_COLS; ++c)
                tile_sum[c][tid] += tile_sum[c][tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    // Distribute the final pair across the tile writers. All lanes above
    // participated even when this tile clips a row or column boundary.
    if (tid < NUM_COLS * NUM_ROWS) {
        uint c = tid / NUM_ROWS;
        uint r = tid % NUM_ROWS;
        if (col0 + c < ncols && row0 + r < n)
            Y[(col0 + c) * y_stride + row0 + r] = tile_sum[c][0][r] + tile_sum[c][1][r];
    }
#endif
}
