// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// Dory grouped attention, three queries per KV head. One 64-key partial per head and tile, then
// combine the unnormalised vectors using their local logit maxima.
cbuffer Params : register(b0) {
    uint keys;
    float scale;
};
RWStructuredBuffer<float> Y : register(u0);
RWStructuredBuffer<float> Q : register(u1);
RWByteAddressBuffer K : register(u2);
RWByteAddressBuffer V : register(u3);
RWByteAddressBuffer Mask : register(u4);

static const float floor_score = -3.402823466e+38f;
groupshared float query[128];
groupshared float scores[64];
groupshared float sums[64];
groupshared float maxima[64];

float2 halves(uint x) {
    return float2(f16tof32(x & 65535), f16tof32(x >> 16));
}

uint partial_offset(uint head, uint tile) {
    return 4096 + (tile * 24 + head) * 130;
}

[numthreads(64, 1, 1)]
void Partial(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    uint kvHeads = keys > 16384 ? 4 : 8;
    uint pitch = kvHeads * 256;
    uint row = group.y * 64 + t;
    uint start = partial_offset(group.x, group.y);
    for (uint j = t; j < 128; j += 64)
        query[j] = Q[group.x * 128 + j];
    GroupMemoryBarrierWithGroupSync();
    float bias = f16tof32((Mask.Load((row / 2) * 4) >> ((row & 1) * 16)) & 65535);
    float score = floor_score;
    if (isfinite(bias)) {
        float2 acc = 0;
        [loop]
        for (uint i = 0; i < 64; i += 4) {
            uint4 packed = K.Load4((row * kvHeads + group.x / 3) * 256 + i * 4);
            [unroll]
            for (uint j = 0; j < 4; ++j) {
                uint d = 2 * (i + j);
                acc += halves(packed[j]) * float2(query[d], query[d + 1]);
            }
        }
        score = (acc.x + acc.y) * scale + bias;
    }
    maxima[t] = score;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 32; s > 0; s >>= 1) {
        if (t < s)
            maxima[t] = max(maxima[t], maxima[t+s]);
        GroupMemoryBarrierWithGroupSync();
    }
    float w = score == floor_score ? 0 : exp(score - maxima[0]);
    scores[t] = w;
    sums[t] = w;
    GroupMemoryBarrierWithGroupSync();
    for (uint k = 32; k > 0; k >>= 1) {
        if (t < k)
            sums[t] += sums[t+k];
        GroupMemoryBarrierWithGroupSync();
    }
    if (t == 0) {
        Y[start] = maxima[0];
        Y[start+1] = sums[0];
    }
    for (uint d = t; d < 64; d += 64) {
        float2 value = 0;
        // Issue four independent value loads, preserving accumulation order.
        [loop]
        for (uint r = 0; r < 64; r += 4) {
            uint at = ((group.y * 64 + r) * kvHeads + group.x / 3) * 256 + d * 4;
            uint4 v = uint4(V.Load(at), V.Load(at + pitch), V.Load(at + 2 * pitch), V.Load(at + 3 * pitch));
            [unroll]
            for (uint j = 0; j < 4; ++j)
                if (scores[r+j] != 0)
                    value += scores[r+j] * halves(v[j]);
        }
        Y[start+2+d*2] = value.x;
        Y[start+3+d*2] = value.y;
    }
}

[numthreads(128, 1, 1)]
void Merge(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    uint d = group.y * 128 + t;
    float m = floor_score, sum = 0, acc = 0;
    for (uint i = 0; i < keys / 64; ++i) {
        uint p = partial_offset(group.x, i);
        float denom = Y[p+1];
        if (denom > 0) {
            float next = max(m, Y[p]);
            float a = exp(m - next), b = exp(Y[p] - next);
            sum = sum * a + denom * b;
            acc = acc * a + Y[p+2+d] * b;
            m = next;
        }
    }
    Y[group.x * 128 + d] = acc / sum;
}
