// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// One head and 16 queries per group. K and V reuse the same shared tile.
// Q/Y are token-major F32, K/V token-major F16, mask query-major F16.
cbuffer Params : register(b0) {
    uint keys;
    float scale;
};
RWStructuredBuffer<float4> Y : register(u0);
RWStructuredBuffer<float4> Q : register(u1);
RWByteAddressBuffer K : register(u2);
RWByteAddressBuffer V : register(u3);
RWByteAddressBuffer Mask : register(u4);

groupshared float4 queries[16 * 33];
groupshared float4 tile[16 * 33];
groupshared float score[16 * 17];
groupshared float carry[16];
groupshared float denom[16];

float4 unpack4(uint2 bits) {
    return f16tof32(uint4(bits.x, bits.x >> 16, bits.y, bits.y >> 16) & 65535);
}

[numthreads(64, 1, 1)]
void CSMain(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    uint head = group.x;
    uint start = group.y * 16;
    uint col = t % 32;
    uint parity = t / 32;
    float4 result[8];
    [unroll] for (uint r = 0; r < 8; ++r) {
        uint row = r * 2 + parity;
        queries[row * 33 + col] = Q[((start + row) * 32 + head) * 32 + col];
        result[r] = 0;
    }
    const float floorScore = -3.402823466e38f;
    float maximum = floorScore;
    float total = 0;
    for (uint base = 0; base < keys; base += 16) {
        [unroll] for (uint r = 0; r < 8; ++r) {
            uint row = r * 2 + parity;
            uint address = ((base + row) * 8 + head / 4) * 256 + col * 8;
            tile[row * 33 + col] = unpack4(K.Load2(address));
        }
        GroupMemoryBarrierWithGroupSync();
        uint i = t / 8;
        uint j = t % 8;
        float4 dots = 0;
        [unroll] for (uint d = 0; d < 32; ++d) {
            float4 a = queries[i * 33 + d];
            float4 b = queries[(i + 8) * 33 + d];
            float4 c = tile[j * 33 + d];
            float4 e = tile[(j + 8) * 33 + d];
            dots += float4(dot(a,c), dot(a,e), dot(b,c), dot(b,e));
        }
        [unroll] for (uint s = 0; s < 4; ++s) {
            uint row = i + (s / 2) * 8;
            uint key = j + (s % 2) * 8;
            uint index = (start + row) * keys + base + key;
            float bias = f16tof32(Mask.Load((index >> 1) * 4) >> ((index & 1) * 16));
            score[row * 17 + key] = isfinite(bias) ? dots[s] * scale + bias : floorScore;
        }
        GroupMemoryBarrierWithGroupSync();
        if (t < 16) {
            float m = maximum;
            [unroll] for (uint k = 0; k < 16; ++k)
                m = max(m, score[t * 17 + k]);
            float rescale = exp(maximum - m);
            total *= rescale;
            [unroll] for (uint k = 0; k < 16; ++k) {
                float x = score[t * 17 + k];
                float w = x == floorScore ? 0 : exp(x - m);
                total += w;
                score[t * 17 + k] = w;
            }
            maximum = m;
            carry[t] = rescale;
            denom[t] = total;
        }
        [unroll] for (uint r = 0; r < 8; ++r) {
            uint row = r * 2 + parity;
            uint address = ((base + row) * 8 + head / 4) * 256 + col * 8;
            tile[row * 33 + col] = unpack4(V.Load2(address));
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll] for (uint r = 0; r < 8; ++r)
            result[r] *= carry[r * 2 + parity];
        [unroll] for (uint k = 0; k < 16; ++k) {
            float4 value = tile[k * 33 + col];
            [unroll] for (uint r = 0; r < 8; ++r)
                result[r] += score[(r * 2 + parity) * 17 + k] * value;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    [unroll] for (uint r = 0; r < 8; ++r) {
        uint row = r * 2 + parity;
        Y[((start + row) * 32 + head) * 32 + col] =
            denom[row] > 0 ? result[r] / denom[row] : 0;
    }
}
