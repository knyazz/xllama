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
// 16 queries x 64 keys. Packed half pairs keep shared storage below 32 KiB.
groupshared uint2 tile[64 * 33];
groupshared float score[16 * 65];
groupshared float partial[128];
groupshared float maxima[16];
groupshared float carry[16];
groupshared float denom[16];

float4 unpack4(uint2 bits) {
    return f16tof32(uint4(bits.x, bits.x >> 16, bits.y, bits.y >> 16) & 65535);
}

[numthreads(128, 1, 1)]
void CSMain(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    uint head = group.x;
    uint start = group.y * 16;
    uint col = t % 32;
    uint stripe = t / 32;
    float4 result[4];
    [unroll] for (uint r = 0; r < 4; ++r) {
        uint row = r * 4 + stripe;
        queries[row * 33 + col] = Q[((start + row) * 24 + head) * 32 + col];
        result[r] = 0;
    }
    const float floorScore = -3.402823466e38f;
    float maximum = floorScore;
    float total = 0;
    for (uint base = 0; base < keys; base += 64) {
        [unroll] for (uint r = 0; r < 16; ++r) {
            uint row = r * 4 + stripe;
            uint address = ((base + row) * (keys > 16384 ? 4 : 8) + head / 3) * 256 + col * 8;
            tile[row * 33 + col] = K.Load2(address);
        }
        GroupMemoryBarrierWithGroupSync();

        // Each thread computes four queries against two keys. Preserve the
        // CPU's component order across all 128 multiply-adds.
        precise float4 even = 0;
        precise float4 odd = 0;
        [loop] for (uint blockd = 0; blockd < 32; blockd += 4) {
            [unroll] for (uint stepIndex = 0; stepIndex < 4; ++stepIndex) {
                uint d = blockd + stepIndex;
                float4 a = queries[stripe * 33 + d];
                float4 b = queries[(stripe + 4) * 33 + d];
                float4 c = queries[(stripe + 8) * 33 + d];
                float4 e = queries[(stripe + 12) * 33 + d];
                float4 u = unpack4(tile[col * 33 + d]);
                float4 v = unpack4(tile[(col + 32) * 33 + d]);
                [unroll] for (uint f = 0; f < 4; ++f) {
                    float4 q = float4(a[f], b[f], c[f], e[f]);
                    even = mad(q, u[f], even);
                    odd = mad(q, v[f], odd);
                }
            }
        }
        [unroll] for (uint r = 0; r < 4; ++r) {
            uint row = stripe + 4 * r;
            uint index = (start + row) * keys + base + col;
            uint shift = (col & 1) * 16;
            float m0 = f16tof32(Mask.Load((index >> 1) * 4) >> shift);
            float m1 = f16tof32(Mask.Load((index >> 1) * 4 + 64) >> shift);
            score[row * 65 + col] = isfinite(m0) ? even[r] * scale + m0 : floorScore;
            score[row * 65 + col + 32] = isfinite(m1) ? odd[r] * scale + m1 : floorScore;
        }
        GroupMemoryBarrierWithGroupSync();

        // Eight lanes per row reduce the scores. Add just one subtotal per
        // block to the running denominator, including across masked blocks.
        uint i = t / 8;
        uint lane = t % 8;
        uint first = i * 65 + lane;
        float localMax = floorScore;
        [unroll] for (uint j = 0; j < 8; ++j)
            localMax = max(localMax, score[first + 8 * j]);
        partial[t] = localMax;
        [unroll] for (uint r = 0; r < 16; ++r) {
            uint row = r * 4 + stripe;
            uint address = ((base + row) * (keys > 16384 ? 4 : 8) + head / 3) * 256 + col * 8;
            tile[row * 33 + col] = V.Load2(address);
        }
        GroupMemoryBarrierWithGroupSync();
        if (t < 16) {
            float m = maximum;
            [unroll] for (uint j = 0; j < 8; ++j)
                m = max(m, partial[t * 8 + j]);
            carry[t] = exp(maximum - m);
            maxima[t] = m;
            maximum = m;
        }
        GroupMemoryBarrierWithGroupSync();
        float subtotal = 0;
        [unroll] for (uint j = 0; j < 8; ++j) {
            uint at = first + 8 * j;
            float x = score[at];
            float weight = x == floorScore ? 0 : exp(x - maxima[i]);
            score[at] = weight;
            subtotal += weight;
        }
        partial[t] = subtotal;
        GroupMemoryBarrierWithGroupSync();
        if (t < 16) {
            float sum = 0;
            [unroll] for (uint j = 0; j < 8; ++j)
                sum += partial[t * 8 + j];
            total = total * carry[t] + sum;
            denom[t] = total;
        }
        [unroll] for (uint r = 0; r < 4; ++r)
            result[r] *= carry[r * 4 + stripe];
        [loop] for (uint blockk = 0; blockk < 64; blockk += 4) {
            [unroll] for (uint stepIndex = 0; stepIndex < 4; ++stepIndex) {
                uint k = blockk + stepIndex;
                float4 value = unpack4(tile[k * 33 + col]);
                [unroll] for (uint r = 0; r < 4; ++r)
                    result[r] = mad(score[(r * 4 + stripe) * 65 + k], value, result[r]);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    [unroll] for (uint r = 0; r < 4; ++r) {
        uint row = r * 4 + stripe;
        Y[((start + row) * 24 + head) * 32 + col] =
            denom[row] > 0 ? result[r] / denom[row] : 0;
    }
}
