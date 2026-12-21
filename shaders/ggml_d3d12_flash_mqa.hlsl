// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// Gemma E2B: eight query heads share one K/V head. Stage one 128-wide
// feature slice at a time to keep both head widths within the LDS budget.
#define SLICES (HEAD_DIM / 128)
cbuffer Params : register(b0) {
    uint keys;
    float scale;
};
RWStructuredBuffer<float4> Y : register(u0);
RWStructuredBuffer<float4> Q : register(u1);
RWByteAddressBuffer K : register(u2);
RWByteAddressBuffer V : register(u3);
RWByteAddressBuffer Mask : register(u4);

#ifdef LOCAL_Q
// Both 128-wide slices fit alongside the key tile at width 256.
groupshared float4 queries[16 * 65];
#else
groupshared float4 queries[16 * 33];
#endif
groupshared uint2 tile[32 * 33];
groupshared float score[16 * 33];
groupshared float partial[128];
groupshared float maxima[16];
groupshared float carry[16];
groupshared float denom[16];
#ifdef DIRECT_V
// One entry per tile up to PrefillCommands::mqa_keys.
groupshared uint live[1024];
#elif defined(SKIP_MASKED)
groupshared uint visible;
#endif

float4 unpack4(uint2 bits) {
    return f16tof32(uint4(bits.x, bits.x >> 16, bits.y, bits.y >> 16) & 65535);
}

[numthreads(128, 1, 1)]
void CSMain(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    uint start = group.y * 16;
    uint col = t % 32;
    uint stripe = t / 32;
    float4 result[SLICES * 4];
    [unroll] for (uint j = 0; j < SLICES * 4; ++j)
        result[j] = 0;
    const float floorScore = -3.402823466e38f;
    float maximum = floorScore;
    float total = 0;
#ifdef REGISTER_Q
    // Static indices allow the compiler to keep each lane's Q fragments
    // across key tiles. The full 512-wide query block would exhaust LDS.
    float4 cached[SLICES * 4];
    [unroll] for (uint part = 0; part < SLICES; ++part)
        [unroll] for (uint r = 0; r < 4; ++r)
            cached[part * 4 + r] =
                Q[((start + r * 4 + stripe) * 8 + group.x) * (HEAD_DIM / 4) + part * 32 + col];
#endif
#ifdef LOCAL_Q
    [unroll] for (uint r = 0; r < 4; ++r) {
        uint row = r * 4 + stripe;
        [unroll] for (uint j = 0; j < 64; j += 32)
            queries[row * 65 + j + col] = Q[((start + row) * 8 + group.x) * 64 + j + col];
    }
#endif
#ifdef DIRECT_V
    // Scan the full mask once with two group barriers per dispatch group.
    // Each lane checks 8 half values, including non-causal masks and holes.
    for (uint i = t; i < keys / 32; i += 128)
        live[i] = 0;
    GroupMemoryBarrierWithGroupSync();
    for (uint i = t; i < 16 * (keys / 8); i += 128) {
        uint4 bits = Mask.Load4(start * keys * 2 + i * 16);
        if (any((bits & 0x7c007c00u) != 0x7c007c00u))
            InterlockedOr(live[(i % (keys / 8)) / 4], 1u);
    }
    GroupMemoryBarrierWithGroupSync();
#endif
    for (uint base = 0; base < keys; base += 32) {
#ifdef DIRECT_V
        if (!live[base / 32])
            continue;
#elif defined(SKIP_MASKED)
        // All 16 queries must exclude every key. Inspect all mask values
        // rather than assuming a causal pattern or a contiguous KV cache.
        if (t == 0)
            visible = 0;
        GroupMemoryBarrierWithGroupSync();
        uint2 bits = Mask.Load2(((start + t / 8) * keys + base + (t % 8) * 4) * 2);
        if (any((bits & 0x7c007c00u) != 0x7c007c00u))
            InterlockedOr(visible, 1u);
        GroupMemoryBarrierWithGroupSync();
        bool skip = visible == 0;
        GroupMemoryBarrierWithGroupSync();
        if (skip)
            continue;
#endif
        precise float4 dots = 0;
#ifdef REGISTER_Q
        [unroll]
#else
        [loop]
#endif
        for (uint part = 0; part < SLICES; ++part) {
#ifndef LOCAL_Q
            [unroll] for (uint r = 0; r < 4; ++r) {
                uint row = r * 4 + stripe;
#ifdef REGISTER_Q
                queries[row * 33 + col] = cached[part * 4 + r];
#else
                queries[row * 33 + col] =
                    Q[((start + row) * 8 + group.x) * (HEAD_DIM / 4) + part * 32 + col];
#endif
            }
#endif
            [unroll] for (uint r = 0; r < 8; ++r) {
                uint row = r * 4 + stripe;
                tile[row * 33 + col] = K.Load2((base + row) * HEAD_DIM * 2 + part * 256 + col * 8);
            }
            GroupMemoryBarrierWithGroupSync();
            [loop] for (uint block = 0; block < 32; block += 4) {
                [unroll] for (uint j = 0; j < 4; ++j) {
                    uint d = block + j;
                    float4 k = unpack4(tile[col * 33 + d]);
#ifdef LOCAL_Q
                    float4 a = queries[stripe * 65 + part * 32 + d];
                    float4 b = queries[(stripe + 4) * 65 + part * 32 + d];
                    float4 c = queries[(stripe + 8) * 65 + part * 32 + d];
                    float4 e = queries[(stripe + 12) * 65 + part * 32 + d];
#else
                    float4 a = queries[stripe * 33 + d];
                    float4 b = queries[(stripe + 4) * 33 + d];
                    float4 c = queries[(stripe + 8) * 33 + d];
                    float4 e = queries[(stripe + 12) * 33 + d];
#endif
                    [unroll] for (uint f = 0; f < 4; ++f)
                        dots = mad(float4(a[f], b[f], c[f], e[f]), k[f], dots);
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
        [unroll] for (uint r = 0; r < 4; ++r) {
            uint row = stripe + 4 * r;
            uint idx = (start + row) * keys + base + col;
            float m = f16tof32(Mask.Load((idx >> 1) * 4) >> ((col & 1) * 16));
            score[row * 33 + col] = isfinite(m) ? dots[r] * scale + m : floorScore;
        }
        GroupMemoryBarrierWithGroupSync();
        uint i = t / 8;
        uint first = i * 33 + t % 8;
        float localMax = floorScore;
        [unroll] for (uint j = 0; j < 4; ++j)
            localMax = max(localMax, score[first + 8 * j]);
        partial[t] = localMax;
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
        [unroll] for (uint j = 0; j < 4; ++j) {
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
        [unroll] for (uint part = 0; part < SLICES; ++part) {
#ifdef DIRECT_V
            if (part == 0)
                GroupMemoryBarrierWithGroupSync();
#else
            [unroll] for (uint r = 0; r < 8; ++r) {
                uint row = r * 4 + stripe;
                tile[row * 33 + col] = V.Load2((base + row) * HEAD_DIM * 2 + part * 256 + col * 8);
            }
            GroupMemoryBarrierWithGroupSync();
#endif
            [unroll] for (uint r = 0; r < 4; ++r)
                result[part * 4 + r] *= carry[r * 4 + stripe];
            [loop] for (uint block = 0; block < 32; block += 4) {
                [unroll] for (uint j = 0; j < 4; ++j) {
                    uint k = block + j;
#ifdef DIRECT_V
                    float4 value = unpack4(V.Load2((base + k) * HEAD_DIM * 2 + part * 256 + col * 8));
#else
                    float4 value = unpack4(tile[k * 33 + col]);
#endif
                    [unroll] for (uint r = 0; r < 4; ++r) {
                        uint at = part * 4 + r;
                        result[at] = mad(score[(r * 4 + stripe) * 33 + k], value, result[at]);
                    }
                }
            }
#ifdef DIRECT_V
            if (part + 1 == SLICES)
                GroupMemoryBarrierWithGroupSync();
#else
            GroupMemoryBarrierWithGroupSync();
#endif
        }
    }
    [unroll] for (uint part = 0; part < SLICES; ++part) {
        [unroll] for (uint r = 0; r < 4; ++r) {
            uint row = r * 4 + stripe;
            Y[((start + row) * 8 + group.x) * (HEAD_DIM / 4) + part * 32 + col] =
                denom[row] > 0 ? result[part * 4 + r] / denom[row] : 0;
        }
    }
}
