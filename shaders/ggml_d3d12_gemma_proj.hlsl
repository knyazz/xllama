// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// E2B per-layer input projection. The pinned CPU BF16 dot converts the
// activation to BF16 first. Keep its round-to-nearest-even input precision.
cbuffer Params : register(b0) {
    uint columns;
};
ByteAddressBuffer W : register(t0);
RWStructuredBuffer<float> Y : register(u0);
RWStructuredBuffer<float> X : register(u1);

groupshared float weights[16][17];
groupshared float inputs[16][17];

[numthreads(16, 16, 1)]
void CSMain(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint row = gid.x * 16 + tid.x;
    uint col = gid.y * 16 + tid.y;
    precise float acc = 0;
    [loop] for (uint base = 0; base < 1536; base += 16) {
        uint address = ((gid.x * 16 + tid.y) * 1536 + base + tid.x) * 2;
        uint bits = W.Load(address & ~3u) >> ((tid.x & 1u) * 16);
        weights[tid.y][tid.x] = asfloat(bits << 16);
        uint x = asuint(X[min(col, columns - 1) * 1536 + base + tid.x]);
        inputs[tid.y][tid.x] = asfloat((x + 0x7fffu + ((x >> 16) & 1u)) & 0xffff0000u);
        GroupMemoryBarrierWithGroupSync();
        [unroll] for (uint k = 0; k < 16; ++k)
            acc = mad(weights[tid.x][k], inputs[tid.y][k], acc);
        GroupMemoryBarrierWithGroupSync();
    }
    if (col < columns)
        Y[col * 8960 + row] = acc;
}
