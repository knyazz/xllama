// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(_M_X64) || defined(__SSE2__)
    #include <emmintrin.h>
#endif

namespace xllama {
// Check IEEE binary32 exponents even when fast math assumes finite inputs.
// Validate the whole mapped result before publishing any part of it.
inline bool prefill_finite(const float* data, std::size_t count) {
#if defined(_M_X64) || defined(__SSE2__)
    const auto mask = _mm_set1_epi32(0x7f800000);
    auto bad = _mm_setzero_si128();
    while (count >= 4) {
        const auto bits = _mm_castps_si128(_mm_loadu_ps(data));
        bad = _mm_or_si128(bad, _mm_cmpeq_epi32(_mm_and_si128(bits, mask), mask));
        data += 4;
        count -= 4;
    }
    if (_mm_movemask_epi8(bad))
        return false;
#endif
    for (std::size_t i = 0; i < count; ++i) {
        std::uint32_t bits;
        static_assert(sizeof(bits) == sizeof(float));
        std::memcpy(&bits, data + i, sizeof(bits));
        if ((bits & 0x7f800000u) == 0x7f800000u)
            return false;
    }
    return true;
}
} // namespace xllama
