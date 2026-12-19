// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "ggml-cpu.h"
#include "ggml.h"
#include "xllama/prefill_finite.h"
#include <algorithm>
#include <cmath>
#include <doctest/doctest.h>
#include <limits>
#include <memory>

TEST_CASE("d3d12 flash reference separates F16 decode and tiled prefill accumulation") {
    constexpr int width = 64;
    constexpr int heads = 2;
    struct Shape {
        int queries;
        int keys;
        int threads;
    };

    // Equal scores isolate accumulation and masking from exp and dot-product
    // rounding. A single query uses FP16 V accumulation within each KV
    // chunk. The split path at 512 keys adds the resulting partials in FP32.
    // A tile of 64 queries accumulates V in FP32 throughout.
    for (const Shape shape : {Shape{1, 79, 1}, Shape{1, 512, 4}, Shape{64, 79, 1}}) {
        const int queries = shape.queries;
        const int keys = shape.keys;
        const int threads = shape.threads;
        CAPTURE(queries);
        CAPTURE(keys);
        CAPTURE(threads);
        const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({1024 * 1024, nullptr, false}), ggml_free);
        REQUIRE(ctx);
        auto* q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, queries, heads);
        auto* k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, width, keys, heads);
        auto* v = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, width, keys, heads);
        auto* mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, keys, queries);
        auto* result = ggml_flash_attn_ext(ctx.get(), q, k, v, mask, 0.125f, 0.0f, 0.0f);
        REQUIRE(ggml_prec_set_acc(result, GGML_PREC_F32));
        REQUIRE(result->ne[0] == width);
        REQUIRE(result->ne[1] == heads);
        REQUIRE(result->ne[2] == queries);

        std::fill_n(ggml_get_data_f32(q), width * queries * heads, 0.0f);
        auto* k16 = static_cast<ggml_fp16_t*>(ggml_get_data(k));
        auto* v16 = static_cast<ggml_fp16_t*>(ggml_get_data(v));
        auto* mask16 = static_cast<ggml_fp16_t*>(ggml_get_data(mask));
        std::fill_n(k16, width * keys * heads, ggml_fp32_to_fp16(0.0f));
        for (int h = 0; h < heads; ++h) {
            for (int row = 0; row < keys; ++row) {
                for (int lane = 0; lane < width; ++lane) {
                    const float value =
                        0.3f + h * 0.25f + (lane % 13) * 0.01f + (row % 7) * 0.0007f;
                    v16[(h * keys + row) * width + lane] = ggml_fp32_to_fp16(value);
                }
            }
        }
        const auto visible = [queries, keys](int query) {
            return queries == 1 ? keys - 1 : query + 8;
        };
        for (int query = 0; query < queries; ++query) {
            for (int row = 0; row < keys; ++row) {
                const float weight =
                    row < visible(query) ? 0.0f : -std::numeric_limits<float>::infinity();
                mask16[query * keys + row] = ggml_fp32_to_fp16(weight);
            }
        }
        auto* graph = ggml_new_graph_custom(ctx.get(), 16, false);
        ggml_build_forward_expand(graph, result);
        REQUIRE(ggml_graph_compute_with_ctx(ctx.get(), graph, threads) == GGML_STATUS_SUCCESS);
        const float* actual = ggml_get_data_f32(result);
        const int slice = (keys + threads - 1) / threads;

        double max_reference_error = 0.0;
        double max_fp32_difference = 0.0;
        for (int query = 0; query < queries; ++query) {
            const int count = visible(query);
            for (int h = 0; h < heads; ++h) {
                for (int lane = 0; lane < width; ++lane) {
                    float sum32 = 0.0f, partial16 = 0.0f, decode_sum = 0.0f;
                    for (int row = 0; row < count; ++row) {
                        const float value = ggml_fp16_to_fp32(v16[(h * keys + row) * width + lane]);
                        sum32 += value;
                        partial16 = ggml_fp16_to_fp32(ggml_fp32_to_fp16(partial16 + value));
                        if ((row + 1) % slice == 0 || row + 1 == count) {
                            decode_sum += partial16;
                            partial16 = 0.0f;
                        }
                    }
                    const float ref32 = sum32 * (1.0f / count);
                    const float reference = queries == 1 ? decode_sum * (1.0f / count) : ref32;
                    const float got = actual[(query * heads + h) * width + lane];
                    REQUIRE(std::isfinite(got));
                    max_reference_error = std::max(max_reference_error,
                                                   std::abs(static_cast<double>(got) - reference));
                    max_fp32_difference =
                        std::max(max_fp32_difference, std::abs(static_cast<double>(got) - ref32));
                }
            }
        }
        CHECK(max_reference_error <= 1e-6);
        if (queries == 1)
            CHECK(max_fp32_difference > 1e-4);
    }
}

TEST_CASE("d3d12 flash decode maps the catalogue's grouped query heads to interleaved F16 KV") {
    constexpr int width = 64;
    constexpr int query_heads = 32;
    constexpr int kv_heads = 8;
    constexpr int keys = 1280;
    constexpr int visible_keys = 1085;
    constexpr int group = query_heads / kv_heads;
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({24 * 1024 * 1024, nullptr, false}), ggml_free);
    REQUIRE(ctx);

    auto* q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, 1, query_heads);
    auto* mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, keys, 1);
    auto* queries = ggml_get_data_f32(q);
    auto* mask_data = static_cast<ggml_fp16_t*>(ggml_get_data(mask));
    for (int h = 0; h < query_heads; ++h) {
        for (int lane = 0; lane < width; ++lane)
            queries[h * width + lane] = ((h + lane) % 17 - 8) * 0.03125f;
    }
    for (int row = 0; row < keys; ++row)
        mask_data[row] =
            ggml_fp32_to_fp16(row < visible_keys ? 0.0f : -std::numeric_limits<float>::infinity());

    // Cache rows interleave heads. Expand each KV head into its four query
    // heads in a contiguous, head-major control.
    const auto cache = [&](int heads, bool values) {
        const bool interleaved = heads == kv_heads;
        auto* storage = interleaved
                            ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, width * heads, keys)
                            : ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, width, keys, heads);
        auto* data = static_cast<ggml_fp16_t*>(ggml_get_data(storage));
        for (int row = 0; row < keys; ++row) {
            for (int h = 0; h < heads; ++h) {
                const int kv = heads == kv_heads ? h : h / group;
                for (int lane = 0; lane < width; ++lane) {
                    const float x = values ? kv * 0.125f + ((row + lane) % 19) * 0.00390625f
                                           : ((kv + row + lane) % 23 - 11) * 0.03125f;
                    const int index = interleaved ? row * heads + h : h * keys + row;
                    data[index * width + lane] = ggml_fp32_to_fp16(x);
                }
            }
        }
        if (interleaved)
            return ggml_view_3d(ctx.get(), storage, width, keys, heads, storage->nb[1],
                                width * sizeof(ggml_fp16_t), 0);
        return storage;
    };

    auto* grouped = ggml_flash_attn_ext(ctx.get(), q, cache(kv_heads, false), cache(kv_heads, true),
                                        mask, 0.125f, 0.0f, 0.0f);
    auto* expanded = ggml_flash_attn_ext(ctx.get(), q, cache(query_heads, false),
                                         cache(query_heads, true), mask, 0.125f, 0.0f, 0.0f);
    REQUIRE(ggml_prec_set_acc(grouped, GGML_PREC_F32));
    REQUIRE(ggml_prec_set_acc(expanded, GGML_PREC_F32));
    auto* graph = ggml_new_graph_custom(ctx.get(), 32, false);
    ggml_build_forward_expand(graph, grouped);
    ggml_build_forward_expand(graph, expanded);
    REQUIRE(ggml_graph_compute_with_ctx(ctx.get(), graph, 6) == GGML_STATUS_SUCCESS);
    REQUIRE(grouped->ne[0] == width);
    REQUIRE(grouped->ne[1] == query_heads);
    REQUIRE(grouped->ne[2] == 1);

    const float* actual = ggml_get_data_f32(grouped);
    const float* expected = ggml_get_data_f32(expanded);
    for (int i = 0; i < width * query_heads; ++i) {
        REQUIRE(std::isfinite(actual[i]));
        CHECK(actual[i] == expected[i]);
    }
    CHECK(actual[(query_heads - 1) * width] - actual[0] > 0.5f);
}

TEST_CASE("CPU GQA prefill shares F16 packing only for eligible full tiles") {
    struct Shape {
        int queries;
        int keys;
        int mask_heads;
        int threads;
        bool eligible;
    };
    constexpr int width = 128;
    constexpr int heads = 32;
    constexpr int kv = 8;
    for (int mode : {1, 2, 3, 4}) {
        for (const Shape shape :
             {Shape{64, 83, 1, 1, true}, Shape{128, 157, 1, 6, true}, Shape{64, 83, 0, 3, true},
              Shape{65, 83, 1, 3, false}, Shape{64, 83, 2, 2, false}, Shape{1, 512, 1, 2, false},
              Shape{1, 511, 1, 3, false}, Shape{1, 1031, 1, 6, false}, Shape{1, 512, 2, 2, false},
              Shape{1, 513, 0, 1, false}}) {
            const int queries = shape.queries;
            const int keys = shape.keys;
            const int mask_heads = shape.mask_heads;
            const int threads = shape.threads;
            const bool eligible = shape.eligible;
            CAPTURE(queries);
            CAPTURE(keys);
            CAPTURE(mask_heads);
            const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
                ggml_init({16 * 1024 * 1024, nullptr, false}), ggml_free);
            REQUIRE(ctx);
            auto* q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, heads, queries);
            for (int i = 0; i < width * heads * queries; ++i)
                ggml_get_data_f32(q)[i] = ((i * 13) % 97 - 48) / 64.0f;
            q = ggml_permute(ctx.get(), q, 0, 2, 1, 3);
            auto cache = [&](int step) {
                auto* t = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, width, kv, keys);
                auto* data = static_cast<ggml_fp16_t*>(ggml_get_data(t));
                for (int i = 0; i < width * kv * keys; ++i)
                    data[i] = ggml_fp32_to_fp16(((i * step) % 101 - 50) / 64.0f);
                return ggml_permute(ctx.get(), t, 0, 2, 1, 3);
            };
            auto* k = cache(7);
            auto* v = cache(19);
            ggml_tensor* mask = nullptr;
            if (mask_heads) {
                mask = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, keys, queries, mask_heads);
                auto* data = static_cast<ggml_fp16_t*>(ggml_get_data(mask));
                for (int i = 0; i < queries * mask_heads; ++i) {
                    for (int j = 0; j < keys; ++j) {
                        const bool hide = (keys == 1031 && j >= 800) || (queries > 1 && i == 0) ||
                                          j > keys - queries + i % queries;
                        data[i * keys + j] = ggml_fp32_to_fp16(
                            hide ? -std::numeric_limits<float>::infinity() : -0.01f * (j % 9));
                    }
                }
            }
            auto* control =
                ggml_flash_attn_ext(ctx.get(), q, k, v, mask, 1.0f / std::sqrt(128.0f), 0, 0);
            auto* candidate =
                ggml_flash_attn_ext(ctx.get(), q, k, v, mask, 1.0f / std::sqrt(128.0f), 0, 0);
            // With no D3D12 callback registered both GPU modes must fall back.
            CAPTURE(mode);
            ggml_flash_attn_ext_set_gqa_prefill(candidate, mode);
            ggml_flash_attn_ext_enable_gqa_decode(candidate);
            const auto decode_before = ggml_cpu_gqa_decode_count();
            auto* graph = ggml_new_graph_custom(ctx.get(), 32, false);
            ggml_build_forward_expand(graph, control);
            ggml_build_forward_expand(graph, candidate);
            const auto before = ggml_cpu_gqa_prefill_count();
            REQUIRE(ggml_graph_compute_with_ctx(ctx.get(), graph, threads) == GGML_STATUS_SUCCESS);
            const bool decode = queries == 1 && keys >= 512 && mask_heads <= 1;
            CHECK(ggml_cpu_gqa_decode_count() - decode_before == (decode ? 1u : 0u));
            CHECK(ggml_cpu_gqa_prefill_count() - before == (eligible ? 1u : 0u));
            const auto* expected = ggml_get_data_f32(control);
            const auto* actual = ggml_get_data_f32(candidate);
            float max_error = 0;
            for (int i = 0; i < width * heads * queries; ++i) {
                const float error = std::abs(actual[i] - expected[i]);
                if (!std::isfinite(error))
                    FAIL("non-finite attention result");
                max_error = std::max(max_error, error);
            }
            CHECK(max_error < 1e-5f);
            if (decode)
                CHECK(max_error == 0.0f);
        }
    }
}

TEST_CASE("Tiled grouped decode matches a double precision reference across masked tiles") {
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({16 * 1024 * 1024, nullptr, false}), ggml_free);
    REQUIRE(ctx);
    constexpr int n = 1031;
    auto* q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 128, 1, 32);
    auto* k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, 128, n, 8);
    auto* v = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, 128, n, 8);
    auto* mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, n, 1);
    auto* bias = static_cast<ggml_fp16_t*>(mask->data);
    for (int i = 0; i < n; ++i)
        bias[i] = ggml_fp32_to_fp16(i < 200 || i % 11 == 0 ? -std::numeric_limits<float>::infinity()
                                                           : -0.125f * (i % 7));
    for (int i = 0; i < 128 * 32; ++i)
        ggml_get_data_f32(q)[i] = (i % 37 - 18) / 32.0f;
    auto* keys = static_cast<ggml_fp16_t*>(k->data);
    auto* values = static_cast<ggml_fp16_t*>(v->data);
    for (int i = 0; i < n * 128 * 8; ++i) {
        keys[i] = ggml_fp32_to_fp16((i % 73 - 36) / 32.0f);
        values[i] = ggml_fp32_to_fp16((i % 59 - 29) / 32.0f);
    }
    const float scale = 1.0f / std::sqrt(128.0f);
    auto* out = ggml_flash_attn_ext(ctx.get(), q, k, v, mask, scale, 0, 0);
    ggml_flash_attn_ext_enable_gqa_tiled(out);
    auto* graph = ggml_new_graph_custom(ctx.get(), 32, false);
    ggml_build_forward_expand(graph, out);
    const auto before = ggml_cpu_gqa_decode_count();
    REQUIRE(ggml_graph_compute_with_ctx(ctx.get(), graph, 6) == GGML_STATUS_SUCCESS);
    CHECK(ggml_cpu_gqa_decode_count() == before + 1);
    for (int h = 0; h < 32; ++h) {
        double sum = 0, expected[128] = {};
        for (int i = 0; i < n; ++i) {
            const int pos = (h / 4 * n + i) * 128;
            double dot = 0;
            for (int d = 0; d < 128; ++d)
                dot += ggml_get_data_f32(q)[128 * h + d] * ggml_fp16_to_fp32(keys[pos + d]);
            const double w = std::exp(dot * scale + ggml_fp16_to_fp32(bias[i]));
            sum += w;
            for (int d = 0; d < 128; ++d)
                expected[d] += w * ggml_fp16_to_fp32(values[pos + d]);
        }
        for (int d = 0; d < 128; ++d)
            CHECK(std::abs(ggml_get_data_f32(out)[128 * h + d] - expected[d] / sum) < 1e-5);
    }
}

TEST_CASE("Prefill validates every output lane and the unaligned tail") {
    using Limits = std::numeric_limits<float>;
    alignas(16) float values[12] = {0, Limits::max(), Limits::lowest(), Limits::denorm_min()};
    CHECK(xllama::prefill_finite(values + 1, 11));
    for (int i = 1; i < 12; ++i) {
        for (float invalid : {Limits::infinity(), -Limits::infinity(), Limits::quiet_NaN()}) {
            values[i] = invalid;
            CHECK_FALSE(xllama::prefill_finite(values + 1, 11));
            CHECK(xllama::prefill_finite(values + 1, i - 1));
        }
        values[i] = 0;
    }
}
