// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// The d3d12 ggml backend: init_gpu and its stages, the Gpu singleton, the supplied device.
// Built only with the llama.cpp backend (it links ggml) and only on Windows;
// elsewhere, and in the ORT-only UWP variant, this file compiles to nothing.
#ifdef XLLAMA_USE_LLAMA

    #if defined(_WIN32)

        #include "ggml-cpu.h"
        #include "ggml_d3d12_add_bias_f32_dxil.h"
        #include "ggml_d3d12_broadcast_mul_f32_dxil.h"
        #include "ggml_d3d12_dory24_decode_merge_dxil.h"
        #include "ggml_d3d12_dory24_decode_partial_dxil.h"
        #include "ggml_d3d12_flash_decode_dxil.h"
        #include "ggml_d3d12_flash_dory24_dxil.h"
        #include "ggml_d3d12_flash_dory24_half_dxil.h"
        #include "ggml_d3d12_flash_mqa256_dxil.h"
        #include "ggml_d3d12_flash_mqa512_dxil.h"
        #include "ggml_d3d12_flash_mqa_global512_dxil.h"
        #include "ggml_d3d12_flash_mqa_local256_dxil.h"
        #include "ggml_d3d12_flash_mqa_skip256_dxil.h"
        #include "ggml_d3d12_flash_mqa_skip512_dxil.h"
        #include "ggml_d3d12_flash_mqa_stream512_dxil.h"
        #include "ggml_d3d12_flash_prefill_dxil.h"
        #include "ggml_d3d12_gemma_proj_dxil.h"
        #include "ggml_d3d12_get_rows_q6_k_dxil.h"
        #include "ggml_d3d12_gpu.h"
        #include "ggml_d3d12_internal.h"
        #include "ggml_d3d12_mmv_iq3_xxs_t128_dxil.h"
        #include "ggml_d3d12_mmv_iq3_xxs_t64_dxil.h"
        #include "ggml_d3d12_mmv_iq4_xs_t128_dxil.h"
        #include "ggml_d3d12_mmv_iq4_xs_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c16_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c16_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c4_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c4_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c8_load_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c8_load_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c8_pack_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c8_pack_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c8_reduce_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c8_reduce_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c8_stream_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c8_stream_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c8_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c8_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_k_c4_joint_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_k_c4_joint_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_k_c4_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_k_c4_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_k_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_k_t64_dxil.h"
        #include "ggml_d3d12_mmv_q5_k_t128_dxil.h"
        #include "ggml_d3d12_mmv_q5_k_t64_dxil.h"
        #include "ggml_d3d12_mmv_q6_k_c4_joint_t128_dxil.h"
        #include "ggml_d3d12_mmv_q6_k_c4_joint_t64_dxil.h"
        #include "ggml_d3d12_mmv_q6_k_c4_t128_dxil.h"
        #include "ggml_d3d12_mmv_q6_k_c4_t64_dxil.h"
        #include "ggml_d3d12_mmv_q6_k_t128_dxil.h"
        #include "ggml_d3d12_mmv_q6_k_t64_dxil.h"
        #include "ggml_d3d12_mmv_q8_0_t128_dxil.h"
        #include "ggml_d3d12_mmv_q8_0_t64_dxil.h"
        #include "ggml_d3d12_mqa_decode_merge_dxil.h"
        #include "ggml_d3d12_mqa_decode_partial_dxil.h"
        #include "ggml_d3d12_quantize_q8_0_dxil.h"
        #include "ggml_d3d12_quantize_q8_k_dxil.h"
        #include "ggml_d3d12_quantize_q8_pack_dxil.h"
        #include "ggml_d3d12_rms_norm_f32_dxil.h"
        #include "ggml_d3d12_rms_norm_mul_f32_dxil.h"
        #include "ggml_d3d12_rope_f32_dxil.h"
        #include "ggml_d3d12_swiglu_f32_dxil.h"
        #include "xllama/local_knob.h"
        #include "xllama/prefill_finite.h"
        #include <chrono>
        #include <cmath>
        #include <cstring>
        #include <memory>

        #include <algorithm>
        #include <atomic>
        #include <mutex>
        #include <new>
        #include <optional>
        #include <string>
        #include <utility>
        #include <vector>

namespace xllama {

namespace d3d12_detail {

std::atomic<Gpu*> ready_gpu{nullptr};

} // namespace d3d12_detail

namespace {

// A device, and optionally a queue, supplied through ggml_d3d12_set_device
// before the first use. Read once, by init_gpu.
std::mutex supplied_device_mu;
D3d12BackendDevice supplied_device;
// How many of init_gpu's stages to run (kD3d12InitStages order): all of them
// unless ggml_d3d12_init_through asks for fewer. Guarded by
// supplied_device_mu and read once by init_gpu, like supplied_device.
std::size_t init_stage_limit = kD3d12InitGpuStageCount;
// Options supplied through ggml_d3d12_set_options before the first use. Without
// them init_gpu reads the knob files. Guarded and read like supplied_device.
std::optional<D3d12BackendOptions> supplied_options;

// Records that init_gpu completed `stage` and says whether it stops there:
// only when ggml_d3d12_init_through lowered the limit, never on the normal
// path, and never after the last stage, which completes the init.
bool stop_after(Gpu& g, D3d12InitStage stage) {
    g.init.stages = static_cast<std::size_t>(stage) + 1;
    if (g.init.stages < g.init.stage_limit || g.init.stages == kD3d12InitGpuStageCount)
        return false;
    g.init.error = std::string("init stopped after ") + kD3d12InitStages[g.init.stages - 1] +
                   " (init queue probe)";
    return true;
}

// Mode 3 compares in benchmarks. Mode 4 also serves opt-in chat. The CPU owns the KV cache.
// Reuse a single layer's buffers and keep them alive through fence retirement.
struct PrefillCommands final : d3d12c::ProbeCommands {
    static constexpr UINT64 mib = 1ull << 20;
    static constexpr UINT64 offsets[] = {0, 9 * mib, 17 * mib, 49 * mib, 81 * mib};
    static constexpr UINT mqa_keys = 32768;
    // Dory packs eight F16 KV heads per key into the existing K and V slots.
    static constexpr UINT dory_keys = 16384;
    static constexpr UINT64 dory_kv_bytes = dory_keys * 8ull * 128 * sizeof(std::uint16_t);
    static_assert(dory_kv_bytes <= offsets[3] - offsets[2]);
    static_assert(dory_kv_bytes <= offsets[4] - offsets[3]);
    static_assert(dory_keys <= mqa_keys); // The shared F16 mask holds 512 padded rows.

    static constexpr UINT64 scratch_bytes = offsets[4] + mqa_keys * 512ull * sizeof(std::uint16_t);
    // MQA has one KV head with at most 512 half-precision elements per row.
    static_assert(mqa_keys * 512ull * sizeof(std::uint16_t) <= offsets[3] - offsets[2]);
    static_assert(mqa_keys * 512ull * sizeof(std::uint16_t) <= offsets[4] - offsets[3]);
    ComPtr<ID3D12Resource> scratch;
    unsigned char* mapped = nullptr;
    ComPtr<ID3D12PipelineState> dory_partial, dory_merge, dory_pso, half_pso, local_mqa, global_mqa,
        late_mqa, partial, merge;
    bool dory_decode = false;
    UINT wide_keys = 0;

    ComPtr<ID3D12Resource> kv[2];
    unsigned char* kv_ptr[2]{};
    static constexpr UINT64 mask_bytes = scratch_bytes - offsets[4];
    static_assert(mqa_keys == 2 * dory_keys);
    static_assert(offsets[2] + mask_bytes <= scratch_bytes);
    ~PrefillCommands() {
        for (unsigned i = 0; i < 2; ++i)
            if (kv_ptr[i])
                kv[i]->Unmap(0, nullptr);
        if (mapped)
            scratch->Unmap(0, nullptr);
    }
    bool separate(unsigned slot) const {
        return wide_keys == 24576 && (slot == 2 || slot == 3);
    }
    UINT64 offset(unsigned slot) const {
        return wide_keys == 24576 && slot == 4 ? offsets[2] : offsets[slot];
    }
    unsigned char* cpu(unsigned slot) const {
        return separate(slot) ? kv_ptr[slot - 2] : mapped + offset(slot);
    }
    D3D12_GPU_VIRTUAL_ADDRESS gpu_address(unsigned slot) const {
        return separate(slot) ? kv[slot - 2]->GetGPUVirtualAddress()
                              : scratch->GetGPUVirtualAddress() + offset(slot);
    }
    unsigned dory_tokens = 0;
    int mqa_variant = 0;
    unsigned dory_calls = 0, decode_calls = 0;
    unsigned late_calls = 0, local_calls = 0, global_calls = 0;
    unsigned calls = 0;
    float worst = 0;
    using Clock = std::chrono::steady_clock;
    Clock::duration pack_time{}, submit_time{}, output_time{};
    bool disabled = false;

    bool init(Gpu& g, std::string& err) {
        const auto limit = app_memory_limit_mb();
        const auto used = working_set_mb();
        std::uint64_t budget = 0, usage = 0;
        if (!limit || !used || used + 268 > limit ||
            !d3d12c::query_local_video_memory(d3d12c::adapter_by_luid(g.init.luid).Get(), &budget,
                                              &usage) ||
            usage >= budget || budget - usage < 268 * mib) {
            err = "budget";
            return false;
        }
        const int wide = ::xllama::read_local_int("dory-wide.txt", 0);
        wide_keys = wide == 1 ? mqa_keys : wide == 24 ? 24576u : 0u;
        dory_decode = ::xllama::read_local_int("dory-decode.txt", 0) == 1;
        mqa_variant = g.options.gemma_mqa_variant;
        device = g.device;
        queue = g.queue;
        if (!init_queue(&err) || !init_list(&err) || !close_list(err))
            return false;
        root = d3d12c::create_backend_root_sig(device.Get(), true, &err, true);
        if (!root)
            return false;
        D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
        desc.pRootSignature = root.Get();
        desc.CS = {kGgmlD3d12FlashPrefillDxil, kGgmlD3d12FlashPrefillDxilSize};
        if (FAILED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso)))) {
            err = "pipeline";
            return false;
        }
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_CUSTOM;
        hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
        hp.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        scratch = d3d12c::create_buffer_props(
            device.Get(), wide_keys == 24576 ? offsets[2] + mask_bytes : scratch_bytes, hp,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            "prefill", &err);
        void* ptr = nullptr;
        if (!scratch || FAILED(scratch->Map(0, nullptr, &ptr)))
            return false;
        if (wide_keys == 24576) {
            for (unsigned i = 0; i < 2; ++i) {
                kv[i] = d3d12c::create_buffer_props(
                    device.Get(), wide_keys * 8ull * 128 * sizeof(std::uint16_t), hp,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, i ? "prefill-V" : "prefill-K", &err);
                void* p = nullptr;
                if (!kv[i] || FAILED(kv[i]->Map(0, nullptr, &p))) {
                    scratch->Unmap(0, nullptr);
                    return false;
                }
                kv_ptr[i] = static_cast<unsigned char*>(p);
            }
        }
        mapped = static_cast<unsigned char*>(ptr);
        return true;
    }

    // The short CPU vector kernel accumulates values in half precision.
    // In shadow mode also check three independent rows against double precision,
    // reading the original tensor strides so packing errors are observable.
    double reference_error = 0;
    bool check_tail(const ggml_tensor* dst, const float* output, UINT n, UINT keys) {
        float scale;
        std::memcpy(&scale, dst->op_params, sizeof(scale));
        auto row = [](const ggml_tensor* x, UINT r, UINT h) {
            return static_cast<const unsigned char*>(x->data) + r * x->nb[1] + h * x->nb[2];
        };
        const UINT dim = static_cast<UINT>(dst->src[0]->ne[0]);
        const UINT heads = static_cast<UINT>(dst->src[0]->ne[2]);
        std::vector<double> scores(keys);
        for (UINT sample = 0; sample < 3; ++sample) {
            const UINT r = sample * (n - 1) / 2;
            const UINT h = (calls + 13 * sample) % heads;
            const auto* query = reinterpret_cast<const float*>(row(dst->src[0], r, h));
            const auto* mask = reinterpret_cast<const ggml_fp16_t*>(row(dst->src[3], r, 0));
            double maximum = -1e300;
            float values[512];
            auto unpack = [&](UINT slot, UINT i) {
                const auto* src = row(dst->src[slot], i, heads == 8 ? 0 : h / (heads / 8));
                ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(src), values, dim);
            };
            for (UINT i = 0; i < keys; ++i) {
                unpack(1, i);
                double dot = 0;
                for (UINT d = 0; d < dim; ++d)
                    dot += static_cast<double>(query[d]) * values[d];
                scores[i] = dot * scale + ggml_fp16_to_fp32(mask[i]);
                maximum = std::max(maximum, scores[i]);
            }
            double sum = 0;
            double result[512]{};
            for (UINT i = 0; i < keys; ++i) {
                const double weight = std::exp(scores[i] - maximum);
                if (weight == 0)
                    continue;
                sum += weight;
                unpack(2, i);
                for (UINT d = 0; d < dim; ++d)
                    result[d] += weight * values[d];
            }
            if (!(sum > 0))
                return false;
            for (UINT d = 0; d < dim; ++d) {
                const double error = std::abs(result[d] / sum - output[(r * heads + h) * dim + d]);
                if (!std::isfinite(error))
                    return false;
                reference_error = std::max(reference_error, error);
            }
        }
        return true;
    }

    bool dispatch(ggml_tensor* dst, bool compare, std::string& err) {
        const auto* q = dst->src[0];
        const auto* k = dst->src[1];
        const auto* v = dst->src[2];
        const auto* mask = dst->src[3];
        const auto n = static_cast<UINT>(q->ne[1]);
        const auto keys = static_cast<UINT>(k->ne[1]);
        const UINT dim = static_cast<UINT>(q->ne[0]);
        const bool mqa = dim == 256 || dim == 512;
        const bool dory = dim == 128 && q->ne[2] == 24;
        const UINT heads = mqa ? 8u : dory ? 24u : 32u;
        const UINT kv_heads = mqa ? 1u : 8u;
        const UINT stride = heads * dim * 4;
        if ((!mqa && dim != 128) || q->ne[2] != heads || k->ne[2] != kv_heads ||
            v->ne[2] != kv_heads || k->ne[0] != dim || v->ne[0] != dim || v->ne[1] != keys ||
            !mask || mask->type != GGML_TYPE_F16 || mask->nb[0] != 2 || mask->ne[0] < keys ||
            mask->ne[1] < n || !keys ||
            keys > (mqa    ? mqa_keys
                    : dory ? (wide_keys ? wide_keys : dory_keys)
                           : 12288u) ||
            keys % 64 || !n || (n == 1 && dim != 512 && !(dory && dory_decode)) || n > 512 ||
            !ggml_is_contiguous(dst) || ggml_nbytes(dst) != n * stride || q->nb[0] != 4 ||
            k->nb[0] != 2 || v->nb[0] != 2) {
            err = "layout";
            return false;
        }
        auto* pipeline = pso.Get();
        const bool decode = n == 1;
        const bool split = dory && wide_keys == mqa_keys && keys > dory_keys;
        const bool halves = split && !decode;
        if (decode) {
            auto create = [&](ComPtr<ID3D12PipelineState>& target, D3D12_SHADER_BYTECODE code) {
                if (target)
                    return true;
                D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
                desc.pRootSignature = root.Get();
                desc.CS = code;
                return SUCCEEDED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&target)));
            };
            if (dory) {
                static_assert((4096ull + (mqa_keys / 64) * 24 * 130) * sizeof(float) <= offsets[1]);
                if (!create(dory_partial, {kGgmlD3d12Dory24DecodePartialDxil,
                                           kGgmlD3d12Dory24DecodePartialDxilSize}) ||
                    !create(dory_merge, {kGgmlD3d12Dory24DecodeMergeDxil,
                                         kGgmlD3d12Dory24DecodeMergeDxilSize})) {
                    err = "dory-pipeline";
                    return false;
                }
                pipeline = dory_partial.Get();
            } else {
                if (!create(partial,
                            {kGgmlD3d12MqaDecodePartialDxil, kGgmlD3d12MqaDecodePartialDxilSize}) ||
                    !create(merge,
                            {kGgmlD3d12MqaDecodeMergeDxil, kGgmlD3d12MqaDecodeMergeDxilSize})) {
                    err = "mqa-pipeline";
                    return false;
                }
                pipeline = partial.Get();
            }
        } else if (dory) {
            auto& selected = halves ? half_pso : dory_pso;
            if (!selected) {
                D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
                desc.pRootSignature = root.Get();
                if (halves)
                    desc.CS = {kGgmlD3d12FlashDory24HalfDxil, kGgmlD3d12FlashDory24HalfDxilSize};
                else
                    desc.CS = {kGgmlD3d12FlashDory24Dxil, kGgmlD3d12FlashDory24DxilSize};
                if (FAILED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&selected)))) {
                    err = "dory-pipeline";
                    return false;
                }
            }
            pipeline = selected.Get();
        } else if (mqa) {
            const bool late = d3d12_late_global(mqa_variant, dim, keys);
            if (late)
                ++late_calls;
            auto& target = dim == 256 ? local_mqa : late ? late_mqa : global_mqa;
            if (!target) {
                D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
                desc.pRootSignature = root.Get();
                if (dim == 256 && (mqa_variant == 2 || mqa_variant == 4 || mqa_variant == 6))
                    desc.CS = {kGgmlD3d12FlashMqaLocal256Dxil, kGgmlD3d12FlashMqaLocal256DxilSize};
                else if (dim == 512 && (mqa_variant == 3 || mqa_variant == 4 || late))
                    desc.CS = {kGgmlD3d12FlashMqaGlobal512Dxil,
                               kGgmlD3d12FlashMqaGlobal512DxilSize};
                else if (dim == 512 && (mqa_variant == 5 || mqa_variant == 6))
                    desc.CS = {kGgmlD3d12FlashMqaStream512Dxil,
                               kGgmlD3d12FlashMqaStream512DxilSize};
                else if (mqa_variant && dim == 256)
                    desc.CS = {kGgmlD3d12FlashMqaSkip256Dxil, kGgmlD3d12FlashMqaSkip256DxilSize};
                else if (mqa_variant)
                    desc.CS = {kGgmlD3d12FlashMqaSkip512Dxil, kGgmlD3d12FlashMqaSkip512DxilSize};
                else if (dim == 256)
                    desc.CS = {kGgmlD3d12FlashMqa256Dxil, kGgmlD3d12FlashMqa256DxilSize};
                else
                    desc.CS = {kGgmlD3d12FlashMqa512Dxil, kGgmlD3d12FlashMqa512DxilSize};
                if (FAILED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&target)))) {
                    err = "mqa-pipeline";
                    return false;
                }
            }
            pipeline = target.Get();
        }
        const auto started = Clock::now();
        auto pack = [&](unsigned slot, const ggml_tensor* x, UINT rows, UINT heads, UINT bytes,
                        UINT first = 0, UINT row = 0) {
            auto* out = cpu(slot);
            const auto* in =
                static_cast<const unsigned char*>(x->data) + first * x->nb[2] + row * x->nb[1];
            if ((heads == 1 || x->nb[2] == bytes) && x->nb[1] == heads * bytes) {
                std::memcpy(out, in, rows * heads * bytes);
            } else if (x->nb[2] == bytes) {
                for (UINT r = 0; r < rows; ++r)
                    std::memcpy(out + r * heads * bytes, in + r * x->nb[1], heads * bytes);
            } else {
                for (UINT r = 0; r < rows; ++r)
                    for (UINT h = 0; h < heads; ++h)
                        std::memcpy(out + (r * heads + h) * bytes, in + r * x->nb[1] + h * x->nb[2],
                                    bytes);
            }
        };
        pack(1, q, n, heads, dim * 4);

        pack(4, mask, n, 1, keys * 2);
        // Repeat a valid query and its mask to fill the final shader group.
        // Padded rows never leave scratch and do not enter the KV cache.
        const UINT padded = decode ? 1u : (n + 15u) & ~15u;
        for (UINT r = n; r < padded; ++r) {
            auto repeat = [&](UINT slot, UINT stride) {
                auto* base = cpu(slot);
                std::memcpy(base + r * stride, base + (n - 1) * stride, stride);
            };
            repeat(1, stride);
            repeat(4, keys * 2);
        }
        // Prefill splits heads so every query attends over all keys.
        // Decode splits at a tile boundary and performs one global softmax merge.
        const UINT passes = split ? 2u : 1u;
        const UINT queries = halves ? 12u : heads, staged = halves ? 4u : kv_heads;
        auto begin = started;
        Clock::duration packing{}, submitting{};
        for (UINT pass = 0; pass < passes; ++pass) {
            const UINT row = decode ? pass * dory_keys : 0;
            const UINT count = decode && split ? (pass ? keys - row : dory_keys) : keys;
            const UINT first = halves ? pass * staged : 0;
            pack(2, k, count, staged, dim * 2, first, row);
            pack(3, v, count, staged, dim * 2, first, row);
            const auto packed = Clock::now();
            packing += packed - begin;
            if (!reset_list(pipeline, err))
                return false;
            cl->SetComputeRootSignature(root.Get());
            cl->SetComputeRoot32BitConstant(0, keys, 0);
            cl->SetComputeRoot32BitConstants(0, 1, dst->op_params, 1);
            for (UINT i = 0; i < 5; ++i) {
                UINT64 delta = 0;
                if (halves && i < 2)
                    delta = pass * queries * dim * sizeof(float);
                if (row && i == 4)
                    delta = row * sizeof(std::uint16_t);
                if (row && i == 0)
                    delta = (row / 64) * 24 * 130 * sizeof(float);
                cl->SetComputeRootUnorderedAccessView(2 + i, gpu_address(i) + delta);
            }
            if (decode) {
                // The first 4096 floats hold the final result. Even 512 tiles
                // of 8 x 514 floats fit in the remaining space before Q.
                static_assert((4096 + (mqa_keys / 64) * 8 * 514) * sizeof(float) <= offsets[1]);
                cl->Dispatch(queries, count / 64, 1);
                D3D12_RESOURCE_BARRIER barrier{};
                barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                barrier.UAV.pResource = scratch.Get();
                cl->ResourceBarrier(1, &barrier);
                if (pass + 1 == passes) {
                    if (row)
                        cl->SetComputeRootUnorderedAccessView(2, gpu_address(0));
                    cl->SetPipelineState(dory ? dory_merge.Get() : merge.Get());
                    cl->Dispatch(queries, dory ? 1u : 4u, 1);
                }
            } else {
                cl->Dispatch(queries, padded / 16, 1);
            }
            if (!close_list(err) || !execute(err))
                return false;
            // execute waits for the fence before CPU reuse of K, V and partials.
            begin = Clock::now();
            submitting += begin - packed;
        }
        const auto completed = begin;
        const auto* output = reinterpret_cast<const float*>(mapped);
        auto* cpu = static_cast<float*>(dst->data);
        const UINT count = n * heads * dim;
        if (!xllama::prefill_finite(output, count) ||
            (compare && !xllama::prefill_finite(cpu, count))) {
            err = "nonfinite";
            return false;
        }
        if (compare) {
            if ((dory || n % 64 || (mqa && calls % 35 < 5)) && !check_tail(dst, output, n, keys)) {
                err = "reference";
                return false;
            }
            for (UINT i = 0; i < count; ++i)
                worst = std::max(worst, std::abs(output[i] - cpu[i]));
        } else {
            std::memcpy(cpu, output, n * stride);
        }
        pack_time += packing;
        submit_time += submitting;
        output_time += Clock::now() - completed;
        auto ms = [](Clock::duration elapsed) {
            return std::to_string(std::chrono::duration<double, std::milli>(elapsed).count());
        };
        ++calls;
        if (dory)
            ++dory_calls;
        if (decode)
            dory ? ++dory_tokens : ++decode_calls;
        if (dim == 256)
            ++local_calls;
        if (dim == 512)
            ++global_calls;
        if (calls == 1 || (decode && (decode_calls == 1 || decode_calls % 56 == 0)) ||
            calls % (mqa    ? 35
                     : dory ? 9
                            : 36) ==
                0)
            log_output("[xllama] gqa_gpu: calls=" + std::to_string(calls) +
                       " kv_passes=" + std::to_string(passes) +
                       " dory24=" + std::to_string(dory_calls) + " rows=" + std::to_string(n) +
                       " keys=" + std::to_string(keys) + " compare=" + std::to_string(compare) +
                       " max_abs=" + std::to_string(worst) + " pack_ms=" + ms(pack_time) +
                       " submit_wait_ms=" + ms(submit_time) + " output_ms=" + ms(output_time) +
                       " reference_abs=" + std::to_string(reference_error) + " dory_decode=" +
                       std::to_string(dory_tokens) + " decode512=" + std::to_string(decode_calls) +
                       " mqa256=" + std::to_string(local_calls) + " mqa512=" +
                       std::to_string(global_calls) + " late512=" + std::to_string(late_calls) +
                       " skip_masked=" + std::to_string(mqa_variant != 0) +
                       " mqa_variant=" + std::to_string(mqa_variant) + "\n");
        return true;
    }
};

struct PrefillCache {
    struct Release {
        void operator()(PrefillCommands* cmd) const noexcept {
            if (!cmd->pending())
                delete cmd;
        }
    };
    std::mutex mutex;
    std::unique_ptr<PrefillCommands, Release> state;
};

PrefillCache& prefill_cache() {
    static PrefillCache cache;
    return cache;
}

bool prefill_offload(ggml_tensor* dst, bool compare) noexcept {
    try {
        auto& cache = prefill_cache();
        std::lock_guard<std::mutex> guard(cache.mutex);
        auto& state = cache.state;
        if (!state)
            state.reset(new PrefillCommands);
        auto* g = ready_gpu.load(std::memory_order_acquire);
        if (!g || !g->init.ok || g->lifetime.disabled || state->disabled || state->pending())
            return false;
        std::string err;
        // A disabled Dory experiment is not a GPU error. Avoid nine fallback logs per token.
        if (dst->src[0]->ne[1] == 1 && dst->src[0]->ne[2] == 24 && state->mapped &&
            !state->dory_decode)
            return false;
        if ((!state->mapped && !state->init(*g, err)) || !state->dispatch(dst, compare, err)) {
            state->disabled = err != "layout" && err != "dory-pipeline" && err != "mqa-pipeline";
            log_output("[xllama] gqa_gpu: fallback " + err + "\n");
            return false;
        }
        return true;
    } catch (...) {
        return false;
    }
}

bool init_gpu(Gpu& g) {
    std::string& err = g.init.error;
    std::optional<D3d12BackendOptions> supplied;
    {
        std::lock_guard<std::mutex> lock(supplied_device_mu);
        g.device = supplied_device.device;
        g.queue = supplied_device.queue;
        supplied_device = {};
        g.init.stage_limit = init_stage_limit;
        supplied = supplied_options;
    }
    // The one place the backend learns its opt-ins: the caller's options, or
    // the knob files in LocalState. Each stage below uses the field it needs.
    const D3d12BackendOptions options = supplied ? *supplied : read_d3d12_backend_options();
    if (!g.device) {
        g.queue.Reset(); // a queue belongs to the device it came with
        g.device = d3d12c::create_device(&err);
    }
    if (!g.device)
        return false;
    g.init.luid = g.device->GetAdapterLuid();
    g.init.shader_model = d3d12c::query_shader_model(g.device.Get());
    D3D12_FEATURE_DATA_ARCHITECTURE1 arch = {};
    const HRESULT arch_hr =
        g.device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &arch, sizeof(arch));
    if (FAILED(arch_hr)) {
        err = d3d12c::hr_message("CheckFeatureSupport(ARCHITECTURE1)", arch_hr);
        return false;
    }
    g.init.architecture = arch;
    if (!arch.CacheCoherentUMA) {
        // D3D12_Host relies on a CPU-cached GPU-visible heap (D1: cc_uma=1 on Series S).
        err = "adapter is not cache-coherent UMA";
        return false;
    }
    // Every kernel is cs_6_4 (dot4add_i8packed): decline before any PSO work.
    err = d3d12_shader_model_decline_reason(g.init.shader_model);
    if (!err.empty())
        return false;
    if (stop_after(g, D3d12InitStage::device))
        return false;
    const bool creates_queue = !g.queue;
    HRESULT queue_hr = S_OK;
    const bool queue_ready = g.init_queue(&err, &queue_hr);
    if (creates_queue)
        g.init.direct_queue_create_hr = queue_hr;
    if (!queue_ready)
        return false;
    if (stop_after(g, D3d12InitStage::queue))
        return false;
    if (!g.init_list(&err))
        return false;
    HRESULT hr = g.cl->Close();
    if (FAILED(hr)) {
        err = d3d12c::hr_message("Close(initial command list)", hr);
        return false;
    }
    if (stop_after(g, D3d12InitStage::list))
        return false;
    g.options.rope = options.rope;
    bool swiglu = options.segment && options.gpu_quant && options.swiglu;
    bool flash_decode = options.flash_decode;
    const bool extended = g.options.rope || swiglu;
    g.pipelines.root =
        d3d12c::create_backend_root_sig(g.device.Get(), extended, &err, flash_decode);
    if (!g.pipelines.root && flash_decode) {
        log_output("[xllama] d3d12: Flash Attention root unavailable: " + err + "\n");
        flash_decode = false;
        err.clear();
        g.pipelines.root = d3d12c::create_backend_root_sig(g.device.Get(), extended, &err);
    }
    if (!g.pipelines.root && extended) {
        log_output("[xllama] d3d12: extended activation root unavailable: " + err + "\n");
        g.options.rope = false;
        swiglu = false;
        err.clear();
        g.pipelines.root = d3d12c::create_backend_root_sig(g.device.Get(), false, &err);
    }
    if (!g.pipelines.root)
        return false;
    if (stop_after(g, D3d12InitStage::root))
        return false;
    const void* blobs[kPsoCount][2] = {{kGgmlD3d12MmvQ40T64Dxil, kGgmlD3d12MmvQ40T128Dxil},
                                       {kGgmlD3d12MmvQ4KT64Dxil, kGgmlD3d12MmvQ4KT128Dxil},
                                       {kGgmlD3d12MmvQ6KT64Dxil, kGgmlD3d12MmvQ6KT128Dxil},
                                       {kGgmlD3d12MmvQ5KT64Dxil, kGgmlD3d12MmvQ5KT128Dxil},
                                       {kGgmlD3d12MmvIq4XsT64Dxil, kGgmlD3d12MmvIq4XsT128Dxil},
                                       {kGgmlD3d12MmvIq3XxsT64Dxil, kGgmlD3d12MmvIq3XxsT128Dxil},
                                       {kGgmlD3d12MmvQ80T64Dxil, kGgmlD3d12MmvQ80T128Dxil}};
    const size_t sizes[kPsoCount][2] = {
        {kGgmlD3d12MmvQ40T64DxilSize, kGgmlD3d12MmvQ40T128DxilSize},
        {kGgmlD3d12MmvQ4KT64DxilSize, kGgmlD3d12MmvQ4KT128DxilSize},
        {kGgmlD3d12MmvQ6KT64DxilSize, kGgmlD3d12MmvQ6KT128DxilSize},
        {kGgmlD3d12MmvQ5KT64DxilSize, kGgmlD3d12MmvQ5KT128DxilSize},
        {kGgmlD3d12MmvIq4XsT64DxilSize, kGgmlD3d12MmvIq4XsT128DxilSize},
        {kGgmlD3d12MmvIq3XxsT64DxilSize, kGgmlD3d12MmvIq3XxsT128DxilSize},
        {kGgmlD3d12MmvQ80T64DxilSize, kGgmlD3d12MmvQ80T128DxilSize}};
    const char* pso_names[kPsoCount] = {"q4_0",   "q4_k",    "q6_k", "q5_k",
                                        "iq4_xs", "iq3_xxs", "q8_0"};
    g.pipelines.optional_mmv = 0;
    for (int i = 0; i < kPsoCount; ++i) {
        bool both = true;
        for (int wd = 0; wd < 2; ++wd) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.pipelines.root.Get();
            pd.CS.pShaderBytecode = blobs[i][wd];
            pd.CS.BytecodeLength = sizes[i][wd];
            hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pipelines.pso[i][wd]));
            if (FAILED(hr)) {
                if (i < kPsoRequiredCount) {
                    err = d3d12c::hr_message("CreateComputePipelineState", hr);
                    return false;
                }
                log_output("[xllama] d3d12: optional " + std::string(pso_names[i]) +
                           (wd ? " t128" : " t64") + " pipeline unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", hr) +
                           " — type stays on CPU\n");
                both = false;
                break;
            }
        }
        if (i >= kPsoRequiredCount) {
            if (both) {
                g.pipelines.optional_mmv |= 1u << (i - kPsoRequiredCount);
            } else {
                g.pipelines.pso[i][0].Reset();
                g.pipelines.pso[i][1].Reset();
            }
        }
    }
    if (stop_after(g, D3d12InitStage::pipelines_mmv))
        return false;
    {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.pipelines.root.Get();
        pd.CS.pShaderBytecode = kGgmlD3d12GetRowsQ6KDxil;
        pd.CS.BytecodeLength = kGgmlD3d12GetRowsQ6KDxilSize;
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pipelines.pso_get_rows));
        if (FAILED(hr)) {
            err = d3d12c::hr_message("CreateComputePipelineState", hr);
            return false;
        }
    }
    g.options.prefill_columns = options.prefill_columns;
    if (g.options.prefill_columns >= 4) {
        #include "ggml_d3d12_mmv_q4_k_c4_joint_stripe_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_k_c4_joint_stripe_t64_dxil.h"
        #include "ggml_d3d12_mmv_q6_k_c4_joint_stripe_t128_dxil.h"
        #include "ggml_d3d12_mmv_q6_k_c4_joint_stripe_t64_dxil.h"
        const int stripe_mode = ::xllama::read_local_int("d3d12-k-stripe.txt", 0);
        log_output("[xllama] d3d12: k_stripe=" + std::to_string(stripe_mode) + "\n");
        const bool joint = ::xllama::read_local_int("d3d12-k-joint.txt", 0) == 1;
        log_output("[xllama] d3d12: k_joint=" + std::to_string(int(joint)) + "\n");
        const void* c4_blobs[kPsoRequiredCount][2] = {
            {kGgmlD3d12MmvQ40C4T64Dxil, kGgmlD3d12MmvQ40C4T128Dxil},
            {(stripe_mode & 1) ? kGgmlD3d12MmvQ4KC4JointStripeT64Dxil
             : joint           ? kGgmlD3d12MmvQ4KC4JointT64Dxil
                               : kGgmlD3d12MmvQ4KC4T64Dxil,
             (stripe_mode & 1) ? kGgmlD3d12MmvQ4KC4JointStripeT128Dxil
             : joint           ? kGgmlD3d12MmvQ4KC4JointT128Dxil
                               : kGgmlD3d12MmvQ4KC4T128Dxil},
            {(stripe_mode & 2) ? kGgmlD3d12MmvQ6KC4JointStripeT64Dxil
             : joint           ? kGgmlD3d12MmvQ6KC4JointT64Dxil
                               : kGgmlD3d12MmvQ6KC4T64Dxil,
             (stripe_mode & 2) ? kGgmlD3d12MmvQ6KC4JointStripeT128Dxil
             : joint           ? kGgmlD3d12MmvQ6KC4JointT128Dxil
                               : kGgmlD3d12MmvQ6KC4T128Dxil}};
        const size_t c4_sizes[kPsoRequiredCount][2] = {
            {kGgmlD3d12MmvQ40C4T64DxilSize, kGgmlD3d12MmvQ40C4T128DxilSize},
            {(stripe_mode & 1) ? kGgmlD3d12MmvQ4KC4JointStripeT64DxilSize
             : joint           ? kGgmlD3d12MmvQ4KC4JointT64DxilSize
                               : kGgmlD3d12MmvQ4KC4T64DxilSize,
             (stripe_mode & 1) ? kGgmlD3d12MmvQ4KC4JointStripeT128DxilSize
             : joint           ? kGgmlD3d12MmvQ4KC4JointT128DxilSize
                               : kGgmlD3d12MmvQ4KC4T128DxilSize},
            {(stripe_mode & 2) ? kGgmlD3d12MmvQ6KC4JointStripeT64DxilSize
             : joint           ? kGgmlD3d12MmvQ6KC4JointT64DxilSize
                               : kGgmlD3d12MmvQ6KC4T64DxilSize,
             (stripe_mode & 2) ? kGgmlD3d12MmvQ6KC4JointStripeT128DxilSize
             : joint           ? kGgmlD3d12MmvQ6KC4JointT128DxilSize
                               : kGgmlD3d12MmvQ6KC4T128DxilSize}};
        for (int i = 0; i < kPsoRequiredCount && g.options.prefill_columns >= 4; ++i) {
            for (int wd = 0; wd < 2; ++wd) {
                D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
                pd.pRootSignature = g.pipelines.root.Get();
                pd.CS.pShaderBytecode = c4_blobs[i][wd];
                pd.CS.BytecodeLength = c4_sizes[i][wd];
                hr = g.device->CreateComputePipelineState(&pd,
                                                          IID_PPV_ARGS(&g.pipelines.pso_c4[i][wd]));
                if (FAILED(hr)) {
                    // The experiment must not take the backend down: keep the
                    // single-column kernels for every column count.
                    log_output("[xllama] d3d12: four-column prefill unavailable: " +
                               d3d12c::hr_message("CreateComputePipelineState(c4)", hr) + "\n");
                    g.options.prefill_columns = 1;
                    break;
                }
            }
        }
        if (g.options.prefill_columns == 1)
            for (auto& row : g.pipelines.pso_c4)
                for (auto& p : row)
                    p.Reset();
    }
    if (g.options.prefill_columns >= 8) {
        const D3D12_SHADER_BYTECODE code[][2] = {
            {{kGgmlD3d12MmvQ40C8T64Dxil, kGgmlD3d12MmvQ40C8T64DxilSize},
             {kGgmlD3d12MmvQ40C8T128Dxil, kGgmlD3d12MmvQ40C8T128DxilSize}},
            {{kGgmlD3d12MmvQ40C8ReduceT64Dxil, kGgmlD3d12MmvQ40C8ReduceT64DxilSize},
             {kGgmlD3d12MmvQ40C8ReduceT128Dxil, kGgmlD3d12MmvQ40C8ReduceT128DxilSize}},
            {{kGgmlD3d12MmvQ40C8StreamT64Dxil, kGgmlD3d12MmvQ40C8StreamT64DxilSize},
             {kGgmlD3d12MmvQ40C8StreamT128Dxil, kGgmlD3d12MmvQ40C8StreamT128DxilSize}},
            {{kGgmlD3d12MmvQ40C8LoadT64Dxil, kGgmlD3d12MmvQ40C8LoadT64DxilSize},
             {kGgmlD3d12MmvQ40C8LoadT128Dxil, kGgmlD3d12MmvQ40C8LoadT128DxilSize}}};
        const auto create = [&](int mode) {
            for (int wd = 0; wd < 2; ++wd) {
                D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
                pd.pRootSignature = g.pipelines.root.Get();
                pd.CS = code[mode][wd];
                hr = g.device->CreateComputePipelineState(&pd,
                                                          IID_PPV_ARGS(&g.pipelines.pso_c8[wd]));
                if (FAILED(hr)) {
                    log_output("[xllama] d3d12: eight-column prefill unavailable: " +
                               d3d12c::hr_message("CreateComputePipelineState(c8)", hr) + "\n");
                    for (auto& p : g.pipelines.pso_c8)
                        p.Reset();
                    return false;
                }
            }
            return true;
        };
        const int mode = options.c8_reduce;
        if ((mode >= 1 && mode <= 3) && create(mode))
            g.options.c8_reduce = mode;
        else {
            g.options.c8_reduce = 0;
            if (!create(0))
                g.options.prefill_columns = 4;
        }
    }
    if (g.options.prefill_columns == 16) {
        const D3D12_SHADER_BYTECODE code[] = {
            {kGgmlD3d12MmvQ40C16T64Dxil, kGgmlD3d12MmvQ40C16T64DxilSize},
            {kGgmlD3d12MmvQ40C16T128Dxil, kGgmlD3d12MmvQ40C16T128DxilSize}};
        for (int wd = 0; wd < 2; ++wd) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
            pd.pRootSignature = g.pipelines.root.Get();
            pd.CS = code[wd];
            hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pipelines.pso_c16[wd]));
            if (FAILED(hr)) {
                log_output("[xllama] d3d12: sixteen-column prefill unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState(c16)", hr) + "\n");
                g.options.prefill_columns = 8;
                for (auto& p : g.pipelines.pso_c16)
                    p.Reset();
                break;
            }
        }
    }
    log_output("[xllama] d3d12: prefill_columns=" + std::to_string(g.options.prefill_columns) +
               "\n");
    g.options.bias_add = options.bias_add;
    if (g.options.bias_add) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.pipelines.root.Get();
        pd.CS.pShaderBytecode = kGgmlD3d12AddBiasF32Dxil;
        pd.CS.BytecodeLength = kGgmlD3d12AddBiasF32DxilSize;
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pipelines.pso_add_bias));
        if (FAILED(hr)) {
            log_output("[xllama] d3d12: bias ADD unavailable: " +
                       d3d12c::hr_message("CreateComputePipelineState", hr) + "\n");
            g.options.bias_add = false;
        }
    }
    log_output(std::string("[xllama] d3d12: bias_add=") + (g.options.bias_add ? "1" : "0") + "\n");
    if (g.options.rope) { // knob read before the root signature, which it shapes
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.pipelines.root.Get();
        pd.CS.pShaderBytecode = kGgmlD3d12RopeF32Dxil;
        pd.CS.BytecodeLength = kGgmlD3d12RopeF32DxilSize;
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pipelines.pso_rope));
        if (FAILED(hr)) {
            log_output("[xllama] d3d12: ROPE unavailable: " +
                       d3d12c::hr_message("CreateComputePipelineState", hr) + "\n");
            g.options.rope = false;
        }
    }
    log_output(std::string("[xllama] d3d12: rope=") + (g.options.rope ? "1" : "0") + "\n");
    // GPU q8 activation quantize (ADR 0017): both blobs or neither, so a
    // missing pipeline keeps every matmul on the CPU quantize.
    g.options.gpu_quant = options.gpu_quant;
    if (g.options.gpu_quant) {
        const D3D12_SHADER_BYTECODE blobs[2] = {
            {kGgmlD3d12QuantizeQ80Dxil, kGgmlD3d12QuantizeQ80DxilSize},
            {kGgmlD3d12QuantizeQ8KDxil, kGgmlD3d12QuantizeQ8KDxilSize}};
        for (int i = 0; i < 2 && g.options.gpu_quant; ++i) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.pipelines.root.Get();
            pd.CS = blobs[i];
            hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pipelines.pso_quant[i]));
            if (FAILED(hr)) {
                log_output("[xllama] d3d12: GPU quantize unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", hr) + "\n");
                g.options.gpu_quant = false;
            }
        }
        if (!g.options.gpu_quant)
            for (auto& p : g.pipelines.pso_quant)
                p.Reset();
    }
    log_output(std::string("[xllama] d3d12: gpu_quant=") + (g.options.gpu_quant ? "1" : "0") +
               "\n");
    // Retain the normal C8 pipeline for CPU-packed and short inputs.
    if (options.c8_reduce == 4 && g.options.gpu_quant && g.options.prefill_columns == 8) {
        const D3D12_SHADER_BYTECODE packed[] = {
            {kGgmlD3d12MmvQ40C8PackT64Dxil, kGgmlD3d12MmvQ40C8PackT64DxilSize},
            {kGgmlD3d12MmvQ40C8PackT128Dxil, kGgmlD3d12MmvQ40C8PackT128DxilSize},
            {kGgmlD3d12QuantizeQ8PackDxil, kGgmlD3d12QuantizeQ8PackDxilSize}};
        for (int i = 0; i < 3; ++i) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
            pd.pRootSignature = g.pipelines.root.Get();
            pd.CS = packed[i];
            auto& target = i == 2 ? g.pipelines.pso_quant_pack : g.pipelines.pso_c8_pack[i];
            hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&target));
            if (FAILED(hr))
                break;
        }
        if (SUCCEEDED(hr))
            g.options.c8_reduce = 4;
        else
            log_output("[xllama] d3d12: packed Q8 unavailable\n");
    }
    log_output("[xllama] d3d12: c8_reduce=" + std::to_string(g.options.c8_reduce) + "\n");
    g.options.segment = options.segment;
    if (g.options.segment && options.rms_norm) {
        const auto create = [&](D3D12_SHADER_BYTECODE code, ComPtr<ID3D12PipelineState>& pipeline) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.pipelines.root.Get();
            pd.CS = code;
            return SUCCEEDED(g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pipeline)));
        };
        if (!create({kGgmlD3d12RmsNormF32Dxil, kGgmlD3d12RmsNormF32DxilSize},
                    g.pipelines.pso_rms_norm) ||
            !create({kGgmlD3d12BroadcastMulF32Dxil, kGgmlD3d12BroadcastMulF32DxilSize},
                    g.pipelines.pso_broadcast_mul) ||
            !create({kGgmlD3d12RmsNormMulF32Dxil, kGgmlD3d12RmsNormMulF32DxilSize},
                    g.pipelines.pso_rms_norm_mul)) {
            g.pipelines.pso_rms_norm.Reset();
            g.pipelines.pso_broadcast_mul.Reset();
            g.pipelines.pso_rms_norm_mul.Reset();
            log_output("[xllama] d3d12: RMS_NORM/MUL pipelines unavailable\n");
        }
    }
    if (flash_decode) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.pipelines.root.Get();
        pd.CS = {kGgmlD3d12FlashDecodeDxil, kGgmlD3d12FlashDecodeDxilSize};
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pipelines.pso_flash_decode));
        if (FAILED(hr))
            log_output("[xllama] d3d12: Flash Attention pipeline unavailable\n");
    }
    log_output(std::string("[xllama] d3d12: flash_decode=") +
               (g.pipelines.pso_flash_decode ? "1" : "0") + "\n");
    g.options.gemma_output =
        options.gemma_output && d3d12_optional_mmv_ready(GGML_TYPE_Q8_0, g.pipelines.optional_mmv);
    g.options.gemma_mqa_variant = options.gemma_mqa_variant;
    g.options.gemma_decode = options.gemma_decode;
    if (options.gemma_projection) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = g.pipelines.root.Get();
        pd.CS = {kGgmlD3d12GemmaProjDxil, kGgmlD3d12GemmaProjDxilSize};
        g.options.gemma_projection = SUCCEEDED(g.device->CreateComputePipelineState(
            &pd, IID_PPV_ARGS(&g.pipelines.pso_gemma_projection)));
    }
    log_output("[xllama] d3d12: gemma_output=" + std::to_string(g.options.gemma_output) +
               " gemma_projection=" + std::to_string(g.options.gemma_projection) + "\n");
    if (swiglu && g.options.gpu_quant) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.pipelines.root.Get();
        pd.CS = {kGgmlD3d12SwiGluF32Dxil, kGgmlD3d12SwiGluF32DxilSize};
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pipelines.pso_swiglu));
        if (FAILED(hr))
            log_output("[xllama] d3d12: SwiGLU pipeline unavailable\n");
    }
    log_output(std::string("[xllama] d3d12: swiglu=") + (g.pipelines.pso_swiglu ? "1" : "0") +
               "\n");
    log_output(std::string("[xllama] d3d12: segment=") + (g.options.segment ? "1" : "0") + "\n");
    if (stop_after(g, D3d12InitStage::pipelines_other))
        return false;
    if (SUCCEEDED(g.queue->GetTimestampFrequency(&g.timing.ts_freq)) && g.timing.ts_freq > 0) {
        g.timing.ts = d3d12c::create_timestamp_heap(g.device.Get(), 2);
        g.timing.ts_rb = d3d12c::create_timestamp_readback(g.device.Get(), 2, "ts_rb", &err);
        if (!g.timing.ts || !g.timing.ts_rb) {
            g.timing.ts.Reset();
            g.timing.ts_rb.Reset();
            err.clear();
        }
    }
    if (stop_after(g, D3d12InitStage::timestamps))
        return false;
    g.options.dispatch_timing = options.dispatch_timing;
    log_output(std::string("[xllama] d3d12: dispatch_timing=") +
               (g.options.dispatch_timing ? "1" : "0") + "\n");
    g.scratch.staging = d3d12c::create_buffer(g.device.Get(), kStagingBytes, D3D12_HEAP_TYPE_UPLOAD,
                                              D3D12_RESOURCE_FLAG_NONE,
                                              D3D12_RESOURCE_STATE_GENERIC_READ, "staging", &err);
    g.scratch.readback = d3d12c::create_buffer(g.device.Get(), kStagingBytes,
                                               D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                                               D3D12_RESOURCE_STATE_COPY_DEST, "readback", &err);
    if (!g.scratch.staging || !g.scratch.readback) {
        Transfer::log_device_removed_once(g);
        return false;
    }
    void* p = nullptr;
    if (FAILED(g.scratch.staging->Map(0, nullptr, &p)))
        return false;
    g.scratch.staging_ptr = static_cast<std::uint8_t*>(p);
    if (FAILED(g.scratch.readback->Map(0, nullptr, &p)))
        return false;
    g.scratch.readback_ptr = static_cast<std::uint8_t*>(p);
    if (stop_after(g, D3d12InitStage::staging))
        return false;
    return true;
}

} // namespace

bool ggml_d3d12_retire_idle_prefill() {
    auto& cache = prefill_cache();
    std::lock_guard<std::mutex> guard(cache.mutex);
    auto& state = cache.state;
    if (!state || state->disabled || state->pending() || !state->mapped)
        return false;

    state.reset();
    return true;
}

namespace d3d12_detail {

Gpu& gpu() {
    // Ordinary shutdown releases the backend. A process with an unresolved
    // transfer must leave the queue, command objects and buffers to OS teardown.
    struct Owner {
        alignas(Gpu) unsigned char storage[sizeof(Gpu)];
        Gpu* state = new (storage) Gpu;
        ~Owner() {
            if (!state->lifetime.submission.pending()) {
                // Later static destructors must not reach a destroyed state.
                ready_gpu.store(nullptr, std::memory_order_release);
                state->~Gpu();
            }
        }
    };
    static Owner owner;
    Gpu& g = *owner.state;
    static std::once_flag once;
    std::call_once(once, [&g] {
        g.init.ok = init_gpu(g);
        ready_gpu.store(&g, std::memory_order_release);
        if (g.init.ok)
            ggml_cpu_set_gqa_offload(prefill_offload, g.options.gemma_decode);
    });
    return g;
}

} // namespace d3d12_detail

bool ggml_d3d12_set_options(const D3d12BackendOptions& options) {
    std::lock_guard<std::mutex> lock(supplied_device_mu);
    if (ready_gpu.load(std::memory_order_acquire))
        return false;
    supplied_options = options;
    return true;
}

bool ggml_d3d12_set_device(D3d12BackendDevice device) {
    std::lock_guard<std::mutex> lock(supplied_device_mu);
    if (ready_gpu.load(std::memory_order_acquire))
        return false;
    // A queue belongs to the device that created it: without that device the
    // backend would drop it and create its own, and the caller would believe
    // its queue is in use.
    if (device.queue && !device.device)
        return false;
    supplied_device = std::move(device);
    return true;
}

D3d12InitThrough ggml_d3d12_init_through(D3d12InitStage last) {
    D3d12InitThrough r;
    const std::size_t want = static_cast<std::size_t>(last) + 1;
    const std::size_t init_want = std::min(want, kD3d12InitGpuStageCount);
    {
        std::lock_guard<std::mutex> lock(supplied_device_mu);
        if (ready_gpu.load(std::memory_order_acquire)) {
            r.error = "the backend was already initialised in this process";
            return r;
        }
        init_stage_limit = init_want;
    }
    Gpu& g = gpu();
    r.device = g.device;
    r.stages = g.init.stages;
    if (r.stages < init_want) {
        r.error = g.init.error.empty() ? "init_gpu stopped without an error" : g.init.error;
        return r;
    }
    if (want == init_want)
        return r;
    // After init_gpu, the selftest's calls in its order: a registered backend
    // handle, then its matmul cases. Each handle is freed as the selftest frees
    // its own; a handle holds no D3D12 object.
    ggml_backend_t backend = ggml_d3d12_register() ? dev_init_backend(&kDevice, nullptr) : nullptr;
    if (!backend) {
        r.error = "ggml_d3d12_register: " +
                  (g.init.error.empty() ? std::string("backend disabled") : g.init.error);
        return r;
    }
    r.stages = static_cast<std::size_t>(D3d12InitStage::backend) + 1;
    std::vector<D3d12SelftestRow> rows;
    if (last == D3d12InitStage::first_dispatch)
        rows.push_back(run_case(backend, kSelftestCases[0]));
    ggml_backend_free(backend);
    if (last == D3d12InitStage::selftest)
        run_d3d12_selftest(&rows);
    if (last == D3d12InitStage::backend)
        return r;
    // The stage is the work done, not its numerical verdict: it is reached when
    // every case ran its kernels.
    if (rows.empty()) {
        r.error = "no selftest case ran";
        return r;
    }
    for (const auto& row : rows)
        if (!row.d3d12_ran) {
            r.error = row.type + ": " + (row.error.empty() ? "did not run" : row.error);
            return r;
        }
    r.stages = want;
    return r;
}

} // namespace xllama

    #endif // _WIN32

#endif // XLLAMA_USE_LLAMA
