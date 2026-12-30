// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/moe_expert_stream.h"

#include "ggml-cpu.h"
#include "gguf.h"
#include "xllama/moe_streaming.h"

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <filesystem>
    #include <windows.h>
#else
    #include <fcntl.h>
    #include <sys/stat.h>
    #include <unistd.h>
#endif

namespace xllama {

namespace {

#ifdef _WIN32
// One synchronous reader per model. The coordinating thread owns all reads.
class WindowsReader final : public MoeExpertReader {
  public:
    explicit WindowsReader(const std::string& path) {
        const auto wpath = std::filesystem::u8path(path);
        WIN32_FILE_ATTRIBUTE_DATA attrs{};
        if (!GetFileAttributesExW(wpath.c_str(), GetFileExInfoStandard, &attrs))
            throw std::runtime_error("cannot stat expert file: " + std::to_string(GetLastError()));
        bytes_ = (static_cast<uint64_t>(attrs.nFileSizeHigh) << 32) | attrs.nFileSizeLow;
        CREATEFILE2_EXTENDED_PARAMETERS options{};
        options.dwSize = sizeof(options);
        options.dwFileAttributes = FILE_ATTRIBUTE_NORMAL;
        options.dwFileFlags = FILE_FLAG_RANDOM_ACCESS;
        h_ = CreateFile2(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, &options);
        if (h_ == INVALID_HANDLE_VALUE)
            throw std::runtime_error("cannot open expert file: " + std::to_string(GetLastError()));
    }

    ~WindowsReader() override {
        CloseHandle(h_);
    }
    WindowsReader(const WindowsReader&) = delete;
    WindowsReader& operator=(const WindowsReader&) = delete;
    uint64_t bytes() const noexcept {
        return bytes_;
    }
    size_t read(uint64_t offset, unsigned char* dst, size_t bytes) override {
        if (offset > bytes_ || bytes > bytes_ - offset)
            throw std::out_of_range("expert read beyond end of file");
        size_t done = 0;
        while (done < bytes) {
            const uint64_t start = offset + done;
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(start);
            ov.OffsetHigh = static_cast<DWORD>(start >> 32);
            const auto n = static_cast<DWORD>((std::min)(bytes - done, size_t{8} << 20));
            DWORD got = 0;
            if (!ReadFile(h_, dst + done, n, &got, &ov))
                throw std::runtime_error("expert read failed: " + std::to_string(GetLastError()));
            if (!got)
                break;
            done += got;
        }
        return done;
    }

  private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
    uint64_t bytes_ = 0;
};
using FileReader = WindowsReader;
#else
// Holds one open file for the stream's lifetime (MoeExpertReader contract).
class PosixReader final : public MoeExpertReader {
  public:
    explicit PosixReader(const std::string& path)
        : fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
        if (fd_ < 0)
            throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 0) {
            const int err = errno;
            ::close(fd_);
            throw std::runtime_error("cannot stat " + path + ": " + std::strerror(err));
        }
        bytes_ = static_cast<uint64_t>(st.st_size);
    }
    ~PosixReader() override {
        ::close(fd_);
    }
    PosixReader(const PosixReader&) = delete;
    PosixReader& operator=(const PosixReader&) = delete;

    uint64_t bytes() const noexcept {
        return bytes_;
    }

    size_t read(uint64_t offset, unsigned char* dst, size_t bytes) override {
        size_t done = 0;
        while (done < bytes) {
            if (offset + done > static_cast<uint64_t>(std::numeric_limits<off_t>::max()))
                throw std::runtime_error("expert offset beyond off_t");
            const ssize_t got =
                ::pread(fd_, dst + done, bytes - done, static_cast<off_t>(offset + done));
            if (got < 0) {
                if (errno == EINTR)
                    continue;
                throw std::runtime_error(std::string("expert read failed: ") +
                                         std::strerror(errno));
            }
            if (got == 0)
                break; // end of file: the cache refuses the short read
            done += static_cast<size_t>(got);
        }
        return done;
    }

  private:
    int fd_;
    uint64_t bytes_ = 0;
};

using FileReader = PosixReader;
#endif

// One outstanding read for an already routed expert. Only the coordinator
// sees cache slots. The worker writes to a separate bounded buffer.
class Lookahead final : public MoeExpertReader {
    FileReader& file;
    std::vector<unsigned char> data;
    std::mutex mutex;
    std::condition_variable cv;
    bool quit = false, busy = false;
    uint64_t offset = 0;
    size_t length = 0, got = 0;
    std::thread worker;
    void run() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv.wait(lock, [&] { return busy || quit; });
            if (quit)
                return;
            lock.unlock();
            try {
                got = file.read(offset, data.data(), length);
            } catch (...) {
                got = 0;
            }
            lock.lock();
            busy = false;
            cv.notify_one();
        }
    }

  public:
    explicit Lookahead(FileReader& f, size_t bytes)
        : file(f), data(bytes), worker([this] { run(); }) {}
    ~Lookahead() override {
        {
            std::lock_guard<std::mutex> lock(mutex);
            quit = true;
        }
        cv.notify_one();
        worker.join();
    }
    void start(uint64_t pos, size_t n) {
        if (n > data.size())
            return;
        std::lock_guard<std::mutex> lock(mutex);
        if (busy || length)
            return;
        offset = pos;
        length = n;
        busy = true;
        cv.notify_one();
    }
    size_t read(uint64_t pos, unsigned char* dst, size_t n) override {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return !busy; });
        const bool match = offset == pos && length == n && got == n;
        length = 0;
        lock.unlock();
        if (!match)
            return file.read(pos, dst, n);
        std::memcpy(dst, data.data(), n);
        return n;
    }
};

const char* role_base(MoeRole role) {
    switch (role) {
    case MoeRole::gate_exps:
        return "gate";
    case MoeRole::up_exps:
        return "up";
    case MoeRole::down_exps:
        return "down";
    case MoeRole::gate_up_exps:
        return "gate_up";
    }
    return "";
}

struct GgufDeleter {
    void operator()(gguf_context* g) const {
        gguf_free(g);
    }
};
struct GgmlDeleter {
    void operator()(ggml_context* c) const {
        ggml_free(c);
    }
};

struct Routed {
    std::string name;
    MoeExpertTensor descriptor;
    int64_t ne[4];
    size_t bytes = 0, pool = 0, index = 0;
    bool bound = false;
};

} // namespace

struct MoeExpertStream::Impl {
    FileReader reader;
    std::unique_ptr<Lookahead> ahead;
    MoeExpertStreamPlan plan;
    std::vector<Routed> routed;
    std::unordered_map<std::string, size_t> by_name;
    std::unordered_map<const ggml_tensor*, size_t> by_tensor;
    std::vector<std::unique_ptr<MoeExpertCache>> pools;
    MoeCacheCounters totals{};
    MoeExpertCache::Lease lease;
    const std::atomic_bool* stop = nullptr;
    std::string error;
    std::string pattern;
    llama_model_tensor_buft_override overrides[2]{};
    ggml_backend_buffer_type_t buft = nullptr;

    explicit Impl(const std::string& path) : reader(path) {}
    ~Impl() {
        lease.reset();
        pools.clear();
        ggml_backend_cpu_expert_stream_buffer_type_free(buft);
    }

    bool init_tensor(const ggml_tensor* t) {
        const auto it = by_name.find(ggml_get_name(t));
        if (it == by_name.end()) {
            error = std::string("tensor ") + ggml_get_name(t) + " is not a routed expert tensor";
            return false;
        }
        auto& r = routed[it->second];
        if (t->type != r.descriptor.type || t->ne[0] != r.ne[0] || t->ne[1] != r.ne[1] ||
            t->ne[2] != r.ne[2] || t->ne[3] != r.ne[3] ||
            static_cast<uint64_t>(t->nb[2]) * r.descriptor.experts != ggml_nbytes(t)) {
            error = "tensor " + r.name + " does not match its GGUF shape, type or packing";
            return false;
        }
        if (r.bound) {
            error = "tensor " + r.name + " allocated twice";
            return false;
        }
        r.bound = true;
        by_tensor[t] = it->second;
        return true;
    }

    const void* acquire(const ggml_tensor* t, int64_t expert) {
        try {
            if (lease.data())
                throw std::logic_error("an expert slice is already leased");
            const auto it = by_tensor.find(t);
            if (it == by_tensor.end())
                throw std::logic_error(std::string("unbound expert tensor ") + ggml_get_name(t));
            if (expert < 0)
                throw std::out_of_range("negative expert id");
            auto& r = routed.at(it->second);
            lease = pools.at(r.pool)->acquire(r.index, static_cast<uint64_t>(expert), stop);
            return lease.data();
        } catch (const std::exception& e) {
            error = std::string(ggml_get_name(t)) + " expert " + std::to_string(expert) + ": " +
                    e.what();
            return nullptr;
        }
    }

    void release() noexcept {
        lease.reset();
    }
};

namespace {
bool cb_init_tensor(void* ctx, const ggml_tensor* t) {
    return static_cast<MoeExpertStream::Impl*>(ctx)->init_tensor(t);
}
const void* cb_acquire(void* ctx, const ggml_tensor* t, int64_t expert) {
    return static_cast<MoeExpertStream::Impl*>(ctx)->acquire(t, expert);
}
void cb_ahead(void* ctx, const ggml_tensor* t, int64_t current, const int64_t* counts,
              int64_t n) noexcept {
    auto& p = *static_cast<MoeExpertStream::Impl*>(ctx);
    auto it = p.by_tensor.find(t);
    if (it == p.by_tensor.end())
        return;
    const auto& r = p.routed[it->second];
    for (int64_t i = current + 1; i < n; ++i) {
        if (!counts[i])
            continue;
        const auto id = static_cast<uint64_t>(i);
        if (id >= r.descriptor.experts)
            return;
        if (!p.pools[r.pool]->resident(r.index, id)) {
            p.ahead->start(r.descriptor.offset + id * r.bytes, r.bytes);
            return;
        }
    }
}
void cb_release(void* ctx, const ggml_tensor*, int64_t) {
    static_cast<MoeExpertStream::Impl*>(ctx)->release();
}
} // namespace

std::unique_ptr<MoeExpertStream> MoeExpertStream::open(const std::string& gguf_path,
                                                       const MoeExpertStreamOptions& options) {
    auto impl = std::make_unique<Impl>(gguf_path);
    ggml_context* meta_raw = nullptr;
    std::unique_ptr<gguf_context, GgufDeleter> gguf(
        gguf_init_from_file(gguf_path.c_str(), {true, &meta_raw}));
    std::unique_ptr<ggml_context, GgmlDeleter> meta(meta_raw);
    if (!gguf || !meta)
        throw std::runtime_error("cannot read the GGUF header of " + gguf_path);

    const auto split = gguf_find_key(gguf.get(), "split.count");
    if (split >= 0 && (gguf_get_kv_type(gguf.get(), split) != GGUF_TYPE_UINT16 ||
                       gguf_get_val_u16(gguf.get(), split) > 1))
        throw std::runtime_error("a split GGUF cannot be streamed");
    const auto arch_key = gguf_find_key(gguf.get(), "general.architecture");
    if (arch_key < 0)
        throw std::runtime_error("the GGUF has no general.architecture");
    if (gguf_get_kv_type(gguf.get(), arch_key) != GGUF_TYPE_STRING)
        throw std::runtime_error("the GGUF general.architecture is not a string");
    const std::string arch = gguf_get_val_str(gguf.get(), arch_key);
    const MoeArch* table = moe_arch(arch);
    if (!table)
        throw std::runtime_error("architecture " + arch + " is not supported for streaming");

    const uint64_t data_offset = gguf_get_data_offset(gguf.get());
    size_t slot_bytes = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf.get()); ++i) {
        const std::string name = gguf_get_tensor_name(gguf.get(), i);
        if (moe_is_unrouted_expert_tensor(arch, name))
            throw std::runtime_error("expert tensor " + name + " is not routed for " + arch);
        const auto role = moe_routed_role(arch, name);
        if (!role)
            continue;
        const ggml_tensor* t = ggml_get_tensor(meta.get(), name.c_str());
        if (!t)
            throw std::runtime_error("tensor " + name + " missing from the GGUF metadata");
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_Q4_K && t->type != GGML_TYPE_Q6_K &&
            t->type != GGML_TYPE_IQ1_S && t->type != GGML_TYPE_IQ2_XXS &&
            t->type != GGML_TYPE_IQ2_XS && t->type != GGML_TYPE_IQ2_S &&
            t->type != GGML_TYPE_NVFP4 && t->type != GGML_TYPE_Q2_0)
            throw std::runtime_error("expert tensor " + name + " has type " +
                                     ggml_type_name(t->type) +
                                     "; expert format not enabled for this build");
        if (t->ne[3] != 1 || t->ne[2] < 1 || !ggml_is_contiguous(t) ||
            static_cast<uint64_t>(t->nb[2]) * static_cast<uint64_t>(t->ne[2]) != ggml_nbytes(t))
            throw std::runtime_error("expert tensor " + name + " is not packed expert-major");
        Routed r;
        r.name = name;
        r.bytes = t->nb[2];
        r.descriptor = {*role,
                        t->type,
                        static_cast<uint64_t>(t->ne[0]),
                        static_cast<uint64_t>(t->ne[1]),
                        static_cast<uint64_t>(t->ne[2]),
                        data_offset + gguf_get_tensor_offset(gguf.get(), i)};
        for (int d = 0; d < 4; ++d)
            r.ne[d] = t->ne[d];
        slot_bytes = std::max(slot_bytes, static_cast<size_t>(t->nb[2]));
        impl->plan.routed_bytes += ggml_nbytes(t);
        impl->by_name.emplace(name, impl->routed.size());
        impl->routed.push_back(std::move(r));
    }
    if (impl->routed.empty())
        throw std::runtime_error("the GGUF has no routed expert tensor");

    // Zero slots selects size classes only for the budgeted Inkling experiment.
    const bool grouped = arch == "inkling2_loop" && !options.slots && options.budget_bytes;
    std::map<size_t, std::vector<size_t>> groups;
    for (size_t i = 0; i < impl->routed.size(); ++i)
        groups[grouped ? impl->routed[i].bytes : slot_bytes].push_back(i);
    size_t need = 0;
    MoeExpertReader* source = &impl->reader;
    if (grouped && options.ahead && slot_bytes < options.budget_bytes) {
        impl->ahead = std::make_unique<Lookahead>(impl->reader, slot_bytes);
        source = impl->ahead.get();
        need = slot_bytes;
    }
    for (auto& item : groups) {
        const size_t size = item.first;
        std::vector<MoeExpertTensor> desc;
        size_t count = 0;
        for (auto id : item.second) {
            auto& r = impl->routed[id];
            r.pool = impl->pools.size();
            r.index = desc.size();
            desc.push_back(r.descriptor);
            count += r.descriptor.experts;
        }
        const size_t slots = grouped
                                 ? static_cast<size_t>(static_cast<double>(options.budget_bytes) *
                                                       count / impl->plan.routed_bytes)
                                 : options.slots;
        size_t bytes = MoeExpertCache::required_bytes(desc.size(), slots, size);
        if (options.budget_bytes && bytes > options.budget_bytes - need)
            throw std::runtime_error("the expert cache needs " + std::to_string(need + bytes) +
                                     " bytes, above the budget of " +
                                     std::to_string(options.budget_bytes));
        need += bytes;
        impl->pools.push_back(std::make_unique<MoeExpertCache>(
            *source, impl->reader.bytes(), desc.data(), desc.size(), slots, size, bytes));
    }

    impl->plan.arch = arch;
    impl->plan.routed_tensors = impl->routed.size();
    impl->plan.slot_bytes = slot_bytes;
    impl->plan.cache_bytes = need;

    std::string roles;
    for (const auto role : table->roles)
        roles += std::string(roles.empty() ? "" : "|") + role_base(role);
    impl->pattern = "^blk\\.[0-9]+\\.ffn_(" + roles + ")_exps\\.weight$";

    const ggml_cpu_expert_provider provider{impl.get(), cb_init_tensor, cb_acquire, cb_release,
                                            impl->ahead ? cb_ahead : nullptr};
    impl->buft = ggml_backend_cpu_expert_stream_buffer_type_new(&provider);
    impl->overrides[0] = {impl->pattern.c_str(), impl->buft};
    impl->overrides[1] = {nullptr, nullptr};
    return std::unique_ptr<MoeExpertStream>(new MoeExpertStream(std::move(impl)));
}

MoeExpertStream::MoeExpertStream(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MoeExpertStream::~MoeExpertStream() = default;

const MoeExpertStreamPlan& MoeExpertStream::plan() const noexcept {
    return impl_->plan;
}

const llama_model_tensor_buft_override* MoeExpertStream::tensor_overrides() const noexcept {
    return impl_->overrides;
}

ggml_backend_buffer_type_t MoeExpertStream::buffer_type() const noexcept {
    return impl_->buft;
}

void MoeExpertStream::check_bound() const {
    if (!impl_->error.empty())
        throw std::runtime_error(impl_->error);
    for (const auto& r : impl_->routed)
        if (!r.bound)
            throw std::runtime_error("routed tensor " + r.name +
                                     " was not allocated in the expert-stream buffer");
}

void MoeExpertStream::set_stop(const std::atomic_bool* stop) noexcept {
    impl_->stop = stop;
}

const std::string& MoeExpertStream::error() const noexcept {
    return impl_->error;
}

const MoeCacheCounters& MoeExpertStream::counters() const noexcept {
    auto& sum = impl_->totals;
    sum = {};
    for (auto& p : impl_->pools) {
        const auto& c = p->counters();
        sum.requests += c.requests;
        sum.hits += c.hits;
        sum.requested_bytes += c.requested_bytes;
        sum.read_ns += c.read_ns;
        sum.hit_bytes += c.hit_bytes;
        sum.logical_read_bytes += c.logical_read_bytes;
        sum.evictions += c.evictions;
    }
    return sum;
}

} // namespace xllama
