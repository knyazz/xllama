// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once
#include "xllama/moe_expert_cache.h"
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace xllama {
// One outstanding read for one or two consecutive routed experts. Only the coordinator
// sees cache slots. The worker writes to a separate bounded buffer.
class Lookahead final : public MoeExpertReader {
    MoeExpertReader& file;
    std::vector<unsigned char> data;
    std::mutex mutex;
    std::condition_variable cv;
    bool quit = false, busy = false;
    uint64_t offset = 0;
    size_t length = 0, got = 0, consumed = 0, unit = 0;
    uint64_t pairs = 0;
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
    explicit Lookahead(MoeExpertReader& f, size_t bytes)
        : file(f), data(bytes), worker([this] { run(); }) {}
    ~Lookahead() override {
        {
            std::lock_guard<std::mutex> lock(mutex);
            quit = true;
        }
        cv.notify_one();
        worker.join();
    }
    uint64_t paired_reads() const noexcept {
        return pairs;
    }
    void start(uint64_t pos, size_t n, bool pair) {
        if (!n || n > data.size())
            return;
        std::lock_guard<std::mutex> lock(mutex);
        if (busy || length)
            return;
        offset = pos;
        unit = n;
        consumed = 0;
        length = pair && n <= data.size() / 2 ? 2 * n : n;
        busy = true;
        cv.notify_one();
    }
    size_t read(uint64_t pos, unsigned char* dst, size_t n) override {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return !busy; });
        // A change in routing, an intervening miss or a short read invalidates both halves.
        if (!length || got != length || n != unit || pos != offset + consumed) {
            length = 0;
            lock.unlock();
            return file.read(pos, dst, n);
        }
        std::memcpy(dst, data.data() + consumed, n);
        if (consumed)
            ++pairs;
        consumed += n;
        if (consumed == length)
            length = 0;
        return n;
    }
};

} // namespace xllama
