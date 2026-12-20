// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/russian_keyboard.h"

#include <doctest/doctest.h>
#include <set>

TEST_CASE("Russian pad keyboard covers both alphabets exactly once") {
    std::set<wchar_t> lower, upper;
    for (auto row : xllama::russian_rows) {
        for (auto key : row) {
            CHECK(lower.insert(key).second);
            CHECK(upper.insert(xllama::russian_upper(key)).second);
        }
    }
    CHECK(lower.size() == 33);
    CHECK(upper.size() == 33);
    for (wchar_t key = L'а'; key <= L'я'; ++key) {
        CHECK(lower.count(key) == 1);
        CHECK(upper.count(key - L'а' + L'А') == 1);
    }
    CHECK(lower.count(L'ё') == 1);
    CHECK(xllama::russian_upper(L'ё') == L'Ё');
}

TEST_CASE("Russian pad keyboard backspaces one character from mixed prompts") {
    std::wstring draft = L"Qwen Ёж";
    draft.push_back(0xd83d);
    draft.push_back(0xde00);
    xllama::prompt_backspace(draft);
    CHECK(draft == L"Qwen Ёж");
    xllama::prompt_backspace(draft);
    CHECK(draft == L"Qwen Ё");
    draft.clear();
    xllama::prompt_backspace(draft);
    CHECK(draft.empty());
}

TEST_CASE("Russian D-pad reaches every home row key without skipping a row") {
    using namespace xllama;
    const auto middle = russian_rows[1].size();
    std::set<size_t> seen;
    for (size_t from : {russian_rows[0].size(), russian_rows[2].size(), size_t{12}}) {
        for (size_t i = 0; i < from; ++i) {
            const size_t j = russian_vertical_column(i, from, middle);
            REQUIRE(j < middle);
            seen.insert(j);
            const size_t back = russian_vertical_column(j, middle, from);
            CHECK(back <= i + 1);
            CHECK(i <= back + 1);
        }
    }
    CHECK(seen.size() == middle);
    CHECK(russian_rows[1][russian_vertical_column(0, 12, 11)] == L'ф');
    CHECK(russian_rows[1][russian_vertical_column(9, 10, 11)] == L'э');
}
