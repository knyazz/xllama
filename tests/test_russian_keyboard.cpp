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
