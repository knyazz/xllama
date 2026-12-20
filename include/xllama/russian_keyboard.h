// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <string>
#include <string_view>

namespace xllama {

inline constexpr std::array<std::wstring_view, 3> russian_rows = {L"йцукенгшщзхъ", L"фывапролджэ",
                                                                  L"ячсмитьбюё"};

// Project the key centre onto the adjacent row. XAML's spatial search can
// otherwise prefer a key two rows away in the staggered layout.
inline constexpr size_t russian_vertical_column(size_t col, size_t from, size_t to) {
    return (2 * col + 1) * to / (2 * from);
}

inline constexpr wchar_t russian_upper(wchar_t key) {
    return key == L'ё' ? L'Ё' : static_cast<wchar_t>(key - L'а' + L'А');
}

// Edit a copy until the user accepts. A prompt may already contain emoji
// from the system keyboard, represented by two UTF-16 units on Xbox.
inline void prompt_backspace(std::wstring& draft) {
    if (draft.empty())
        return;
    const auto last = draft.back();
    draft.pop_back();
    if (!draft.empty() && last >= 0xdc00 && last <= 0xdfff && draft.back() >= 0xd800 &&
        draft.back() <= 0xdbff)
        draft.pop_back();
}

} // namespace xllama
