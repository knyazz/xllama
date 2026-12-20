// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include <string_view>

namespace xllama {

inline constexpr int kGemmaAuto = 1;
inline constexpr int kGemmaReason = 2;
inline constexpr int kGemmaReasonTokens = 512;

// A conservative UI hint for short questions. Never inspect previous turns,
// documents, or code for incidental arithmetic. The user can override it.
inline bool gemma_reasoning(int mode, std::wstring_view text) {
    if (mode != kGemmaAuto)
        return mode == kGemmaReason;
    if (text.empty() || text.size() > 512 || text.find_first_of(L"\n`") != text.npos)
        return false;
    std::wstring q(text);
    for (auto& ch : q) {
        if (ch >= L'А' && ch <= L'Я')
            ch = static_cast<wchar_t>(ch - L'А' + L'а');
        else if (ch >= L'A' && ch <= L'Z')
            ch = static_cast<wchar_t>(ch - L'A' + L'a');
    }
    const auto has = [&](std::wstring_view part) { return q.find(part) != q.npos; };
    for (auto skip :
         {L"/поиск ", L"/find ", L"заявк", L"записей ", L"записи ", L"record ", L"records ",
          L"json", L"переведи", L"print(", L"python ", L"повтори", L"translate ", L"repeat "})
        if (has(skip))
            return false;
    for (auto cue :
         {L"вычисл",     L"рассчита",     L"посчитай",    L"реши ",         L"докажи",
          L"обоснуй",    L"вероятност",   L"уравнен",     L"площадь",       L"периметр",
          L"среднее ",   L"нод ",         L"в степени",   L"скидк",         L"минимальн",
          L"максимальн", L"минимум",      L"сколько ",    L"обязательно ",  L"следует ли ",
          L"сравни ",    L"продолжи ряд", L"% от ",       L"% of ",         L"calculate ",
          L"solve ",     L"prove ",       L"probability", L"how many ",     L"minimum ",
          L"maximum ",   L"average ",     L"must it ",    L"does it follow"})
        if (has(cue))
            return true;
    if ((has(L"выше ") && has(L"ниже ")) || (has(L"левее ") && has(L"правее ")) ||
        (has(L"через ") && (has(L"дней") || has(L"час"))) || (has(L"если ") && has(L"то ")) ||
        (has(L"if ") && has(L"then ")))
        return true;
    // At least two operands. A lone number or a hyphenated date is insufficient.
    const bool subtract = has(L" - ") || q.find(L'-') == q.rfind(L'-');
    bool operand = false;
    bool op = false;
    for (wchar_t ch : q) {
        if (ch >= L'0' && ch <= L'9') {
            if (op)
                return true;
            operand = true;
        } else if (operand && ((subtract && ch == L'-') ||
                               std::wstring_view(L"+*/×÷^%=").find(ch) != q.npos)) {
            op = true;
        } else if (ch != L' ' && ch != L'.' && ch != L',') {
            operand = op = false;
        }
    }
    return false;
}
} // namespace xllama
