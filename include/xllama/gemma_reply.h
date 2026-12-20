// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include "xllama/reasoning_control.h"

#include <string>
#include <string_view>

namespace xllama {

inline constexpr int kGemmaAuto = 1;
inline constexpr int kGemmaReason = 2;
inline constexpr int kGemmaReasonTokens = 512;

inline std::wstring gemma_lower(std::wstring_view text) {
    std::wstring q(text);
    for (auto& ch : q) {
        if (ch >= L'А' && ch <= L'Я')
            ch = static_cast<wchar_t>(ch - L'А' + L'а');
        else if (ch >= L'A' && ch <= L'Z')
            ch = static_cast<wchar_t>(ch - L'A' + L'a');
    }
    return q;
}

// A conservative UI hint for short questions. Never inspect previous turns,
// documents, or code for incidental arithmetic. The user can override it.
inline bool gemma_reasoning(int mode, std::wstring_view text) {
    if (mode != kGemmaAuto)
        return mode == kGemmaReason;
    if (text.empty() || text.size() > 512 || text.find(L'`') != text.npos)
        return false;
    const auto q = gemma_lower(text);
    const auto has = [&](std::wstring_view part) { return q.find(part) != q.npos; };
    // Allow a short Python output question to include the example on
    // its own line. Never run the code. A reverse slice needs index tracking.
    if (has(L"python") && has(L"print(") && has(L"::-") &&
        (has(L"выведет") || has(L"output") || has(L"what does")) && !has(L"json") &&
        !has(L"переведи") && !has(L"translate") && !has(L"повтори") && !has(L"repeat") &&
        q.find(L'\n') == q.rfind(L'\n'))
        return true;
    if (has(L"\n"))
        return false;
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

// Short task hints only for the stock system prompt in Auto. Never insert
// user input into the system turn or rewrite the generated answer.
inline std::string_view gemma_task_hint(std::wstring_view text, bool reasoning) {
    if (text.empty() || text.size() > 512 || text.find(L'`') != text.npos)
        return {};
    const auto q = gemma_lower(text);
    const auto has = [&](std::wstring_view part) { return q.find(part) != q.npos; };
    if (has(L"объясни") || has(L"с пояснениями") || has(L"json") || has(L"/поиск ") ||
        has(L"/find ") || has(L"переведи") || has(L"translate ") || has(L"заглавн") ||
        has(L"прописны") || has(L"uppercase"))
        return {};
    if (reasoning && (has(L"да/нет") || has(L"да или нет") || has(L"день недели")))
        return " Keep reasoning brief. Use only the essential steps. For Russian common nouns and "
               "yes/no answers use lowercase.";
    if (reasoning)
        return {};
    // Keep the character example away from substring and count-limited replacements.
    const auto replace = q.find(L".replace(");
    const auto args = replace == q.npos ? std::wstring_view{} : text.substr(replace + 9);
    const bool simple = args.size() >= 5 && (args[0] == L'"' || args[0] == L'\'') &&
                        args[2] == args[0] && args[3] == L',' && args.rfind(L',') == 3;
    if (has(L"python") && simple && (has(L"выведет") || has(L"output") || has(L"print(")))
        return " Метод строки replace заменяет только первый аргумент вторым. Например, "
               "\"дом\".replace(\"о\",\"ы\") даёт дым. Оставь остальные символы на своих местах.";
    if (has(L"python") && has(L"bool(") && (has(L"выведет") || has(L"output") || has(L"print(")))
        return " In Python, bool of any nonempty string is True, regardless of its contents.";
    if (has(L"\n"))
        return {};
    if (has(L"кратк") && has(L"прилагательн") && has(L"женск") && !has(L"множествен"))
        return " Примеры кратких прилагательных женского рода: красивый — красива, быстрый — "
               "быстра, строгий — строга, умный — умна, верный — верна, вольный — вольна. Ответь "
               "только краткой формой.";
    if (has(L"внутри кавычек") && !has(L"с кавычками"))
        return " Извлекай содержимое без внешних кавычек, точно сохраняя внутренний текст. "
               "Например, «Дом!» → Дом!";
    if (!has(L"сколько") && !has(L"сумм") && has(L"цифр") && (has(L"последни") || has(L"первы")) &&
        (has(L"только") || has(L"выведи") || has(L"извлеки")))
        return " Извлеки ровно указанное количество символов с нужного края. Например, последние 3 "
               "цифры 123456 → 456.";
    if (has(L"точку с запятой") && has(L"возрастани"))
        return " Точка с запятой обозначается символом «;». Пример сортировки по возрастанию: 9 2 "
               "3 → 2;3;9.";
    if (has(L"словами") && has(L"число ") && (has(L"напиши") || has(L"запиши")) &&
        !has(L"с точкой") && !has(L"с большой"))
        return " Запиши числительное словами со строчной буквы, без точки.";
    return {};
}

// A request override always wins. The server calls this only for plain
// Gemma Q4_0 chat after validating reasoning fields and the token limit.
inline bool gemma_lan_auto_allowed(const ReasoningFields& fields, bool structured,
                                   std::string_view system) {
    return !structured && system.empty() && fields.effort == ReasoningSwitch::Absent &&
           fields.enable_thinking == ReasoningSwitch::Absent && !*fields.budget.key;
}
} // namespace xllama
