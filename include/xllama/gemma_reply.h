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

// Keep the extra reasoning cost limited to short case-selection tasks.
inline bool gemma_case_question(std::wstring_view q) {
    const auto has = [&](std::wstring_view part) { return q.find(part) != q.npos; };
    if (has(L"\n") || has(L"объясни") || has(L"предложени") || has(L"множествен") ||
        has(L"переведи") || has(L"повтори") || has(L"json") || has(L"translate") ||
        has(L"repeat") || has(L"/find ") || has(L"/поиск ") || has(L"python"))
        return false;
    return (has(L"выбери") && has(L" по ") && has(L" / по ")) ||
           (has(L"творительный падеж") && has(L"единственного числа") &&
            (has(L"поставь") || has(L"просклоняй")) && has(L"«") && has(L"о»"));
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
    // its own line. Never run the code. Slices, ranges and distinct counts can need intermediate
    // steps.
    if (has(L"python") && has(L"print(") &&
        (has(L"::-") || has(L"print(len(set(") || has(L"print(sum(range(")) &&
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
    if (gemma_case_question(q))
        return true;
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
    if (reasoning && gemma_case_question(q))
        return " Think briefly about the Russian grammar rule, then return only the correct form.";
    if (reasoning && (has(L"да/нет") || has(L"да или нет") || has(L"день недели")))
        return " Keep reasoning brief. Use only the essential steps. For Russian common nouns and "
               "yes/no answers use lowercase.";
    if (reasoning && has(L"python")) {
        if (has(L"print(len(set(") || has(L"print(sum(range("))
            return " Think in one equation only. No explanation, no restating or verification. "
                   "List unique items once or expand the range once and give stdout immediately.";
    }
    if (reasoning && has(L"только число") && !has(L"\n") && q.find_first_of(L"+-*/") != q.npos &&
        q.find_first_of(L"0123456789") != q.npos)
        return " Use a single short calculation in your reasoning. Do not repeat the problem. "
               "Return just the number.";
    if (reasoning)
        return {};
    // The optional count changes the replacement semantics.
    const auto replace = q.find(L".replace(");
    if (replace != q.npos && has(L"python") &&
        (has(L"выведет") || has(L"output") || has(L"print("))) {
        auto args = text.substr(replace + 9);
        const auto literal = [&args]() {
            while (!args.empty() && args.front() == L' ')
                args.remove_prefix(1);
            if (args.empty() || (args.front() != L'"' && args.front() != L'\''))
                return false;
            const auto end = args.find(args.front(), 1);
            if (end == args.npos || args.substr(1, end - 1).find_first_of(L"\\\n") != args.npos)
                return false;
            args.remove_prefix(end + 1);
            return true;
        };
        if (literal() && !args.empty() && args.front() == L',') {
            args.remove_prefix(1);
            if (!literal())
                return {};
            if (!args.empty() && args.front() == L',') {
                args.remove_prefix(1);
                while (!args.empty() && args.front() == L' ')
                    args.remove_prefix(1);
                if (args.substr(0, 2) == L"1)")
                    return " For Python str.replace(old,new,1) replace just the leftmost match and "
                           "copy the tail unchanged. Example: \"test\".replace(\"t\",\"b\",1) → "
                           "best.";
            } else if (!args.empty() && args.front() == L')')
                return " Apply Python str.replace to ALL matches. Examples: "
                       "\"коко\".replace(\"ко\",\"да\") → дада, \"лес\".replace(\"а\",\"б\") → "
                       "лес, "
                       "\"ababa\".replace(\"ab\",\"x\") → xxa. Output only the resulting string.";
        }
    }
    if (has(L"python") && has(L"bool(") && (has(L"выведет") || has(L"output") || has(L"print(")))
        return " In Python, bool of any nonempty string is True, regardless of its contents.";
    if (has(L"\n"))
        return {};
    if (has(L"творительный падеж") && has(L"единственного числа") &&
        (has(L"поставь") || has(L"просклоняй")) && !has(L"предложени") && !has(L"множествен"))
        return " Творительный падеж единственного числа отвечает на вопрос чем? Склоняй по "
               "аналогии: "
               "озеро → озером, ведро → ведром, доска → доской, шкаф → шкафом. Только одно слово, "
               "строчными буквами.";
    if (has(L"исправь") && has(L"если ошибок нет") && has(L"напиши"))
        return " При проверке текста сначала определи, есть ли ошибка. Если ошибок нет, верни "
               "именно указанный маркер без изменений.";
    if (has(L"в слове") && has(L"какой знак между") && has(L"только"))
        return " Примеры: в слове «съёмка» между с и ё — ъ, в слове «бельё» между л и ё — ь. "
               "Ответь одним знаком.";
    if (has(L"слева") && has(L"справа") && has(L"цифрой") && (has(L"котор") || has(L"какой по сч")))
        return " Считай с единицы. Пример: если всего 7 предметов, то второй слева будет шестым "
               "справа, так как 7 − 2 + 1 = 6.";
    if (has(L"кратк") && has(L"прилагательн") && has(L"женск") && !has(L"множествен"))
        return " Примеры кратких прилагательных женского рода: красивый — красива, быстрый — "
               "быстра, строгий — строга, умный — умна, верный — верна, вольный — вольна. Ответь "
               "только краткой формой. Не пиши полную форму на -ая или -яя.";
    if (has(L"внутри кавычек") && !has(L"с кавычками"))
        return " Return just the raw text between the delimiters. No quotation marks, no angle "
               "quotes. Example input «Город № 7», output Город № 7";
    if (has(L"среднюю пару цифр") && has(L"только") && q.find(L'-') != q.rfind(L'-') &&
        q.rfind(L'-') - q.find(L'-') == 3)
        return " Строка вида AB-CD-EF состоит из трёх пар. Вторая пара находится между дефисами. "
               "Пример: 12-34-56 → 34.";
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
