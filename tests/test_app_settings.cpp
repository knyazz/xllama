// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/app_settings.h"
#include "xllama/gemma_reply.h"
#include "xllama/prompt_budget.h"
#include "xllama/reasoning_control.h"

#include <doctest/doctest.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>

using xllama::AppSettings;
using xllama::format_app_settings;
using xllama::parse_app_settings;

namespace {
bool rejected(const xllama::AppSettingsLoad& r, const std::string& key) {
    return std::find(r.rejected.begin(), r.rejected.end(), key) != r.rejected.end();
}
} // namespace

TEST_CASE("app settings: a file written by the previous serializer reads back the same") {
    // Byte-for-byte the shape SaveSettings produced before this model existed.
    const std::string legacy = "{\n"
                               "  \"system_prompt\": \"Be brief.\\nAnswer in \\\"English\\\".\",\n"
                               "  \"model\": \"lfm25-350m\",\n"
                               "  \"kv_reuse\": false,\n"
                               "  \"debug_dashboard\": true,\n"
                               "  \"routing\": 2,\n"
                               "  \"gpu_model\": \"smollm2-360m-dml-fp16-v2\",\n"
                               "  \"diffuse_taesd_vae\": true,\n"
                               "  \"diffuse_seed\": 3000000000,\n"
                               "  \"sampling\": {\n"
                               "    \"temperature\": 0.70,\n"
                               "    \"top_p\": 0.95,\n"
                               "    \"top_k\": 50,\n"
                               "    \"repetition_penalty\": 1.15,\n"
                               "    \"n_predict\": 1024\n"
                               "  }\n"
                               "}\n";
    const auto r = parse_app_settings(legacy);
    CHECK(r.error.empty());
    CHECK(r.rejected.empty());
    const AppSettings& s = r.settings;
    CHECK(s.system_prompt == "Be brief.\nAnswer in \"English\".");
    CHECK(s.model == "lfm25-350m");
    CHECK_FALSE(s.kv_reuse);
    CHECK(s.debug_dashboard);
    CHECK(s.routing == 2);
    CHECK(s.diffuse_taesd_vae);
    CHECK(s.diffuse_seed == 3000000000u);
    CHECK_FALSE(s.train_on_lan_samples); // absent in an older file: off
    // Values other than the old writer's defaults were the user's choice.
    CHECK(*s.sampling.temperature == doctest::Approx(0.70f));
    CHECK(*s.sampling.top_p == doctest::Approx(0.95f));
    CHECK(*s.sampling.top_k == 50);
    CHECK(*s.sampling.repetition_penalty == doctest::Approx(1.15f));
    CHECK(s.n_predict == 1024);
}

TEST_CASE("app settings: a pre-schema file's default sampling values inherit the model's") {
    // The old writer saved all four whether the user chose them or not.
    const auto r = parse_app_settings(R"({"sampling": {"temperature": 0.8, "top_p": 0.9,
                                          "top_k": 40, "repetition_penalty": 1.1,
                                          "n_predict": 512}})");
    CHECK(r.rejected.empty());
    CHECK(r.settings.sampling.empty());
    // Mixed: the changed value stays the user's, the untouched ones inherit.
    const auto mixed = parse_app_settings(R"({"sampling": {"temperature": 0.3, "top_p": 0.9,
                                              "top_k": 40, "repetition_penalty": 1.1}})");
    CHECK(*mixed.settings.sampling.temperature == doctest::Approx(0.3f));
    CHECK_FALSE(mixed.settings.sampling.top_p);
    CHECK_FALSE(mixed.settings.sampling.top_k);
    CHECK_FALSE(mixed.settings.sampling.repetition_penalty);
}

TEST_CASE("app settings: from schema 2 a value equal to the global default is still the user's") {
    const auto r = parse_app_settings(R"({"schema": 2, "sampling": {"temperature": 0.8}})");
    REQUIRE(r.settings.sampling.temperature);
    CHECK(*r.settings.sampling.temperature == doctest::Approx(0.8f));
    CHECK_FALSE(r.settings.sampling.top_k);
}

TEST_CASE("app settings: the writer stores only the user's sampling values") {
    AppSettings s;
    s.sampling.top_k = 64;
    const std::string text = format_app_settings(s);
    CHECK(text.find("\"schema\": 2") != std::string::npos);
    CHECK(text.find("\"top_k\": 64") != std::string::npos);
    CHECK(text.find("temperature") == std::string::npos);
    CHECK(text.find("repetition_penalty") == std::string::npos);
    CHECK(parse_app_settings(text).settings == s);
}

TEST_CASE("app settings: round trip keeps every field, floats included") {
    AppSettings s;
    s.system_prompt = "Prompt with \"quotes\", a \\ backslash, a tab\t, and unicode: café 漢字 🚀";
    s.model = "qwen25-coder-1.5b";
    s.kv_reuse = false;
    s.debug_dashboard = true;
    s.routing = 1;
    s.gpu_model = "other-gpu-model";
    s.diffuse_taesd_vae = true;
    s.diffuse_seed = 4294967295u;
    s.train_on_lan_samples = true;
    s.sampling.temperature = 0.925f; // the old %.2f writer saved this as 0.93
    s.sampling.top_p = 0.333f;
    s.sampling.top_k = 7;
    s.sampling.repetition_penalty = 1.05f;
    s.n_predict = 2048;
    s.dictation_language = "it";
    s.dictation_model = "whisper-small-dml-fp16";
    s.dictation_device = "\\\\?\\SWD#MMDEVAPI#{0.0.1.00000000}.{guid}";
    s.reasoning_budget = 512;
    const std::string text = format_app_settings(s);
    CHECK(text.back() == '\n');
    const auto r = parse_app_settings(text);
    CHECK(r.error.empty());
    CHECK(r.rejected.empty());
    CHECK(r.settings == s);
    // Human-readable: the shortest form of each float, not its double expansion.
    CHECK(text.find("0.925") != std::string::npos);
    CHECK(text.find("0.92500") == std::string::npos);
}

TEST_CASE("app settings: missing keys keep the defaults") {
    const auto r = parse_app_settings("{}");
    CHECK(r.error.empty());
    CHECK(r.rejected.empty());
    CHECK(r.settings == AppSettings{});
    CHECK(r.settings.model.empty()); // caller falls back to model.txt / default id
    // No default dictation language, model or microphone (ADR 0016 §7).
    CHECK(r.settings.dictation_language.empty());
    CHECK(r.settings.dictation_model.empty());
    CHECK(r.settings.dictation_device.empty());
}

TEST_CASE("app settings: the dictation language must be a Whisper code or empty") {
    const auto ok = parse_app_settings(R"({"dictation_language": "it"})");
    CHECK(ok.rejected.empty());
    CHECK(ok.settings.dictation_language == "it");
    CHECK(parse_app_settings(R"({"dictation_language": ""})").rejected.empty());
    for (const char* bad :
         {R"({"dictation_language": "italian"})", R"({"dictation_language": "IT"})",
          R"({"dictation_language": "xx"})", R"({"dictation_language": 7})"}) {
        const auto r = parse_app_settings(bad);
        CHECK_MESSAGE(rejected(r, "dictation_language"), bad);
        CHECK(r.settings.dictation_language.empty());
    }
    const auto model = parse_app_settings(R"({"dictation_model": 3, "dictation_device": false})");
    CHECK(rejected(model, "dictation_model"));
    CHECK(rejected(model, "dictation_device"));
}

TEST_CASE("app settings: malformed JSON gives the defaults and an error, never throws") {
    for (const char* bad : {"", "not json", "{\"routing\": 2,", "[1,2,3]", "\"text\"", "null"}) {
        const auto r = parse_app_settings(bad);
        CHECK_FALSE(r.error.empty());
        CHECK(r.settings == AppSettings{});
    }
}

TEST_CASE("app settings: a wrong type or out-of-range value rejects only that field") {
    const auto r = parse_app_settings(R"({
        "routing": 7,
        "kv_reuse": "yes",
        "diffuse_seed": -1,
        "model": 42,
        "system_prompt": "kept",
        "sampling": {"temperature": 9.5, "top_p": 0.5, "top_k": 0, "n_predict": 1e9,
                     "repetition_penalty": "high"}
    })");
    CHECK(r.error.empty());
    const AppSettings d;
    CHECK(r.settings.routing == d.routing);
    CHECK(r.settings.kv_reuse == d.kv_reuse);
    CHECK(r.settings.diffuse_seed == d.diffuse_seed);
    CHECK(r.settings.model == d.model);
    CHECK(r.settings.system_prompt == "kept");
    CHECK_FALSE(r.settings.sampling.temperature); // rejected: inherits
    CHECK(*r.settings.sampling.top_p == doctest::Approx(0.5f));
    CHECK_FALSE(r.settings.sampling.top_k);
    CHECK(r.settings.n_predict == d.n_predict);
    CHECK_FALSE(r.settings.sampling.repetition_penalty);
    for (const char* key : {"routing", "kv_reuse", "diffuse_seed", "model", "sampling.temperature",
                            "sampling.top_k", "sampling.n_predict", "sampling.repetition_penalty"})
        CHECK_MESSAGE(rejected(r, key), key);
    CHECK_FALSE(rejected(r, "sampling.top_p"));
}

TEST_CASE("app settings: the legacy 1/0 booleans still read") {
    const auto r = parse_app_settings(R"({"kv_reuse": 0, "debug_dashboard": 1,
                                          "diffuse_taesd_vae": 1})");
    CHECK(r.rejected.empty());
    CHECK_FALSE(r.settings.kv_reuse);
    CHECK(r.settings.debug_dashboard);
    CHECK(r.settings.diffuse_taesd_vae);
}

TEST_CASE("app settings: unknown keys are ignored at any depth") {
    // The old token scanner stopped at the first space of an unknown value and
    // then read fragments of it as keys.
    const auto r = parse_app_settings(R"({
        "future_note": "a value with spaces, commas, and \"routing\": 1 inside",
        "future_obj": {"routing": 1, "nested": [1, {"top_k": 3}]},
        "routing": 2
    })");
    CHECK(r.error.empty());
    CHECK(r.rejected.empty());
    CHECK(r.settings.routing == 2);
    CHECK_FALSE(r.settings.sampling.top_k);
}

TEST_CASE("app settings: integral floats and fractional ints") {
    const auto r = parse_app_settings(R"({"routing": 1.0, "sampling": {"temperature": 1,
                                          "top_k": 40.5}})");
    CHECK(r.settings.routing == 1); // a whole number written as 1.0 is accepted
    CHECK(*r.settings.sampling.temperature == doctest::Approx(1.0f));
    CHECK_FALSE(r.settings.sampling.top_k); // 40.5 is not an integer
    CHECK(rejected(r, "sampling.top_k"));
}

// bench/configs/settings-modern.json is a preset users copy over their
// settings.json. It must carry only the values it deliberately overrides: a key
// that restates a default pins today's value (a sampling value would stop the
// model's catalogue sampling from applying) and goes stale when the default is
// retuned. So every key but "schema" must, on its own, change the settings.
TEST_CASE("app settings: the settings-modern preset holds only real overrides") {
    std::ifstream in(SETTINGS_MODERN_JSON_PATH);
    REQUIRE(in.good());
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const auto whole = parse_app_settings(text);
    REQUIRE(whole.error.empty());
    CHECK(whole.rejected.empty());

    const nlohmann::json preset = nlohmann::json::parse(text);
    REQUIRE(preset.is_object());
    for (const auto& [key, value] : preset.items()) {
        if (key == "schema")
            continue;
        if (value.is_object()) {
            for (const auto& [sub, sub_value] : value.items()) {
                INFO("preset key ", key, ".", sub);
                nlohmann::json one = {{"schema", 2}, {key, {{sub, sub_value}}}};
                CHECK_FALSE(parse_app_settings(one.dump()).settings == AppSettings{});
            }
            continue;
        }
        INFO("preset key ", key);
        nlohmann::json one = {{"schema", 2}, {key, value}};
        CHECK_FALSE(parse_app_settings(one.dump()).settings == AppSettings{});
    }
    // A sampling value is always the user's own from schema 2, so it changes
    // the settings even when it restates the global default; that copy is the
    // drift this test exists to stop.
    namespace sd = xllama::sampling_defaults;
    const auto& smp = whole.settings.sampling;
    CHECK_FALSE(smp.temperature == std::optional<float>(sd::kTemperature));
    CHECK_FALSE(smp.top_p == std::optional<float>(sd::kTopP));
    CHECK_FALSE(smp.top_k == std::optional<int>(sd::kTopK));
    CHECK_FALSE(smp.repetition_penalty == std::optional<float>(sd::kRepetitionPenalty));
    // The two overrides the preset exists for (docs/recommended-config.md).
    CHECK(whole.settings.routing == 2);
    CHECK(whole.settings.diffuse_taesd_vae);
}

TEST_CASE("app settings: reasoning budget (#680) is off unless set, and range-checked") {
    CHECK(AppSettings{}.reasoning_budget == xllama::kReasoningBudgetOff);
    // A file from before the setting existed: no budget.
    CHECK(parse_app_settings(R"({"sampling": {"n_predict": 1024}})").settings.reasoning_budget ==
          xllama::kReasoningBudgetOff);
    // Written explicitly, off included, so the file says what the app does.
    CHECK(format_app_settings(AppSettings{}).find("\"reasoning_budget\": -1") != std::string::npos);
    for (int ok : {0, 512, xllama::settings_limits::kReasoningBudgetMax, -1}) {
        const auto r =
            parse_app_settings(R"({"sampling": {"reasoning_budget": )" + std::to_string(ok) + "}}");
        CHECK(r.rejected.empty());
        CHECK(r.settings.reasoning_budget == ok);
    }
    for (const char* bad : {"-2", "2048", "12.5", "\"512\"", "true"}) {
        const auto r =
            parse_app_settings(std::string(R"({"sampling": {"reasoning_budget": )") + bad + "}}");
        CHECK_MESSAGE(rejected(r, "sampling.reasoning_budget"), bad);
        CHECK(r.settings.reasoning_budget == xllama::kReasoningBudgetOff);
    }
}

TEST_CASE("app settings: the selected model is settings.json's, else model.txt's") {
    using xllama::selected_model_id;
    CHECK(selected_model_id(std::string(R"({"model":"personalized"})"), "lfm25-350m") ==
          "personalized");
    CHECK(selected_model_id(std::string(R"({"model":""})"), "lfm25-350m") == "lfm25-350m");
    CHECK(selected_model_id(std::string(R"({"kv_reuse":true})"), "lfm25-350m") == "lfm25-350m");
    CHECK(selected_model_id(std::string("not json"), "lfm25-350m") == "lfm25-350m");
    CHECK(selected_model_id(std::nullopt, "lfm25-350m") == "lfm25-350m");
    CHECK(selected_model_id(std::nullopt, "").empty());
}

TEST_CASE("app settings: the dictation fields and the reasoning budget are independent") {
    // Both branches added a field to the same file (#1089 dictation, #1099
    // reasoning budget): each must read, write and reject on its own.
    const auto both = parse_app_settings(
        R"({"dictation_language": "it", "dictation_model": "whisper-small-dml-fp16",
            "dictation_device": "mic-1", "sampling": {"reasoning_budget": 256}})");
    CHECK(both.rejected.empty());
    CHECK(both.settings.reasoning_budget == 256);
    CHECK(both.settings.dictation_language == "it");
    CHECK(both.settings.dictation_model == "whisper-small-dml-fp16");
    CHECK(both.settings.dictation_device == "mic-1");
    const std::string text = format_app_settings(both.settings);
    CHECK(text.find("\"reasoning_budget\": 256") != std::string::npos);
    CHECK(text.find("\"dictation_language\": \"it\"") != std::string::npos);

    // A bad dictation language leaves the budget alone, and the other way round.
    const auto bad_lang = parse_app_settings(
        R"({"dictation_language": "italian", "sampling": {"reasoning_budget": 256}})");
    CHECK(rejected(bad_lang, "dictation_language"));
    CHECK_FALSE(rejected(bad_lang, "sampling.reasoning_budget"));
    CHECK(bad_lang.settings.reasoning_budget == 256);
    const auto bad_budget = parse_app_settings(
        R"({"dictation_language": "en", "sampling": {"reasoning_budget": "lots"}})");
    CHECK(rejected(bad_budget, "sampling.reasoning_budget"));
    CHECK_FALSE(rejected(bad_budget, "dictation_language"));
    CHECK(bad_budget.settings.dictation_language == "en");
}

TEST_CASE("Qwen reply modes persist independently from manual limits") {
    const std::string id = "qwen3-4b-q4km";
    CHECK(parse_app_settings(R"({"sampling":{"n_predict":1024}})").settings.qwen_reply_mode == 0);
    CHECK_FALSE(xllama::qwen_reply_mode(id, 0));
    CHECK_FALSE(xllama::qwen_reply_mode(id, -1));
    CHECK_FALSE(xllama::qwen_reply_mode(id, 5));
    CHECK_FALSE(xllama::qwen_reply_mode("other", 4));
    for (const int index : {1, 2, 3, 4}) {
        AppSettings s;
        s.qwen_reply_mode = index;
        s.n_predict = 768;
        s.reasoning_budget = 128;
        CHECK(parse_app_settings(format_app_settings(s)).settings == s);
        const auto* mode = xllama::qwen_reply_mode(id, index);
        REQUIRE(mode);
        CHECK(mode->total == (256 << index));
        CHECK(mode->reasoning == (index == 1 ? -1 : mode->total / 4));
        const auto fmt = xllama::chat_format_for(id, mode->reasoning >= 0);
        CHECK(fmt.strip_thinking_content == (index > 1));
        CHECK(xllama::chat_reasoning_budget(mode->reasoning, id, fmt.strip_thinking_content,
                                            true) == mode->reasoning);
        CHECK(xllama::gui_max_tokens(mode->total, 12288) == mode->total);
        CHECK(xllama::budget_fits(12287 - mode->total, mode->total, 12288));
        CHECK_FALSE(xllama::budget_fits(12288 - mode->total, mode->total, 12288));
    }
    const auto bad = parse_app_settings(R"({"sampling":{"qwen_reply_mode":5}})");
    CHECK(rejected(bad, "sampling.qwen_reply_mode"));
    CHECK(bad.settings.qwen_reply_mode == 0);
}

TEST_CASE("Gemma reply modes round trip separately from Qwen and only auto classifies") {
    using namespace xllama;
    CHECK(parse_app_settings("{}").settings.gemma_reply_mode == 0);
    for (int i : {0, kGemmaAuto, kGemmaReason}) {
        AppSettings cfg;
        cfg.gemma_reply_mode = i;
        cfg.qwen_reply_mode = 4;
        CHECK(parse_app_settings(format_app_settings(cfg)).settings == cfg);
    }
    const auto bad = parse_app_settings(R"({"sampling":{"gemma_reply_mode":3}})");
    CHECK(rejected(bad, "sampling.gemma_reply_mode"));
    CHECK(bad.settings.gemma_reply_mode == 0);
    CHECK_FALSE(gemma_reasoning(0, L"23 * 42"));
    CHECK(gemma_reasoning(kGemmaReason, L"Explain this\n42"));
    for (auto q : {L"37 * 89", L"20% от 80", L"15% of 200", L"82-13", L"Реши уравнение",
                   L"ВЫЧИСЛИ корень", L"What is the probability of two heads?",
                   L"Сколько секунд в часе?", L"Если A больше B, то верно ли обратное?"})
        CHECK(gemma_reasoning(kGemmaAuto, q));
    for (auto q : {L"Привет", L"2026-03-20", L"Повтори 3+8", L"Translate 2+3",
                   L"/поиск Сколько записей 13 и 16?", L"Record 10 is 5*3.\nHow many?",
                   L"print(2*3)\nWhat does this print?", L"print(8*7)", L"Выведи JSON 1+2"})
        CHECK_FALSE(gemma_reasoning(kGemmaAuto, q));
    CHECK_FALSE(gemma_reasoning(kGemmaAuto, std::wstring(513, L'x') + L" 2+3"));
}

TEST_CASE("Gemma hints distinguish task types and avoid documents and explicit formatting") {
    using namespace xllama;
    for (auto q : {L"Напиши число 350 словами", L"Краткая форма прилагательного, женский род",
                   L"Python output: print('abc'.replace('a','b'))", L"Что внутри кавычек «Москва»?",
                   L"Выведи первые 2 цифры 5643", L"Python output: print(bool(''))",
                   L"По возрастанию через точку с запятой без пробелов: 10 5 3"})
        CHECK_FALSE(gemma_task_hint(q, false).empty());
    for (auto q :
         {L"Что нового?", L"Напиши число словами ЗАГЛАВНЫМИ", L"Как работает bool()?",
          L"Как использовать Python str.replace()?", L"Краткая форма прилагательного, мужской род",
          L"Переведи: внутри кавычек", L"Заметка\nПервые 3 цифры, только",
          L"/поиск только последние цифры", L"Верни JSON с числом словами"})
        CHECK(gemma_task_hint(q, false).empty());
    CHECK(gemma_task_hint(std::wstring(513, L'x') + L" внутри кавычек", false).empty());
    CHECK_FALSE(gemma_task_hint(L"Какой день недели через 8 дней?", true).empty());
    CHECK(gemma_task_hint(L"Кто выше всех?", true).empty());
    CHECK(gemma_task_hint(L"13 * 17", false).empty());
}

TEST_CASE("Gemma Auto reasons about distinct counts and range sums only in short output tasks") {
    using namespace xllama;
    for (auto q : {L"Python output?\nprint(len(set([1,1,3])))",
                   L"Что выведет Python?\nprint(sum(range(2,8,2)))"}) {
        CHECK(gemma_reasoning(kGemmaAuto, q));
        CHECK_FALSE(gemma_reasoning(0, q));
        CHECK_FALSE(gemma_task_hint(q, true).empty());
        CHECK(gemma_task_hint(q, false).empty());
    }
    CHECK_FALSE(gemma_reasoning(kGemmaAuto, L"Python output JSON: print(len(set(s)))"));
    CHECK_FALSE(gemma_reasoning(kGemmaAuto, L"Python output?\nx=1\nprint(sum(range(x)))"));
    CHECK_FALSE(gemma_task_hint(L"81/3 Только число.", true).empty());
    CHECK(gemma_task_hint(L"81/3", true).empty());
    for (auto q : {L"Исправь фразу. Если ошибок нет, напиши ОК.",
                   L"В слове какой знак между буквами? Только знак.",
                   L"Пятый слева который справа? Цифрой."})
        CHECK_FALSE(gemma_task_hint(q, false).empty());
    CHECK(gemma_task_hint(L"Что слева и справа?", false).empty());
    CHECK(gemma_task_hint(L"Исправь текст", false).empty());
}

TEST_CASE("Gemma LAN Auto respects explicit choices and structured replies") {
    using namespace xllama;
    CHECK(gemma_lan_auto_allowed({}, false, ""));
    CHECK_FALSE(gemma_lan_auto_allowed({}, true, ""));
    CHECK_FALSE(gemma_lan_auto_allowed({}, false, "Client instructions"));
    for (auto body : {R"({"reasoning_effort":"none"})", R"({"reasoning_effort":"high"})",
                      R"({"chat_template_kwargs":{"enable_thinking":false}})",
                      R"({"chat_template_kwargs":{"enable_thinking":true}})",
                      R"({"reasoning_budget_tokens":100})"})
        CHECK_FALSE(gemma_lan_auto_allowed(read_reasoning_fields(body), false, ""));
}

TEST_CASE("Gemma Auto reasons about reverse strides and limits replacement hints") {
    using namespace xllama;
    const auto code = L"What does Python output?\nprint('xyz'[::-1])";
    CHECK(gemma_reasoning(kGemmaAuto, code));
    CHECK_FALSE(gemma_reasoning(0, code));
    CHECK_FALSE(gemma_reasoning(kGemmaAuto, L"Переведи: что выведет Python print(s[::-2])"));
    CHECK_FALSE(gemma_reasoning(kGemmaAuto, L"Python output\nprint(s[::-2])\nprint(0)"));
    CHECK_FALSE(gemma_task_hint(L"Python output: print('abc'.replace('ab','c'))", false).empty());
    CHECK_FALSE(gemma_task_hint(L"Python output: print('aba'.replace('a','c',1))", false).empty());
}

TEST_CASE("Gemma Auto keeps literal extraction and inflection hints narrow") {
    using namespace xllama;
    for (auto q : {L"Поставь «ветер» в творительный падеж единственного числа.",
                   L"Выведи только среднюю пару цифр из 70-12-93.",
                   L"Python output: print('abba'.replace('bb', 'z'))"})
        CHECK_FALSE(gemma_task_hint(q, false).empty());
    for (auto q :
         {L"Поставь слово в творительный падеж множественного числа.",
          L"Объясни, как поставить в творительный падеж единственного числа.",
          L"Выведи только среднюю пару цифр из 123456.",
          L"Python output: print('abba'.replace('bb', 'z', 10))",
          L"Python output: print('abba'.replace('bb', x))",
          L"Python output: print('abba'.replace('bb', 'z", L"Python output: print('abba'.replace("})
        CHECK(gemma_task_hint(q, false).empty());
}

TEST_CASE("Gemma context selection survives settings round trips and preserves the catalogue") {
    using namespace xllama;
    const auto legacy = parse_app_settings("{}").settings;
    CHECK(legacy.gemma_context_mode == 0);
    CHECK(format_app_settings(legacy).find("gemma_context_mode") == std::string::npos);
    CHECK(gemma_context_tokens(0, 32768) == 32768);
    CHECK(gemma_context_tokens(5, 12288) == 12288);
    CHECK(gemma_context_tokens(-1, 12288) == 12288);
    for (int i = 1; i <= 4; ++i) {
        auto cfg = legacy;
        cfg.gemma_context_mode = i;
        CHECK_FALSE(cfg == legacy);
        cfg.gemma_reply_mode = kGemmaAuto;
        cfg.qwen_reply_mode = 4;
        const auto loaded = parse_app_settings(format_app_settings(cfg));
        CHECK(loaded.settings == cfg);
        CHECK(gemma_context_tokens(loaded.settings.gemma_context_mode, 12288) == i * 8192);
    }
    const auto bad = parse_app_settings(R"({"sampling":{"gemma_context_mode":5}})");
    CHECK(rejected(bad, "sampling.gemma_context_mode"));
    CHECK(bad.settings.gemma_context_mode == 0);
}

TEST_CASE("Gemma Auto distinguishes case questions and bounded replacement") {
    using namespace xllama;
    for (auto q : {L"Поставь «село» в творительный падеж единственного числа.",
                   L"Выбери: по завершению / по завершении"}) {
        CHECK(gemma_reasoning(kGemmaAuto, q));
        CHECK_FALSE(gemma_reasoning(0, q));
        CHECK_FALSE(gemma_task_hint(q, true).empty());
    }
    for (auto q : {L"Переведи: выбери по пути / по дороге", L"Выбери по цвету",
                   L"Поставь «дело» в творительный падеж множественного числа."})
        CHECK_FALSE(gemma_reasoning(kGemmaAuto, q));
    CHECK(gemma_task_hint(L"Python output: print('echo'.replace('e','i', 1))", false)
              .find("leftmost") != std::string_view::npos);
    CHECK(gemma_task_hint(L"Python output: print('echo'.replace('e','i', 0))", false).empty());
}
