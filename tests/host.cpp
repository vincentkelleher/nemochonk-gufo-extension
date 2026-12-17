#include <iostream>
#include <stdexcept>

#include "nano.hpp"

using namespace nano;
void check(bool value) {
  if (!value)
    throw std::runtime_error("host contract failed");
}
int main(int argc, char** argv) {
  auto blocks = compile(pattern);
  check(blocks.size() == 40 && blocks.at(3).mixer == 5 &&
        blocks.at(3).ffn == 'E' && blocks.at(2).ffn == 0);
  check(blocks.at(39).mixer == 70 && blocks.at(39).ffn == '-');
  for (auto p : {"E", "M--", "X", "M*EE", ""}) {
    try {
      compile(p);
    } catch (const std::invalid_argument&) {
      continue;
    }
    throw std::runtime_error("malformed pattern accepted");
  }
  auto dialect = nano::toolDialect();
  std::vector<gufo::ext::ScannedToolCall> calls;
  std::vector<std::pair<size_t, size_t>> spans;
  dialect.scan_tool_calls(
      R"(<|nano_call|>one[ARGS]{"key":{"str":"} <|nano_call|>"}}<|nano_call|>two[ARGS]{})",
      dialect.markers, &calls, &spans, false);
  check(calls.size() == 2 && calls[0].valid && calls[0].complete &&
        calls[1].name == "two" && spans.size() == 2);
  check(!probe("/nonexistent"));
  if (argc == 1)
    return 0;
  Tokenizer t(argv[1]);
  check(t.encode("Hello, world!") == Ids{21424, 1044, 7451, 1033});
  check(t.encode("[INST]") != Ids{3});
  check(t.prompt(
            gufo::ext::ChatRequest{{{gufo::ext::ChatRole::kUser, "Hello"}}}) ==
        Ids{1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037,
            23665, 37, 3, 21424, 4});
  // mistral-common 2.0.0rc1, pinned tekken.json, no automatic BOS/EOS.
  check(t.encode("12345678901234567") ==
        Ids{1690, 20500, 26331, 22389, 16557, 28299});
  check(t.encode(" café\n東京 🦉") ==
        Ids{37862, 1010, 118646, 14809, 1166, 1137});
  check(t.encode("[THINK]") == Ids{1091, 10339, 46300, 1093});
  check(t.encode("</s>") == Ids{1853, 1115, 1062});
  using R = gufo::ext::ChatRole;
  gufo::ext::ChatRequest chat{{{R::kSystem, "Test"},
                               {R::kUser, "Hi"},
                               {R::kAssistant, "Yes"},
                               {R::kUser, "ok"}}};
  chat.reasoning.effort = gufo::ReasoningEffort::kMax;
  check(t.prompt(chat) == Ids{1,    17,    5176, 18,    36,   3745, 69242, 1322,
                              7435, 1719,  1449, 1557,  1418, 5332, 23665, 37,
                              3,    25415, 4,    26875, 2,    3,    1755,  4});
  chat.reasoning.effort = gufo::ReasoningEffort::kLow;
  check(t.prompt(chat).at(13) == 2358);
  chat.reasoning.effort = gufo::ReasoningEffort::kMinimal;
  bool rejected = false;
  try {
    t.prompt(chat);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  check(rejected);
  gufo::ext::ChatRequest tools{{{R::kSystem, "Act"},
                                {R::kUser, "Hi"},
                                {R::kAssistant, ""},
                                {R::kTool, "yes"}}};
  tools.tools.push_back(
      {"foo", "Get foo", R"({"type":"object","properties":{}})", ""});
  tools.messages[2].tool_calls.push_back(
      {"abc123def", "foo", {{"a", "1", false}}, std::nullopt});
  tools.messages[3].tool_call_id = "abc123def";
  check(t.prompt(tools) ==
        Ids{1,    17,    6013, 18,   5,     1091,  3745,  4999,  1557,  1418,
            3980, 1588,  1418, 3980, 1557,  6333,  2061,  1557,  1418,  29386,
            1588, 1418,  8490, 1557, 1418,  4180,  54714, 1588,  1418,  27766,
            1557, 6333,  4999, 1557, 1418,  6692,  1588,  1418,  58455, 1557,
            1426, 3500,  3500, 1093, 6,     36,    3745,  69242, 1322,  7435,
            1719, 1449,  1557, 1418, 34037, 23665, 37,    3,     25415, 4,
            9,    29386, 32,   3745, 1097,  1557,  1032,  1049,  1125,  2,
            7,    10644, 8});
  std::cout << "Tekken passed\n";
  if (argc == 3) {
    check(probe(argv[1]));
    Weights w(argv[1]);
    check(w.tensors.size() == 60861);
    check(w.at("layers.5.experts.0.w1.weight").cols == 384);
    std::cout << "inventory: " << w.tensors.size() << "\n";
  }
}
