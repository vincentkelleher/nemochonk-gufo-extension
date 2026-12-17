#include <gufo/ext/json.hpp>

#include "nano.hpp"
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <queue>
namespace nano {
namespace {
std::string unbase64(std::string_view s) {
  constexpr std::string_view alpha =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  unsigned bits = 0, v = 0;
  for (char c : s) {
    if (c == '=')
      break;
    auto pos = alpha.find(c);
    if (pos == alpha.npos)
      throw std::runtime_error("bad Tekken encoding");
    v = (v << 6) | unsigned(pos);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(char(v >> bits));
    }
  }
  return out;
}
}  // namespace
Tokenizer::Tokenizer(const Path& root) : pieces(262144) {
  auto doc = gufo::json::parse(checked(
      root / "tekken.json", 33528416,
      "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"));
  auto re = doc.find("config")->member_str("pattern");
  int err;
  size_t offset;
  regex = {pcre2_compile(reinterpret_cast<PCRE2_SPTR>(re.data()), re.size(),
                         PCRE2_UTF | PCRE2_UCP, &err, &offset, nullptr),
           [](void* p) { pcre2_code_free(static_cast<pcre2_code*>(p)); }};
  if (!regex)
    throw std::runtime_error("invalid Tekken regex");
  for (auto& x : doc.find("special_tokens")->items())
    pieces.at(x.member_size("rank")) = x.member_str("token_str");
  for (auto& x : doc.find("vocab")->items()) {
    auto id = 1000 + x.member_size("rank");
    pieces.at(id) = unbase64(x.member_str("token_bytes"));
    ranks.emplace(pieces[id], id);
  }
  if (ranks.size() != 261144)
    throw std::runtime_error("incomplete Tekken BPE");
}
Ids Tokenizer::encode(std::string_view text) const {
  Ids ids;
  auto* re = static_cast<pcre2_code*>(regex.get());
  std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> match(
      pcre2_match_data_create_from_pattern(re, nullptr), pcre2_match_data_free);
  if (!match)
    throw std::bad_alloc();
  for (size_t pos = 0; pos < text.size();) {
    if (pcre2_match(re, reinterpret_cast<PCRE2_SPTR>(text.data()), text.size(),
                    pos, PCRE2_ANCHORED | (pos ? PCRE2_NO_UTF_CHECK : 0),
                    match.get(), nullptr) < 1)
      throw std::invalid_argument("invalid Tekken input at byte " +
                                  std::to_string(pos));
    auto end = pcre2_get_ovector_pointer(match.get())[1];
    if (end <= pos)
      throw std::logic_error("empty split");
    auto part = text.substr(pos, end - pos);
    pos = end;
    if (auto it = ranks.find(std::string(part)); it != ranks.end()) {
      ids.push_back(it->second);
      continue;
    }
    // Merge lowest-rank pairs first; leftmost wins equal ranks. Discard stale
    // neighbors lazily.
    using Pair = std::tuple<uint32_t, size_t, size_t, size_t>;
    std::priority_queue<Pair, std::vector<Pair>, std::greater<>> queue;
    size_t n = part.size();
    std::vector<size_t> next(n + 1), prev(n + 1);
    auto offer = [&](size_t i) {
      if (i >= n || next[i] >= n)
        return;
      size_t j = next[i], k = next[j];
      auto f = ranks.find(std::string(part.substr(i, k - i)));
      if (f != ranks.end())
        queue.emplace(f->second, i, j, k);
    };
    for (size_t i = 0; i < n; ++i) {
      next[i] = i + 1;
      prev[i + 1] = i;
    }
    prev[0] = n;
    for (size_t i = 0; i < n; i++)
      offer(i);
    while (!queue.empty()) {
      auto [rank, i, j, k] = queue.top();
      queue.pop();
      if (next[i] != j || next[j] != k)
        continue;
      next[j] = n + 1;
      next[i] = k;
      prev[k] = i;
      offer(prev[i]);
      offer(i);
    }
    for (size_t i = 0; i < n; i = next[i])
      ids.push_back(ranks.at(std::string(part.substr(i, next[i] - i))));
  }
  return ids;
}
std::string Tokenizer::decode(std::span<const uint32_t> ids) const {
  std::string s;
  for (auto id : ids)
    s += piece(id);
  return s;
}
Ids Tokenizer::prompt(const gufo::ext::ChatRequest& req) const {
  using R = gufo::ext::ChatRole;
  using E = gufo::ReasoningEffort;
  if (req.response_format)
    throw std::invalid_argument("NemoChonk response schema not enabled");
  using Json = gufo::json::Value;
  // Match mistral-common JSON separators without changing escaped strings.
  auto render = [](const Json& value) {
    std::string out;
    bool quoted = false, escaped = false;
    for (char c : value.dump(Json::Numbers::kAsParsed)) {
      out += c;
      if (escaped) {
        escaped = false;
        continue;
      }
      if (c == '\\' && quoted)
        escaped = true;
      if (c == '\"')
        quoted = !quoted;
      if (!quoted && (c == ',' || c == ':'))
        out += ' ';
    }
    return out;
  };
  if (!req.reasoning.enabled.value_or(true))
    throw std::invalid_argument(
        "NemoChonk does not support disabling reasoning");
  std::string effort;
  switch (req.reasoning.effort.value_or(E::kHigh)) {
    case E::kLow:
      effort = "low";
      break;
    case E::kHigh:
      effort = "high";
      break;
    case E::kMax:
      effort = "max";
      break;
    default:
      throw std::invalid_argument("expected low, high or max");
  }
  Ids ids{1};
  auto text = [&](std::string_view s) {
    auto raw = encode(s);
    ids.insert(ids.end(), raw.begin(), raw.end());
  };
  size_t i = 0;
  auto& m = req.messages;
  for (auto& msg : m)
    if (!msg.images.empty())
      throw std::invalid_argument("image input not enabled");
  if (!m.empty() && (m[0].role == R::kSystem || m[0].role == R::kDeveloper)) {
    ids.push_back(17);
    text(m[0].content);
    ids.push_back(18);
    i++;
  }
  if (!req.tools.empty()) {
    Json list = Json::array();
    for (auto& tool : req.tools) {
      Json item = Json::object();
      item["type"] = "function";
      auto& fn = item["function"];
      fn["name"] = tool.name;
      fn["description"] = tool.description;
      fn["parameters"] = gufo::json::parse(tool.parameters_json);
      list.push_back(std::move(item));
    }
    ids.push_back(5);
    text(render(list));
    ids.push_back(6);
  }
  ids.push_back(36);
  text("{\"reasoning_effort\": \"" + effort + "\"}");
  ids.push_back(37);
  bool user = true;
  std::vector<std::string> pending;
  for (; i < m.size(); i++) {
    auto& msg = m[i];
    if (!pending.empty()) {
      if (msg.role != R::kTool || msg.tool_call_id != pending.front())
        throw std::invalid_argument("expected matching ordered tool results");
      ids.push_back(7);
      text(msg.content);
      ids.push_back(8);
      pending.erase(pending.begin());
      user = false;
      continue;
    }
    if (user && msg.role == R::kUser) {
      ids.push_back(3);
      text(msg.content);
      ids.push_back(4);
    } else if (!user && msg.role == R::kAssistant) {
      if (req.reasoning.preserve_thinking.value_or(false) &&
          !msg.thought.empty()) {
        ids.push_back(34);
        text(msg.thought);
        ids.push_back(35);
      }
      text(msg.content);
      for (const auto& call : msg.tool_calls) {
        if (call.partial_arguments || call.name.empty())
          throw std::invalid_argument("incomplete tool history");
        pending.push_back(call.id);
        ids.push_back(9);
        text(call.name);
        ids.push_back(32);
        Json args = Json::object();
        for (auto& a : call.arguments)
          args[a.name] =
              a.is_string ? Json(a.value) : gufo::json::parse(a.value);
        text(render(args));
      }
      ids.push_back(2);
    } else
      throw std::invalid_argument("expected alternating user/assistant");
    user = !user;
  }
  if (user || !pending.empty())
    throw std::invalid_argument(
        "expected last user message or completed tool results");
  return ids;
}
}  // namespace nano
