#include <gufo/ext/json.hpp>
#include <gufo/ext/registry.hpp>

#include "nano.hpp"
namespace nano {
namespace {
using Call = gufo::ext::ScannedToolCall;
void scan(std::string_view s, std::span<const std::string_view>,
          std::vector<Call>* calls,
          std::vector<std::pair<size_t, size_t>>* spans, bool partial) {
  size_t pos = 0;
  while ((pos = s.find(callMarker, pos)) != s.npos) {
    size_t start = pos;
    pos += callMarker.size();
    auto args = s.find("[ARGS]", pos);
    if (args == s.npos)
      return;
    auto name = s.substr(pos, args - pos);
    if (name.empty() || name.find_first_of("<[] \r\n\t") != name.npos)
      return;
    Call call;
    call.name = name;
    pos = args + 6;
    pos = s.find_first_not_of(" \t\r\n", pos);
    if (pos == s.npos) {
      if (partial)
        calls->push_back(std::move(call));
      return;
    }
    if (s[pos] != '{')
      return;
    size_t begin = pos, depth = 0;
    bool str = false, escaped = false;
    for (; pos < s.size(); pos++) {
      char c = s[pos];
      if (escaped) {
        escaped = false;
        continue;
      }
      if (str && c == '\\') {
        escaped = true;
        continue;
      }
      if (c == '\"') {
        str = !str;
        continue;
      }
      if (str)
        continue;
      if (c == '{')
        ++depth;
      else if (c == '}' && --depth == 0) {
        ++pos;
        break;
      }
    }
    if (depth) {
      if (partial)
        calls->push_back(std::move(call));
      return;
    }
    try {
      auto data = gufo::json::parse(s.substr(begin, pos - begin));
      for (auto& [key, v] : data.members())
        call.arguments.push_back(
            {key,
             v.is_string() ? v.str()
                           : v.dump(gufo::json::Value::Numbers::kAsParsed),
             v.is_string()});
    } catch (const std::exception&) {
      return;
    }
    call.complete = call.valid = true;
    calls->push_back(std::move(call));
    spans->emplace_back(start, pos);
  }
}
}  // namespace
gufo::ext::ToolDialect toolDialect() {
  gufo::ext::ToolDialect d;
  d.id = "nemochonk";
  d.markers = {callMarker};
  d.scan_tool_calls = scan;
  auto& syntax = d.syntax.emplace();
  syntax.open = callMarker;
  syntax.name_suffix = "[ARGS]";
  // A native call is terminated by EOS, not by an extra generated tag
  // or whitespace. The runner consumes token 2 as the stop selection.
  syntax.close = "</s>";
  syntax.name_delimiters = "[";
  return d;
}
}  // namespace nano
void nemochonk_register(gufo::ext::Registry&) {
  gufo::ext::RegisterToolDialect(nano::toolDialect());
}
