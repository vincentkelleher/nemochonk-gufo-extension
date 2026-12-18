#include "engine.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
namespace nano {
namespace {
using Str = std::string;
float unpack(uint16_t v) {
  return std::bit_cast<float>(uint32_t(v) << 16);
}
uint16_t pack(float f) {
  auto u = std::bit_cast<uint32_t>(f);
  return uint16_t((u + 32767 + ((u >> 16) & 1)) >> 16);
}
float bf(float x) {
  return unpack(pack(x));
}
float sig(float x) {
  return 1.f / (1.f + std::exp(-x));
}
float dot(const float* a, const float* b, size_t n) {
  float s = 0;
  for (size_t i = 0; i < n; ++i)
    s += a[i] * b[i];
  return s;
}
Vec load(const Tensor& t, size_t n, size_t offset = 0) {
  if (offset + n > t.bytes / 2)
    throw std::runtime_error("bad tensor slice");
  Vec v(n);
  auto w = reinterpret_cast<const uint16_t*>(t.ptr);
  for (size_t i = 0; i < n; ++i)
    v[i] = unpack(w[i + offset]);
  return v;
}
void norm(float* x, size_t n, const float* w, const float* bias = nullptr) {
  float mu = bias ? std::accumulate(x, x + n, 0.f) / n : 0.f;
  float ss = 0;
  for (size_t i = 0; i < n; i++) {
    x[i] -= mu;
    ss += x[i] * x[i];
  }
  float f = 1 / std::sqrt(ss / n + (bias ? 1e-6f : 1e-5f));
  for (size_t i = 0; i < n; i++)
    x[i] = bf(x[i] * f * w[i] + (bias ? bias[i] : 0));
}
void unit(float* x, int n) {
  float f = 1 / std::sqrt(dot(x, x, n) + 1e-6f);
  for (int j = 0; j < n; ++j)
    x[j] *= f;
}
void activate(Vec& x, bool routed = false) {
  for (float& v : x) {
    float a = 16 * std::tanh(std::max(0.f, v) / 16);
    if (routed)
      a = bf(a);
    v = bf(a * a);
  }
}
float power(const float* x, int n) {
  float a = 0;
  for (int j = 0; j < n; ++j)
    a = std::max(a, std::abs(x[j]));
  if (!std::isfinite(a))
    throw std::runtime_error("invalid activation");
  return a == 0 ? 1 : std::exp2(std::ceil(std::log2(a / 448.f)));
}
// The one per-`group` quantization used everywhere: the scalar projections, the
// batched projection group and the tile. A single definition means a dispatch
// change cannot move the quantization point.
void quantize_block(float* x, size_t n, int group = 32) {
  for (size_t i = 0; i < n; i += group) {
    float s = power(x + i, group);
    for (int j = 0; j < group; j++)
      x[i + j] = fp8(x[i + j] / s) * s;
  }
}
Vec quant(Vec x, int group = 32) {
  quantize_block(x.data(), x.size(), group);
  return x;
}
uint8_t code(float v) {
  float a = std::abs(v);
  int e = std::max(-6, std::ilogb(a));
  return uint8_t((v < 0 ? 128 : 0) |
                 ((e + 6) * 8 + int(std::nearbyint(std::ldexp(a, 3 - e)))));
}
float value(uint8_t c) {
  int e = (c >> 3) & 15;
  return (c & 128 ? -1 : 1) *
         std::ldexp(float((c & 7) + (e ? 8 : 0)), std::max(1, e) - 10);
}
void put(Kv& row, int part, const float* src) {
  float s = power(src, 128);
  row.scale[part] = s;
  for (int j = 0; j < 128; j++)
    row.data[part][j] = code(fp8(src[j] / s));
}
float get(const Kv& r, int part, int j) {
  return r.scale[part] * value(r.data[part][j]);
}
}  // namespace
float fp8(float v) {
  float a = std::min(std::abs(v), 448.f);
  int e = std::max(-6, std::ilogb(a));
  return std::copysign(std::ldexp(std::nearbyint(std::ldexp(a, 3 - e)), e - 3),
                       v);
}
Ids best(const Vec& v, size_t n) {
  Ids ids(v.size());
  std::iota(ids.begin(), ids.end(), 0);
  n = std::min(n, v.size());
  if (!std::all_of(v.begin(), v.end(),
                   [](float f) { return std::isfinite(f); }))
    throw std::runtime_error("nonfinite scores");
  std::partial_sort(
      ids.begin(), ids.begin() + n, ids.end(),
      [&](auto a, auto b) { return v[a] == v[b] ? a < b : v[a] > v[b]; });
  ids.resize(n);
  return ids;
}
Vec quantize_activation(const Vec& x) {
  return quant(x);
}
namespace {
// Resolve a projection name to its weight descriptor, rejecting a checkpoint
// whose declared shape disagrees with its byte count. This is the single place
// that decides whether a projection is rounded and whether its activation is
// quantized, so the scalar and grouped paths cannot disagree.
ProjectionSpec lookup(const Weights& weights, const Str& name) {
  auto& t = weights.at(name + ".weight");
  auto s = weights.tensors.find(name + ".qscale_weight");
  if (t.rows == 0 || t.cols == 0 || t.bytes != 2 * t.rows * t.cols)
    throw std::runtime_error("shape mismatch: " + name);
  const bool head = name == "output" || name.ends_with(".gate");
  return ProjectionSpec{t.ptr,
                        s == weights.tensors.end() ? nullptr : s->second.ptr,
                        t.rows, t.cols, !head};
}
// The baseline scalar projection: one launch and one download, quantizing the
// activation when (and only when) this projection has a scale table.
Vec one(const Weights& weights, Device& gpu, const Str& name, const Vec& x) {
  auto s = lookup(weights, name);
  const void* scale = s.scale;
  Vec y = scale ? gpu.dense(s.w, scale, int(s.rows), quantize_activation(x))
                : gpu.dense(s.w, nullptr, int(s.rows), x);
  if (s.rounded)
    for (float& v : y)
      v = bf(v);
  return y;
}
// Split a lane-major `[lane][row]` group result into per-lane vectors.
std::vector<Vec> cut(const Vec& cat, size_t rows, size_t lanes) {
  std::vector<Vec> out(lanes);
  for (size_t i = 0; i < lanes; i++)
    out[i].assign(cat.begin() + i * rows, cat.begin() + (i + 1) * rows);
  return out;
}
Vec stitch(const std::vector<Vec>& lanes) {
  size_t n = 0;
  for (auto& v : lanes)
    n += v.size();
  Vec cat;
  cat.reserve(n);
  for (auto& v : lanes)
    cat.insert(cat.end(), v.begin(), v.end());
  return cat;
}
// The six GDP input projections. `grouped` is the opt-in single-launch pack;
// `lanes > 1` (a prefill tile) always groups and shares one weight read across
// the tile.
struct GdpIn {
  Vec q, k, v, gate, decay, beta;
};
std::vector<GdpIn> gdp_inputs(const Weights& w, Device& gpu, const Str& p,
                              const Vec& xs, size_t lanes, bool grouped) {
  static const char* names[6] = {"wq",      "wk",      "wv",
                                 "wo_gate", "w_decay", "w_beta"};
  std::vector<ProjectionSpec> specs;
  for (auto n : names)
    specs.push_back(lookup(w, p + n));
  std::vector<Vec> cat(6);
  if (grouped || lanes > 1) {
    auto out = project_shared(gpu, specs, xs, lanes);
    for (size_t j = 0; j < 6; j++)
      cat[j] = std::move(out[j]);
  } else {
    for (size_t j = 0; j < 6; j++)
      cat[j] = one(w, gpu, p + names[j], xs);
  }
  std::vector<GdpIn> in(lanes);
  for (size_t i = 0; i < lanes; i++) {
    Vec* dst[6] = {&in[i].q,    &in[i].k,     &in[i].v,
                   &in[i].gate, &in[i].decay, &in[i].beta};
    for (size_t j = 0; j < 6; j++)
      *dst[j] = lanes == 1 ? std::move(cat[j])
                           : Vec(cat[j].begin() + i * specs[j].rows,
                                 cat[j].begin() + (i + 1) * specs[j].rows);
  }
  return in;
}
// Convolution, decay and the ordered three-delta scan for one token. This is
// the only part of a GDP layer that is ordered across positions inside a layer.
void gdp_scan(const Weights& weights, GDP& state, const Str& p, GdpIn& in,
              size_t pos, Vec& out) {
  const size_t heads = in.decay.size(), width = in.gate.size();
  auto a = load(weights.at(p + "decay.A_log"), heads),
       bias = load(weights.at(p + "decay.dt_bias"), heads),
       w = load(weights.at(p + "o_norm.weight"), width);
  size_t offset = 0;
  auto conv = [&](Vec& z, const Str& name) {
    auto f = load(weights.at(p + name + "_conv1d.weight"), z.size() * 4);
    for (size_t i = 0; i < z.size(); i++) {
      float sum = z[i] * f[4 * i + 3];
      for (int j = 0; j < 3; j++)
        sum += unpack(state.conv[(pos + j) % 3][offset + i]) * f[4 * i + j];
      state.conv[pos % 3][offset + i] = pack(z[i]);
      z[i] = bf(sum * sig(sum));
    }
    offset += z.size();
  };
  conv(in.q, "q");
  conv(in.k, "k");
  conv(in.v, "v");
  out.assign(width, 0.f);
  for (size_t h = 0; h < heads; h++) {
    float d = in.decay[h] + bias[h];
    float retain =
        std::exp(-std::exp(a[h]) *
                 (std::max(d, 0.f) + std::log1p(std::exp(-std::abs(d)))));
    auto* query = in.q.data() + 128 * h;
    unit(query, 128);
    for (size_t j = 3 * h; j < 3 * h + 3; j++) {
      auto key = in.k.data() + j * 128;
      unit(key, 128);
    }
    for (int r = 0; r < 64; r++) {
      auto& mem = state.matrix[h][r];
      for (float& elem : mem)
        elem *= retain;
      for (size_t j = 3 * h; j < 3 * h + 3; j++) {
        auto key = in.k.data() + 128 * j;
        float delta = sig(in.beta[j]) * (in.v[64 * j + r] - dot(key, mem, 128));
        for (int i = 0; i < 128; i++)
          mem[i] += delta * key[i];
      }
      size_t i = h * 64 + r;
      out[i] = bf(dot(query, mem, 128) / std::sqrt(128.f)) * in.gate[i] *
               sig(in.gate[i]);
    }
    norm(out.data() + 64 * h, 64, w.data() + 64 * h);
  }
}
// The sparse projections. The indexer query path (its normalized input, `wq_b`
// and `weights_proj`) exists only for tokens at or beyond position 2,048, which
// is exactly when the scalar schedule builds it.
struct SparseIn {
  Vec q, k, v, ik, iq, wt;
};
std::vector<SparseIn> sparse_inputs(const Weights& w, Device& gpu, const Str& p,
                                    const Vec& xs, size_t base, size_t lanes,
                                    bool grouped) {
  auto sq = lookup(w, p + "wq");
  auto sk = lookup(w, p + "wk");
  auto sv = lookup(w, p + "wv");
  auto sik = lookup(w, p + "indexer.wk");
  std::vector<Vec> cat(4);
  if (grouped || lanes > 1) {
    auto out = project_shared(gpu, {sq, sk, sv, sik}, xs, lanes);
    for (size_t j = 0; j < 4; j++)
      cat[j] = std::move(out[j]);
  } else {
    cat[0] = one(w, gpu, p + "wq", xs);
    cat[1] = one(w, gpu, p + "wk", xs);
    cat[2] = one(w, gpu, p + "wv", xs);
    cat[3] = one(w, gpu, p + "indexer.wk", xs);
  }
  const size_t rows[4] = {sq.rows, sk.rows, sv.rows, sik.rows};
  std::vector<SparseIn> in(lanes);
  for (size_t i = 0; i < lanes; i++) {
    Vec* dst[4] = {&in[i].q, &in[i].k, &in[i].v, &in[i].ik};
    for (size_t j = 0; j < 4; j++)
      *dst[j] = lanes == 1 ? std::move(cat[j])
                           : Vec(cat[j].begin() + i * rows[j],
                                 cat[j].begin() + (i + 1) * rows[j]);
  }
  std::vector<size_t> active;
  for (size_t i = 0; i < lanes; i++)
    if (base + i >= kIndexerThreshold)
      active.push_back(i);
  if (active.empty())
    return in;
  auto iqw = load(w.at(p + "indexer.q_input_norm.weight"), dim),
       iqb = load(w.at(p + "indexer.q_input_norm.bias"), dim);
  Vec normed(active.size() * dim), raw(active.size() * dim);
  for (size_t a = 0; a < active.size(); a++) {
    Vec z(xs.begin() + active[a] * dim, xs.begin() + (active[a] + 1) * dim);
    std::copy(z.begin(), z.end(), raw.begin() + a * dim);
    norm(z.data(), dim, iqw.data(), iqb.data());
    std::copy(z.begin(), z.end(), normed.begin() + a * dim);
  }
  auto siq = lookup(w, p + "indexer.wq_b");
  auto swt = lookup(w, p + "indexer.weights_proj");
  auto iq = project_shared(gpu, {siq}, normed, active.size())[0];
  auto wt = project_shared(gpu, {swt}, raw, active.size())[0];
  for (size_t a = 0; a < active.size(); a++) {
    auto& dst = in[active[a]];
    dst.iq.assign(iq.begin() + a * siq.rows, iq.begin() + (a + 1) * siq.rows);
    quantize_block(dst.iq.data(), siq.rows, 128);
    dst.wt.assign(wt.begin() + a * swt.rows, wt.begin() + (a + 1) * swt.rows);
  }
  return in;
}
// KV write, causal selection and attention read for one token. Rows past this
// token are never read, so a layer-major tile matches the scalar schedule.
void sparse_scan(const Weights& weights, State& st, int layer, const Str& p,
                 SparseIn& in, size_t pos, Vec& out) {
  auto& row = st.rows.at(pos).layers[layer];
  auto kw = load(weights.at(p + "indexer.k_norm.weight"), in.ik.size()),
       kb = load(weights.at(p + "indexer.k_norm.bias"), in.ik.size());
  norm(in.ik.data(), in.ik.size(), kw.data(), kb.data());
  for (int i = 0; i < 2; ++i) {
    put(row, i, &in.k[128 * i]);
    put(row, i + 2, &in.v[128 * i]);
  }
  put(row, 4, in.ik.data());
  Ids ids(pos + 1);
  std::iota(ids.begin(), ids.end(), 0);
  if (pos >= kIndexerThreshold) {
    Vec scores(pos + 1);
    for (size_t i = 0; i <= pos; i++) {
      auto& r = st.rows[i].layers[layer];
      float key[128];
      for (int j = 0; j < 128; j++)
        key[j] = get(r, 4, j);
      for (int h = 0; h < 4; h++)
        scores[i] +=
            in.wt[h] * std::max(0.f, dot(key, in.iq.data() + 128 * h, 128));
    }
    ids = best(scores, 2048);
  }
  out.assign(4096, 0.f);
  Vec scores(ids.size());
  Vec keys(256 * ids.size()), values(keys.size());
  for (size_t i = 0; i < ids.size(); i++) {
    auto& r = st.rows[ids[i]].layers[layer];
    for (int j = 0; j < 256; j++) {
      keys[256 * i + j] = get(r, j / 128, j % 128);
      values[256 * i + j] = get(r, 2 + j / 128, j % 128);
    }
  }
  for (int h = 0; h < 16; h++) {
    for (size_t i = 0; i < ids.size(); i++)
      scores[i] = dot(in.q.data() + 256 * h, keys.data() + 256 * i, 256) / 16;
    float m = *std::max_element(scores.begin(), scores.end()), s = 0;
    for (float& a : scores) {
      a = std::exp(a - m);
      s += a;
    }
    for (size_t i = 0; i < ids.size(); i++)
      for (int j = 0; j < 256; j++)
        out[h * 256 + j] += scores[i] * values[i * 256 + j];
    for (int j = 0; j < 256; j++)
      out[h * 256 + j] = bf(out[h * 256 + j] / s);
  }
}
// Router, latent down-projection and shared-expert up-projection.
struct MoeIn {
  Vec gate, down, shared1;
};
std::vector<MoeIn> moe_inputs(const Weights& w, Device& gpu, const Str& p,
                              const Vec& xs, const Vec& shortcuts, size_t lanes,
                              bool grouped) {
  auto sg = lookup(w, p + "gate");
  auto sd = lookup(w, p + "routed_expert_down_proj");
  auto ss = lookup(w, p + "shared_experts.w1");
  std::vector<Vec> gut, dwn, shr;
  if (grouped || lanes > 1) {
    gut = project_shared(gpu, {sg}, shortcuts, lanes);
    dwn = project_shared(gpu, {sd}, shortcuts, lanes);
    shr = project_shared(gpu, {ss}, xs, lanes);
  } else {
    gut = {one(w, gpu, p + "gate", shortcuts)};
    dwn = {one(w, gpu, p + "routed_expert_down_proj", shortcuts)};
    shr = {one(w, gpu, p + "shared_experts.w1", xs)};
  }
  std::vector<MoeIn> in(lanes);
  auto split = [&](const std::vector<Vec>& v, size_t rows, Vec MoeIn::* field) {
    for (size_t i = 0; i < lanes; i++)
      if (lanes == 1)
        in[i].*field = v[0];
      else
        in[i].*field =
            Vec(v[0].begin() + i * rows, v[0].begin() + (i + 1) * rows);
  };
  split(gut, sg.rows, &MoeIn::gate);
  split(dwn, sd.rows, &MoeIn::down);
  split(shr, ss.rows, &MoeIn::shared1);
  return in;
}
// Routed mixture for one token through the normalized latent. Returns `mix`.
void moe_scan(const Weights& weights, Device& gpu, const Str& p, MoeIn& in,
              Vec& mix) {
  auto scores = std::move(in.gate), keys = scores;
  auto biases =
      reinterpret_cast<const float*>(weights.at(p + "router_biases").ptr);
  for (size_t i = 0; i < scores.size(); i++) {
    scores[i] = sig(scores[i]);
    keys[i] = scores[i] + biases[i];
  }
  auto ids = best(keys, 10);
  float total = 0;
  for (auto id : ids)
    total += scores[id];
  quantize_block(in.down.data(), in.down.size());
  mix.assign(768, 0.f);
  for (auto id : ids) {
    auto e = p + "experts." + std::to_string(id) + ".";
    auto apply = [&](const Str& n, const Vec& z) {
      auto& t = weights.at(e + n + ".weight");
      auto& s = weights.at(e + n + ".weight_scale");
      if (t.cols * 2 != z.size() || s.bytes != t.bytes / 16)
        throw std::runtime_error("expert dimensions");
      return gpu.expert(t.ptr, s.ptr, int(t.rows), z);
    };
    auto f = apply("w1", in.down);
    for (auto& a : f)
      a = bf(a);
    activate(f, true);
    auto y = apply("w2", quant(f));
    float factor = 3.16f * scores[id] / total;
    for (size_t i = 0; i < mix.size(); i++)
      mix[i] += factor * y[i];
  }
  for (auto& a : mix)
    a = bf(a);
  auto w = load(weights.at(p + "routed_expert_norm.weight"), mix.size());
  norm(mix.data(), mix.size(), w.data());
}
}  // namespace
Vec Engine::project(const Str& name, const Vec& x) {
  return one(weights, gpu, name, x);
}
ProjectionSpec Engine::spec(const Str& name) const {
  return lookup(weights, name);
}
std::vector<Vec> project_shared(Device& gpu,
                                const std::vector<ProjectionSpec>& specs,
                                const Vec& x, size_t lanes) {
  if (lanes == 0)
    throw std::runtime_error("projection batch shape mismatch");
  std::vector<Vec> out(specs.size());
  if (specs.empty())
    return out;
  const size_t cols = specs.front().cols;
  if (cols == 0 || x.size() != cols * lanes)
    throw std::runtime_error("projection batch shape mismatch");
  bool scaled = false;
  for (auto& s : specs) {
    if (s.cols != cols || s.rows == 0)
      throw std::runtime_error("projection batch shape mismatch");
    scaled = scaled || s.scale != nullptr;
  }
  if (scaled && cols % 32)
    throw std::runtime_error("projection batch shape mismatch");
  // Quantize the activation once per domain, not once per group: a member with
  // a scale table sees the quantized activation while an unscaled member sees
  // the raw one, exactly as the scalar `project` does.
  Vec quantized;
  if (scaled)
    quantized = quantize_activation(x);
  std::vector<GemvJob> jobs(specs.size());
  for (size_t i = 0; i < specs.size(); i++) {
    const auto& s = specs[i];
    const Vec& src = s.scale ? quantized : x;
    jobs[i] = GemvJob{s.w,
                      s.scale,
                      src.data(),
                      s.rows,
                      s.cols,
                      false,
                      s.scale ? s.rows * s.cols / 32 : 0,
                      lanes};
  }
  auto got = gpu.gemv(jobs);
  for (size_t i = 0; i < specs.size(); i++) {
    if (specs[i].rounded)
      for (float& v : got[i])
        v = bf(v);
    out[i] = std::move(got[i]);
  }
  return out;
}
Vec Engine::logits(const State& st) {
  if (!st.p->position)
    throw std::runtime_error("empty frontier");
  return project("output", Vec(st.p->frontier, st.p->frontier + dim));
}
Vec Engine::gdp(GDP& state, const Str& p, const Vec& x, size_t pos) {
  auto in = gdp_inputs(weights, gpu, p, x, 1, options.batched_gdp).front();
  Vec out;
  gdp_scan(weights, state, p, in, pos, out);
  return project(p + "wo", out);
}
Vec Engine::sparse(State& st, int layer, const Str& p, const Vec& x) {
  auto in = sparse_inputs(weights, gpu, p, x, st.p->position, 1, false).front();
  Vec out;
  sparse_scan(weights, st, layer, p, in, st.p->position, out);
  return project(p + "wo", out);
}
Vec Engine::moe(const Str& p, const Vec& x, const Vec& shortcut) {
  auto in = moe_inputs(weights, gpu, p, x, shortcut, 1, false).front();
  auto shared1 = std::move(in.shared1);
  Vec mix;
  moe_scan(weights, gpu, p, in, mix);
  auto routed = project(p + "routed_expert_up_proj", mix);
  activate(shared1);
  auto shared = project(p + "shared_experts.w2", shared1);
  for (size_t i = 0; i < dim; i++)
    shared[i] = bf(shared[i] + routed[i]);
  return shared;
}
void Engine::prefill(State& st, std::span<const uint32_t> tokens,
                     const std::function<bool()>& cancel) {
  const size_t width = std::max<size_t>(1, options.prefill_tile);
  if (st.p->position + tokens.size() > st.rows.size())
    throw std::invalid_argument("invalid NemoChonk prefill length");
  size_t done = 0;
  while (done < tokens.size()) {
    if (cancel && cancel())
      throw std::runtime_error("NemoChonk execution cancelled");
    const size_t n = std::min(width, tokens.size() - done);
    // Width one is the unchanged scalar schedule, which is also the control
    // every tile is compared against.
    if (width == 1)
      for (size_t k = 0; k < n; k++)
        step(st, tokens[done + k], {});
    else
      tile(st, tokens.subspan(done, n), cancel);
    done += n;
  }
}
// Layer-major tile. Each token in the tile owns an independent copy of the
// three residual streams, so a layer's readers for every token in the tile can
// be computed before any of its writers runs, and each dense projection of the
// layer reads its weights once for the whole tile. The only cross-token orders
// that remain are the GDP scan and the causal KV read; both are replayed per
// token in increasing absolute position, inside the layer that needs them.
//
// Only the final token's normalized frontier is produced, and the position is
// published once at the end, so a cancelled tile leaves the committed position
// unchanged (the runner also restores a private copy on any throw).
void Engine::tile(State& st, std::span<const uint32_t> tokens,
                  const std::function<bool()>& cancel) {
  const size_t n = tokens.size();
  if (!n)
    return;
  const size_t base = st.p->position;
  for (auto id : tokens)
    if (id >= vocab)
      throw std::invalid_argument("invalid token/context");
  if (base + n > st.rows.size())
    throw std::invalid_argument("invalid NemoChonk prefill length");
  auto check = [&]() {
    if (cancel && cancel())
      throw std::runtime_error("NemoChonk execution cancelled");
  };
  std::vector<std::array<Vec, 3>> residual(n);
  for (size_t i = 0; i < n; i++) {
    auto e = load(weights.at("tok_embeddings.weight"), dim, tokens[i] * dim);
    residual[i] = {e, e, e};
  }
  auto read = [&](size_t i, const Str& r, const Str& name) {
    auto a = load(weights.at(r + ".read_logit"), 3);
    auto w = load(weights.at(name + ".weight"), dim);
    Vec z(dim);
    for (int j = 0; j < 3; j++) {
      float f = sig(a[j]);
      const Vec& src = residual[i][j];
      for (size_t k = 0; k < dim; k++)
        z[k] += f * src[k];
    }
    norm(z.data(), dim, w.data());
    return z;
  };
  auto write = [&](size_t i, const Str& p, const Vec& update) {
    auto a = load(weights.at(p + ".writer.write_logit"), 3),
         b = load(weights.at(p + ".writer.discount.retention_logit"), 3);
    for (int j = 0; j < 3; j++) {
      float f = 2 * sig(a[j]), d = 1 - .1f * sig(-b[j]);
      for (size_t k = 0; k < dim; k++)
        residual[i][j][k] = bf(residual[i][j][k] * d + f * update[k]);
    }
  };
  int linear = 0, attn = 0;
  for (auto block : blocks) {
    check();
    auto p = "layers." + std::to_string(block.mixer) + ".";
    std::vector<Vec> x(n), shortcut(n);
    for (size_t i = 0; i < n; i++) {
      x[i] = read(i, p + "attention_connection.reader", p + "attention_norm");
      if (block.ffn == 'E')
        shortcut[i] =
            read(i, p + "shortcut_moe_reader", p + "shortcut_moe_pre_norm");
    }
    std::vector<Vec> y(n);
    if (block.kind == 'M') {
      auto in = gdp_inputs(weights, gpu, p + "attention.", stitch(x), n, true);
      std::vector<Vec> outs(n);
      for (size_t i = 0; i < n; i++) {
        check();
        gdp_scan(weights, st.p->gdp[linear], p + "attention.", in[i], base + i,
                 outs[i]);
      }
      linear++;
      auto wo =
          project_shared(gpu, {spec(p + "attention.wo")}, stitch(outs), n);
      y = cut(wo[0], dim, n);
    } else {
      auto in = sparse_inputs(weights, gpu, p + "attention.", stitch(x), base,
                              n, true);
      std::vector<Vec> outs(n);
      for (size_t i = 0; i < n; i++) {
        check();
        sparse_scan(weights, st, attn, p + "attention.", in[i], base + i,
                    outs[i]);
      }
      attn++;
      auto wo =
          project_shared(gpu, {spec(p + "attention.wo")}, stitch(outs), n);
      y = cut(wo[0], dim, n);
    }
    for (size_t i = 0; i < n; i++)
      write(i, p + "attention_connection", y[i]);
    if (!block.ffn)
      continue;
    if (block.ffn == '-')
      p = "layers." + std::to_string(block.mixer + 1) + ".";
    for (size_t i = 0; i < n; i++)
      x[i] = read(i, p + "ffn_connection.reader", p + "ffn_norm");
    if (block.ffn == 'E') {
      auto in =
          moe_inputs(weights, gpu, p, stitch(x), stitch(shortcut), n, true);
      std::vector<Vec> mixes(n);
      for (size_t i = 0; i < n; i++) {
        check();
        moe_scan(weights, gpu, p, in[i], mixes[i]);
      }
      auto routed = project_shared(gpu, {spec(p + "routed_expert_up_proj")},
                                   stitch(mixes), n)[0];
      std::vector<Vec> shared1(n);
      for (size_t i = 0; i < n; i++)
        shared1[i] = std::move(in[i].shared1);
      auto cat = stitch(shared1);
      activate(cat);
      auto shared =
          project_shared(gpu, {spec(p + "shared_experts.w2")}, cat, n)[0];
      for (size_t i = 0; i < n; i++) {
        y[i].resize(dim);
        for (size_t k = 0; k < dim; k++)
          y[i][k] = bf(shared[i * dim + k] + routed[i * dim + k]);
      }
    } else {
      auto h = project_shared(gpu, {spec(p + "ffn.ffn.w1")}, stitch(x), n)[0];
      activate(h);
      auto w2 = project_shared(gpu, {spec(p + "ffn.ffn.w2")}, h, n)[0];
      y = cut(w2, dim, n);
    }
    for (size_t i = 0; i < n; i++)
      write(i, p + "ffn_connection", y[i]);
  }
  auto z = read(n - 1, "wide_residual_readout", "norm");
  std::copy(z.begin(), z.end(), st.p->frontier);
  st.p->position = base + n;
}
void Engine::step(State& st, uint32_t id, const std::function<bool()>& cancel) {
  size_t pos = st.p->position;
  if (pos >= st.rows.size() || id >= vocab)
    throw std::invalid_argument("invalid token/context");
  auto embed = load(weights.at("tok_embeddings.weight"), dim, id * dim);
  std::array<Vec, 3> residual{embed, embed, embed};
  auto read = [&](const Str& r, const Str& n) {
    auto a = load(weights.at(r + ".read_logit"), 3);
    auto w = load(weights.at(n + ".weight"), dim);
    Vec z(dim);
    for (int j = 0; j < 3; j++) {
      float f = sig(a[j]);
      for (size_t i = 0; i < dim; i++)
        z[i] += f * residual[j][i];
    }
    norm(z.data(), dim, w.data());
    return z;
  };
  auto write = [&](const Str& p, const Vec& update) {
    auto a = load(weights.at(p + ".writer.write_logit"), 3),
         b = load(weights.at(p + ".writer.discount.retention_logit"), 3);
    for (int j = 0; j < 3; j++) {
      float f = 2 * sig(a[j]), d = 1 - .1f * sig(-b[j]);
      for (size_t i = 0; i < dim; i++)
        residual[j][i] = bf(residual[j][i] * d + f * update[i]);
    }
  };
  int linear = 0, attn = 0;
  for (auto block : blocks) {
    if (cancel && cancel())
      throw std::runtime_error("NemoChonk execution cancelled");
    auto p = "layers." + std::to_string(block.mixer) + ".";
    auto x = read(p + "attention_connection.reader", p + "attention_norm");
    Vec shortcut;
    if (block.ffn == 'E')
      shortcut = read(p + "shortcut_moe_reader", p + "shortcut_moe_pre_norm");
    auto y = block.kind == 'M'
                 ? gdp(st.p->gdp[linear++], p + "attention.", x, pos)
                 : sparse(st, attn++, p + "attention.", x);
    write(p + "attention_connection", y);
    if (!block.ffn)
      continue;
    if (block.ffn == '-')
      p = "layers." + std::to_string(block.mixer + 1) + ".";
    x = read(p + "ffn_connection.reader", p + "ffn_norm");
    if (block.ffn == 'E')
      y = moe(p, x, shortcut);
    else {
      y = project(p + "ffn.ffn.w1", x);
      activate(y);
      y = project(p + "ffn.ffn.w2", y);
    }
    write(p + "ffn_connection", y);
  }
  auto z = read("wide_residual_readout", "norm");
  std::copy(z.begin(), z.end(), st.p->frontier);
  st.p->position++;
}
}  // namespace nano
