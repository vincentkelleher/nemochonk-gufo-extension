#include "engine.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <numeric>
#include <span>
#include <thread>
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
Vec quant(Vec x, int group = 32) {
  for (size_t i = 0; i < x.size(); i += group) {
    float s = power(x.data() + i, group);
    for (int j = 0; j < group; j++)
      x[i + j] = fp8(x[i + j] / s) * s;
  }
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
// `value` is a pure function of one byte with 256 possible inputs, and at depth
// it runs once per element of every gathered K/V row on every sparse layer.
// Calling it through a table of its own results is bit-identical by
// construction for every possible input, and measured 21x faster on the gather
// shape (0.69 -> 14.44 GB/s). The table is built from `value` itself, so the
// two cannot drift apart.
struct ValueTable {
  float v[256];
  ValueTable() {
    for (int c = 0; c < 256; c++)
      v[c] = value(uint8_t(c));
  }
};
const ValueTable kValues;
inline float value_fast(uint8_t c) {
  return kValues.v[c];
}
// Process-wide parallelism for the scalar parts of a block.
//
// Several stage loops here are sets of independent serial chains: the three GDP
// convolutions touch disjoint channel ranges, and the 24 GDP heads each own
// their own q/k/v/gate slices and state rows. Splitting them across threads
// reorders nothing and stays bit-identical.
//
// The pool is `thread_local`, so a calling thread has exclusive use of it and
// the body pointer cannot be overwritten by another engine mid-call. The caller
// waits until every worker has entered and left the epoch, so a late worker can
// never touch a body that has gone out of scope.
class WorkerPool {
public:
  static WorkerPool& Get() {
    static thread_local WorkerPool pool;
    return pool;
  }
  template<typename Body>
  void Run(int n, Body& body) {
    if (n <= 1 || threads_.empty()) {
      for (int i = 0; i < n; i++)
        body(i);
      return;
    }
    {
      std::lock_guard lock(m_);
      body_ = [&body](int i) { body(i); };
      next_ = 0;
      limit_ = n;
      arrived_ = 0;
      ++epoch_;
    }
    cv_.notify_all();
    for (int i = Take(); i >= 0; i = Take())
      body(i);
    std::unique_lock lock(m_);
    done_.wait(lock, [&] {
      return arrived_ == int(threads_.size()) && next_ >= limit_ &&
             active_ == 0;
    });
  }

private:
  WorkerPool() {
    const int want = int(std::thread::hardware_concurrency());
    const int count = std::max(0, std::min(9, want) - 1);
    try {
      for (int w = 0; w < count; ++w)
        threads_.emplace_back([this] { Loop(); });
    } catch (...) {
      stop_ = true;
      for (auto& t : threads_)
        if (t.joinable())
          t.join();
      threads_.clear();
    }
  }
  ~WorkerPool() {
    {
      std::lock_guard lock(m_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : threads_)
      if (t.joinable())
        t.join();
  }
  int Take() {
    std::lock_guard lock(m_);
    return next_ < limit_ ? next_++ : -1;
  }
  void Loop() {
    unsigned long long seen = 0;
    for (;;) {
      std::unique_lock lock(m_);
      cv_.wait(lock, [&] { return stop_ || epoch_ != seen; });
      if (stop_)
        return;
      seen = epoch_;
      ++active_;
      ++arrived_;
      lock.unlock();
      for (int i = Take(); i >= 0; i = Take())
        body_(i);
      lock.lock();
      --active_;
      if (active_ == 0)
        done_.notify_all();
    }
  }

  std::mutex m_;
  std::condition_variable cv_, done_;
  std::vector<std::thread> threads_;
  std::function<void(int)> body_;
  int next_ = 0, limit_ = 0, active_ = 0, arrived_ = 0;
  unsigned long long epoch_ = 0;
  bool stop_ = false;
};

// Silu(x) = x * sigmoid(x). Must stay as `x * sig(x)` with `sig` computing the
// reciprocal first: rewriting it as `x / (1 + exp(-x))` is the same real number
// but a different sequence of float operations, and it moved the trace by one
// bit per value (measured: 1,048,577 bytes differ). The transcendentals in this
// loop are therefore a fidelity trade, not a free optimisation.
inline float silu(float x) {
  return x * sig(x);
}
void put(Kv& row, int part, const float* src) {
  float s = power(src, 128);
  row.scale[part] = s;
  for (int j = 0; j < 128; j++)
    row.data[part][j] = code(fp8(src[j] / s));
}
float get(const Kv& r, int part, int j) {
  return r.scale[part] * value_fast(r.data[part][j]);
}
}  // namespace
// W1 is rounded to BF16 before the routed activation. Evaluate the original
// host math once for every positive BF16 input, avoiding a device-specific
// tanh approximation. The second plane maps the same input to its block scale.
Vec routed_tables() {
  Vec values(32768);
  for (size_t i = 0; i < values.size(); ++i)
    values[i] = unpack(uint16_t(std::min<size_t>(i, 0x7f7f)));
  activate(values, true);
  values.resize(65536);
  for (size_t i = 0; i < 32768; ++i)
    values[i + 32768] = power(&values[i], 1);
  return values;
}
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
// Walk every routed expert once and place it in the slab. The MoE block binds
// 10 experts per layer from `experts.<id>.w1/w2`; nothing else in the model
// reaches that namespace, so this is a complete pass. Sizes are validated by
// the same shape check the forward path uses.
void Engine::preload_experts() {
  size_t stored = 0, layers = 0;
  for (auto block : blocks) {
    if (block.ffn != 'E')
      continue;
    const auto p = "layers." + std::to_string(block.mixer) + ".";
    for (int id = 0; id < 512; ++id) {
      const auto e = p + "experts." + std::to_string(id) + ".";
      for (const auto& name : {"w1", "w2"}) {
        const auto& t = weights.at(e + name + ".weight");
        const auto& s = weights.at(e + name + ".weight_scale");
        gpu.preload_expert(t.ptr, s.ptr, t.rows, t.cols * 2);
        ++stored;
      }
    }
    ++layers;
  }
  if (stored != 2 * 512 * size_t(layers))
    throw std::runtime_error("incomplete expert preload");
}
Vec Engine::project(const Str& name, const Vec& x) {
  auto& t = weights.at(name + ".weight");
  auto s = weights.tensors.find(name + ".qscale_weight");
  if (t.cols != x.size() || t.bytes != 2 * t.rows * t.cols)
    throw std::runtime_error("shape mismatch: " + name);
  Vec y = s == weights.tensors.end()
              ? gpu.dense(t.ptr, nullptr, int(t.rows), x)
              : gpu.dense(t.ptr, reinterpret_cast<const float*>(s->second.ptr),
                          int(t.rows), quant(x));
  if (name != "output" && !name.ends_with(".gate"))
    for (float& v : y)
      v = bf(v);
  return y;
}
Vec Engine::project(const Str& name, const Vec& x, const Vec& quantized) {
  auto& t = weights.at(name + ".weight");
  auto s = weights.tensors.find(name + ".qscale_weight");
  if (t.cols != x.size() || t.bytes != 2 * t.rows * t.cols)
    throw std::runtime_error("shape mismatch: " + name);
  std::vector<float> owned;
  const Vec* arg = &x;
  if (s != weights.tensors.end()) {
    if (quantized.size() == x.size()) {
      arg = &quantized;
    } else {
      owned = quant(x);
      arg = &owned;
    }
    auto y = gpu.dense(t.ptr, reinterpret_cast<const float*>(s->second.ptr),
                       int(t.rows), *arg);
    if (name != "output" && !name.ends_with(".gate"))
      for (float& v : y)
        v = bf(v);
    return y;
  }
  auto y = gpu.dense(t.ptr, nullptr, int(t.rows), x);
  if (name != "output" && !name.ends_with(".gate"))
    for (float& v : y)
      v = bf(v);
  return y;
}
Vec Engine::logits(const State& st) {
  if (!st.p->position)
    throw std::runtime_error("empty frontier");
  return project("output", Vec(st.p->frontier, st.p->frontier + dim));
}
Vec Engine::gdp(GDP& state, const Str& p, const Vec& x, size_t pos) {
  // Six of the seven GDP projections read the same `x` and none of them carries
  // a `.qscale_weight`, so they can go through one batched launch: one
  // activation upload, one kernel, one result download instead of six of each.
  //
  // The quantized vector is deliberately NOT used here. `project` passes the
  // raw input when a projection has no qscale companion, and this checkpoint's
  // GDP mixer has none - passing the quantized form instead was why an earlier
  // attempt at this batch diverged on the first trace byte.
  //
  // `gemv` keeps every row's reduction order, so the outputs are bit-identical
  // to six single calls.
  std::vector<GemvJob> jobs;
  for (const char* name : {"wq", "wk", "wv", "wo_gate", "w_decay", "w_beta"}) {
    const auto& t = weights.at(p + name + ".weight");
    if (t.cols != x.size() || t.bytes != 2 * t.rows * t.cols ||
        weights.tensors.count(p + name + ".qscale_weight"))
      return gdp_single(state, p, x, pos);
    jobs.push_back({t.ptr, nullptr, x.data(), t.rows, t.cols, false});
  }
  std::vector<Vec> out;
  try {
    out = gpu.gemv(jobs);
  } catch (...) {
    return gdp_single(state, p, x, pos);
  }
  if (out.size() != jobs.size())
    return gdp_single(state, p, x, pos);
  for (size_t i = 0; i < out.size(); i++)
    if (out[i].size() != jobs[i].rows)
      return gdp_single(state, p, x, pos);
  // `project` rounds every non-head, non-gate output to BF16; match it exactly.
  for (auto& v : out)
    for (float& a : v)
      a = bf(a);
  return gdp_rest(state, p, x, pos, out[0], out[1], out[2], out[3], out[4],
                  out[5]);
}
Vec Engine::gdp_single(GDP& state, const Str& p, const Vec& x, size_t pos) {
  auto q = project(p + "wq", x), k = project(p + "wk", x),
       v = project(p + "wv", x), gate = project(p + "wo_gate", x);
  auto decay = project(p + "w_decay", x), beta = project(p + "w_beta", x);
  return gdp_rest(state, p, x, pos, q, k, v, gate, decay, beta);
}
Vec Engine::gdp_rest(GDP& state, const Str& p, const Vec& x, size_t pos, Vec& q,
                     Vec& k, Vec& v, Vec& gate, Vec& decay, Vec& beta) {
  // These are constant for the whole model lifetime, but `load` expands them
  // from BF16 into a fresh Vec on every layer of every token: 67584 conv
  // elements plus A_log/dt_bias/o_norm per layer, 8.2 MiB of expansion per
  // token across 32 layers. Cache them once, keyed by projection prefix.
  auto& c = gdp_const[p];
  if (!c.ready) {
    c.a = load(weights.at(p + "decay.A_log"), 24);
    c.bias = load(weights.at(p + "decay.dt_bias"), 24);
    c.w = load(weights.at(p + "o_norm.weight"), 1536);
    c.fq = load(weights.at(p + "q_conv1d.weight"), 3072 * 4);
    c.fk = load(weights.at(p + "k_conv1d.weight"), 9216 * 4);
    c.fv = load(weights.at(p + "v_conv1d.weight"), 4608 * 4);
    c.ready = true;
  }
  const auto& a = c.a;
  const auto& bias = c.bias;
  const auto& w = c.w;
  auto conv = [&](Vec& z, const Vec& f, size_t offset) {
    const size_t n = z.size();
    // Stage the three history rows once. The taps only depend on `i`, not on
    // the loop order, so this is the same arithmetic with the ring indexing
    // hoisted out of the inner body.
    const uint16_t* h0 = state.conv[(pos) % 3];
    const uint16_t* h1 = state.conv[(pos + 1) % 3];
    const uint16_t* h2 = state.conv[(pos + 2) % 3];
    uint16_t* out_row = state.conv[pos % 3];
    for (size_t i = 0; i < n; i++) {
      const float prev = unpack(h1[offset + i]);
      const float sum =
          z[i] * f[4 * i + 3] + unpack(h0[offset + i]) * f[4 * i] +
          prev * f[4 * i + 1] + unpack(h2[offset + i]) * f[4 * i + 2];
      out_row[offset + i] = pack(z[i]);
      z[i] = bf(silu(sum));
    }
  };
  // The three convolutions write disjoint channel ranges of the same history
  // row, so running them concurrently changes no arithmetic. Each was a serial
  // pass of up to 9,216 channels with a Silu per element.
  {
    auto pass = [&](int which) {
      if (which == 0)
        conv(q, c.fq, 0);
      else if (which == 1)
        conv(k, c.fk, q.size());
      else
        conv(v, c.fv, q.size() + k.size());
    };
    WorkerPool::Get().Run(3, pass);
  }
  // Device recurrence: bit-identical (see gdp_core.hpp) and 6.7x faster than
  // the host head loop, including the per-call state round trip. Every
  // transcendental stays on the host — this block computes the same retain,
  // sig(beta) and sig(gate) scalars the head loop would, then the kernel does
  // only sequential FMAs. The unit normalization of q and the keys happens
  // here, exactly as the head loop does it, before the kernel sees them.
  if (gpu_recurrence) {
    Vec retain(24), sigbeta(72), siggate(1536);
    for (int h = 0; h < 24; h++) {
      float d = decay[h] + bias[h];
      retain[h] =
          std::exp(-std::exp(a[h]) *
                   (std::max(d, 0.f) + std::log1p(std::exp(-std::abs(d)))));
    }
    for (int j = 0; j < 72; j++)
      sigbeta[j] = sig(beta[j]);
    for (int i = 0; i < 1536; i++)
      siggate[i] = sig(gate[i]);
    for (int h = 0; h < 24; h++)
      unit(q.data() + 128 * h, 128);
    for (int j = 0; j < 72; j++)
      unit(k.data() + 128 * j, 128);
    try {
      auto out_dev = gdp_core.run(q, k, v, gate, retain, sigbeta, siggate,
                                  &state.matrix[0][0][0]);
      if (out_dev.size() == 1536) {
        Vec out2(1536);
        std::copy(out_dev.begin(), out_dev.end(), out2.begin());
        // Per-head o-norm, identical to the host head loop.
        for (int h = 0; h < 24; h++)
          norm(out2.data() + 64 * h, 64, w.data() + 64 * h);
        return project(p + "wo", out2);
      }
    } catch (...) {
      // fall through to the host recurrence
    }
  }
  Vec out(1536);
  // The 24 heads are independent: each owns q[128h..), k[384h..), v[192h..),
  // gate[64h..), out[64h..) and its own 64x128 state rows, and no head reads
  // another's. Splitting them across threads therefore reorders nothing.
  auto head = [&](int h) {
    float d = decay[h] + bias[h];
    float retain =
        std::exp(-std::exp(a[h]) *
                 (std::max(d, 0.f) + std::log1p(std::exp(-std::abs(d)))));
    auto* query = q.data() + 128 * h;
    unit(query, 128);
    for (int j = 3 * h; j < 3 * h + 3; j++) {
      auto key = k.data() + j * 128;
      unit(key, 128);
    }
    for (int r = 0; r < 64; r++) {
      auto& mem = state.matrix[h][r];
      for (float& elem : mem)
        elem *= retain;
      for (int j = 3 * h; j < 3 * h + 3; j++) {
        auto key = k.data() + 128 * j;
        float delta = sig(beta[j]) * (v[64 * j + r] - dot(key, mem, 128));
        for (int i = 0; i < 128; i++)
          mem[i] += delta * key[i];
      }
      int i = h * 64 + r;
      out[i] =
          bf(dot(query, mem, 128) / std::sqrt(128.f)) * gate[i] * sig(gate[i]);
    }
    norm(out.data() + 64 * h, 64, w.data() + 64 * h);
  };
  WorkerPool::Get().Run(24, head);
  return project(p + "wo", out);
}
// Issue one batched launch for a set of projections that all read `x`, and
// return the results in argument order. Each name is resolved against
// `weights.at(name + ".weight")`. Returns an empty vector when any projection
// is scale-quantized or shape-mismatched, or when the device refuses the batch,
// so the caller can fall back to single calls without changing arithmetic.
//
// `gemv` keeps every row's reduction order, so a batched result is
// bit-identical to the same projection issued alone.
std::vector<Vec> Engine::batch(const std::vector<std::string>& names,
                               const Vec& x) {
  std::vector<GemvJob> jobs;
  jobs.reserve(names.size());
  for (const auto& name : names) {
    auto it = weights.tensors.find(name + ".weight");
    if (it == weights.tensors.end() || it->second.cols != x.size() ||
        it->second.bytes != 2 * it->second.rows * it->second.cols ||
        weights.tensors.count(name + ".qscale_weight"))
      return {};
    jobs.push_back({it->second.ptr, nullptr, x.data(), it->second.rows,
                    it->second.cols, false});
  }
  std::vector<Vec> out;
  try {
    out = gpu.gemv(jobs);
  } catch (...) {
    return {};
  }
  if (out.size() != jobs.size())
    return {};
  // `project` rounds every non-head, non-gate output to BF16; match that here
  // so a batched value equals the single-call value bit for bit.
  for (size_t i = 0; i < out.size(); i++) {
    if (out[i].size() != jobs[i].rows)
      return {};
    if (names[i] != "output" && !names[i].ends_with(".gate"))
      for (float& a : out[i])
        a = bf(a);
  }
  return out;
}
Vec Engine::sparse(State& st, int layer, const Str& p, const Vec& x) {
  size_t pos = st.p->position;
  auto& row = st.rows.at(pos).layers[layer];
  // wq/wk/wv all read `x`; one launch serves them instead of three.
  auto proj = batch({p + "wq", p + "wk", p + "wv"}, x);
  auto q = proj.empty() ? project(p + "wq", x) : std::move(proj[0]);
  auto k = proj.empty() ? project(p + "wk", x) : std::move(proj[1]);
  auto v = proj.empty() ? project(p + "wv", x) : std::move(proj[2]);
  for (int i = 0; i < 2; ++i) {
    put(row, i, &k[128 * i]);
    put(row, i + 2, &v[128 * i]);
  }
  auto prefix = p + "indexer.";
  auto ln = [&](Vec& z, Str key) {
    auto w = load(weights.at(prefix + key + ".weight"), z.size()),
         b = load(weights.at(prefix + key + ".bias"), z.size());
    norm(z.data(), z.size(), w.data(), b.data());
  };
  auto ik = project(prefix + "wk", x);
  ln(ik, "k_norm");
  put(row, 4, ik.data());
  // Stage this layer's rows in layer-major order for the device kernels. This
  // runs for every position, not only past the indexer threshold: quantized
  // attention needs the table below 2048 too. Only the rows added since the
  // last token are copied, so it amortises to nothing in steady state.
  auto& stage = st.indexer_rows[layer];
  auto& valid = st.indexer_valid[layer];
  if (stage.size() < st.rows.size())
    stage.resize(st.rows.size());
  if (valid > pos + 1)
    valid = 0;  // the session was rewound; rebuild from scratch
  for (size_t i = valid; i <= pos && i < st.rows.size(); i++)
    stage[i] = st.rows[i].layers[layer];
  if (valid < pos + 1)
    valid = pos + 1;
  Ids ids(pos + 1);
  std::iota(ids.begin(), ids.end(), 0);
  if (pos >= 2048) {
    auto in = x;
    ln(in, "q_input_norm");
    auto iq = quant(project(prefix + "wq_b", in), 128),
         wt = project(prefix + "weights_proj", x);
    // Indexer scan: every historical row, scored on the device. Measured
    // 6.669 -> 0.192 ms at 8192 rows (34.7x) and bit-identical to the host scan
    // once the device build sets -ffp-contract=off (tests/indexer.cpp).
    auto device =
        gpu.indexer_scores(iq, wt, stage.data(), pos + 1, st.staging_epoch);
    if (device.size() == pos + 1) {
      ids = best(device, 2048);
    } else {
      Vec scores(pos + 1);
      const float* iq0 = iq.data();
      for (size_t i = 0; i <= pos; i++) {
        auto& r = st.rows[i].layers[layer];
        const uint8_t* code = r.data[4];
        const float scale = r.scale[4];
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int j = 0; j < 128; j++) {
          const float v = scale * value_fast(code[j]);
          a0 += v * iq0[j];
          a1 += v * iq0[128 + j];
          a2 += v * iq0[256 + j];
          a3 += v * iq0[384 + j];
        }
        scores[i] = wt[0] * std::max(0.f, a0) + wt[1] * std::max(0.f, a1) +
                    wt[2] * std::max(0.f, a2) + wt[3] * std::max(0.f, a3);
      }
      ids = best(scores, 2048);
    }
  }
  // On the device: one launch for all 16 heads instead of three host passes per
  // head. Measured 4.689 -> 0.204 ms per layer (23x). The kernel is NOT
  // bit-identical to the host path -- device expf differs from libm exp by up
  // to 1.4e-3 relative -- so this is opt-in and the host path stays the
  // default and the fallback if the device cannot run it.
  //
  // Quantized path: ship the cache rows themselves, so the host does not build
  // the 4 MiB float gather at all. Measured 8.355 -> 0.398 ms per layer (21x)
  // while shipping 1.29 MiB of codes instead of 4.00 MiB of floats, with parity
  // 1.5e-5 against the host gather (tests/quantattn.cpp).
  //
  // The gather used to be built above this branch and then thrown away on the
  // device path: 8 MiB of float per token across the eight layers, plus 1M
  // table lookups, for a buffer nothing read. Build it below instead.
  if (gpu_attention && stage.size() >= pos + 1) {
    std::vector<int> sel(ids.begin(), ids.end());
    auto device = gpu.attention_quantized(q, stage.data(), pos + 1, sel.data(),
                                          sel.size(), st.staging_epoch);
    if (device.size() == 16 * 256) {
      Vec out(device.size());
      for (size_t i = 0; i < out.size(); i++)
        out[i] = bf(device[i]);
      return project(p + "wo", out);
    }
  }
  Vec out(4096), scores(ids.size());
  Vec keys(256 * ids.size()), values(keys.size());
  for (size_t i = 0; i < ids.size(); i++) {
    auto& r = st.rows[ids[i]].layers[layer];
    for (int j = 0; j < 256; j++) {
      keys[256 * i + j] = get(r, j / 128, j % 128);
      values[256 * i + j] = get(r, 2 + j / 128, j % 128);
    }
  }
  if (gpu_attention) {
    auto device = gpu.attention(q, keys, values, ids.size());
    if (device.size() == out.size()) {
      for (size_t i = 0; i < out.size(); i++)
        out[i] = bf(device[i]);
      return project(p + "wo", out);
    }
  }
  for (int h = 0; h < 16; h++) {
    for (size_t i = 0; i < ids.size(); i++)
      scores[i] = dot(q.data() + 256 * h, keys.data() + 256 * i, 256) / 16;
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
  return project(p + "wo", out);
}
// Stage timers for the MoE block, off unless `Engine::profile` is set.
//
// The routed GEMV is 16.8 ms/token at the engine's own shape (tests/routed,
// `28 layers (engine shape)`), but the stage measures 44.86 ms. The missing
// ~28 ms is the structure around the kernel, and this splits it: routing,
// the ten block quantizations, the rank-ordered combine, the residual passes,
// the 768-wide norm and the five dense projections.
struct MoeTimer {
  bool on;
  std::chrono::steady_clock::time_point t;
  double* slot;
  explicit MoeTimer(bool o, double* s) : on(o), slot(s) {
    if (on)
      t = std::chrono::steady_clock::now();
  }
  ~MoeTimer() {
    if (on)
      *slot += std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t)
                   .count();
  }
};
Vec Engine::moe(const Str& p, const Vec& x, const Vec& shortcut) {
  // `gate` (512 rows) and `routed_expert_down_proj` (768 rows) both read
  // `shortcut`, so they go through one batched launch: one activation upload,
  // one kernel, one download instead of two of each. `gate` carries no
  // `.qscale_weight` and `routed_down` does, so the two need different inputs -
  // the batch is only taken when neither is scaled, and the scalar path covers
  // the rest.
  Vec scores, down_raw;
  bool batched = false;
  {
    MoeTimer t(profile, &moe_proj_ms);
    const bool scale_gate =
        weights.tensors.count(p + "gate.qscale_weight") != 0;
    const bool scale_down =
        weights.tensors.count(p + "routed_expert_down_proj.qscale_weight") != 0;
    const auto& gate_w = weights.at(p + "gate.weight");
    const auto& down_w = weights.at(p + "routed_expert_down_proj.weight");
    if (!scale_gate && !scale_down && gate_w.cols == shortcut.size() &&
        down_w.cols == shortcut.size()) {
      std::vector<GemvJob> jobs{{gate_w.ptr, nullptr, shortcut.data(),
                                 gate_w.rows, gate_w.cols, false},
                                {down_w.ptr, nullptr, shortcut.data(),
                                 down_w.rows, down_w.cols, false}};
      try {
        auto out = gpu.gemv(jobs);
        if (out.size() == 2 && out[0].size() == gate_w.rows &&
            out[1].size() == down_w.rows) {
          scores = std::move(out[0]);
          down_raw = std::move(out[1]);
          batched = true;
        }
      } catch (...) {
        batched = false;
      }
    }
    if (!batched) {
      scores = project(p + "gate", shortcut);
      down_raw = project(p + "routed_expert_down_proj", shortcut);
    }
  }
  // `project` rounds outputs to BF16 except the router gate, whose `sigmoid`
  // consumes the raw float; match both rules on the batched path.
  if (batched)
    for (float& a : down_raw)
      a = bf(a);
  ExpertPairs pairs{};
  Ids ids;
  float total = 0;
  {
    MoeTimer t(profile, &moe_route_ms);
    auto keys = scores;
    auto biases =
        reinterpret_cast<const float*>(weights.at(p + "router_biases").ptr);
    for (int i = 0; i < 512; i++) {
      scores[i] = sig(scores[i]);
      keys[i] = scores[i] + biases[i];
    }
    ids = best(keys, pairs.size());
    if (ids.size() != pairs.size())
      throw std::runtime_error("incomplete routing selection");
    for (auto id : ids)
      total += scores[id];
  }
  Vec down;
  {
    MoeTimer t(profile, &moe_quant_ms);
    down = quant(down_raw);
    for (size_t rank = 0; rank < pairs.size(); ++rank) {
      auto e = p + "experts." + std::to_string(ids[rank]) + ".";
      auto bind = [&](const Str& name, size_t rows, size_t cols) {
        const auto& t = weights.at(e + name + ".weight");
        const auto& s = weights.at(e + name + ".weight_scale");
        if (t.rows != rows || t.cols != cols / 2 ||
            t.bytes != rows * cols / 2 || s.rows != rows ||
            s.cols != cols / 32 || s.bytes != rows * cols / 32)
          throw std::runtime_error("expert dimensions");
        return std::pair{t.ptr, s.ptr};
      };
      auto [w1, s1] = bind("w1", 4096, 768);
      auto [w2, s2] = bind("w2", 768, 4096);
      pairs[rank] = {w1, s1, w2, s2};
    }
  }
  Vec mix(768);
  auto combine = [&](size_t rank, const float* y) {
    float factor = 3.16f * scores[ids[rank]] / total;
    for (int i = 0; i < 768; i++)
      mix[i] += factor * y[i];
  };
  {
    MoeTimer t(profile, &moe_experts_ms);
    if (grouped_experts) {
      const auto out = gpu.routed(pairs, down);
      for (size_t rank = 0; rank < pairs.size(); ++rank)
        combine(rank, out.data() + rank * 768);
    } else {
      for (size_t rank = 0; rank < pairs.size(); ++rank) {
        const auto& w = pairs[rank];
        auto f = gpu.expert(w.w1, w.s1, 4096, down);
        for (auto& a : f)
          a = bf(a);
        activate(f, true);
        auto y = gpu.expert(w.w2, w.s2, 768, quant(f));
        combine(rank, y.data());
      }
    }
    for (auto& a : mix)
      a = bf(a);
  }
  auto routed = [&] {
    MoeTimer t(profile, &moe_tail_ms);
    auto w = load(weights.at(p + "routed_expert_norm.weight"), 768);
    norm(mix.data(), 768, w.data());
    return project(p + "routed_expert_up_proj", mix);
  }();
  auto shared = [&] {
    MoeTimer t(profile, &moe_shared_ms);
    auto s = project(p + "shared_experts.w1", x);
    activate(s);
    return project(p + "shared_experts.w2", s);
  }();
  for (size_t i = 0; i < dim; i++)
    shared[i] = bf(shared[i] + routed[i]);
  return shared;
}
// Tile execution.
//
// A tile is a sequence of tokens advanced together. The first version of this
// is deliberately a loop over the per-token path: it exists so the seam, the
// checkpoint invariants and the parity test are in place before any arithmetic
// is reordered. Every later optimisation must keep `prefill(ids)` bit-identical
// to N calls to `step` with the same ids, and `nemochonk_prefillparity`
// enforces it.
//
// The order that must be preserved, and why a naive "layers outer, tokens
// inner" rewrite is wrong here:
//   * GDP is recurrent. Token t's state is a function of token t-1's state, so
//     the 32 GDP layers cannot be evaluated for all tokens at once.
//   * The KV row for token t is written from token t's own activations, and
//     sparse attention at token t may only see rows <= t.
// So the tile keeps tokens outer and layers inner for the stateful blocks, and
// the winnings come from what does not depend on the state: one embedding read,
// one logits projection for the last token only, and - where a projection's
// input is shared across tokens - one launch instead of one per token.
void Engine::prefill(State& st, std::span<const uint32_t> ids,
                     const std::function<bool()>& cancel) {
  for (size_t i = 0; i < ids.size(); i++) {
    if (cancel && cancel())
      throw std::runtime_error("NemoChonk prefill cancelled");
    step(st, ids[i], cancel);
  }
}
void Engine::step(State& st, uint32_t id, const std::function<bool()>& cancel) {
  size_t pos = st.p->position;
  if (pos >= st.rows.size() || id >= vocab)
    throw std::invalid_argument("invalid token/context");
  moe_proj_ms = moe_route_ms = moe_quant_ms = 0;
  moe_experts_ms = moe_tail_ms = moe_shared_ms = 0;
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
  // Per-stage accumulators, enabled by `profile` so a real token can say where
  // its time goes instead of a harness summing separately-built parts.
  double t_gdp = 0, t_sparse = 0, t_moe = 0, t_read = 0, t_write = 0;
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto since = [](auto a) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - a)
        .count();
  };
  for (auto block : blocks) {
    if (cancel && cancel())
      throw std::runtime_error("NemoChonk execution cancelled");
    auto p = "layers." + std::to_string(block.mixer) + ".";
    auto mark = now();
    auto x = read(p + "attention_connection.reader", p + "attention_norm");
    Vec shortcut;
    if (block.ffn == 'E')
      shortcut = read(p + "shortcut_moe_reader", p + "shortcut_moe_pre_norm");
    t_read += since(mark);
    mark = now();
    auto y = block.kind == 'M'
                 ? gdp(st.p->gdp[linear++], p + "attention.", x, pos)
                 : sparse(st, attn++, p + "attention.", x);
    (block.kind == 'M' ? t_gdp : t_sparse) += since(mark);
    mark = now();
    write(p + "attention_connection", y);
    t_write += since(mark);
    if (!block.ffn)
      continue;
    if (block.ffn == '-')
      p = "layers." + std::to_string(block.mixer + 1) + ".";
    mark = now();
    x = read(p + "ffn_connection.reader", p + "ffn_norm");
    t_read += since(mark);
    mark = now();
    if (block.ffn == 'E')
      y = moe(p, x, shortcut);
    else {
      y = project(p + "ffn.ffn.w1", x);
      activate(y);
      y = project(p + "ffn.ffn.w2", y);
    }
    t_moe += since(mark);
    mark = now();
    write(p + "ffn_connection", y);
    t_write += since(mark);
  }
  auto z = read("wide_residual_readout", "norm");
  std::copy(z.begin(), z.end(), st.p->frontier);
  st.p->position++;
  if (profile) {
    last_gdp_ms = t_gdp;
    last_sparse_ms = t_sparse;
    last_moe_ms = t_moe;
    last_read_ms = t_read;
    last_write_ms = t_write;
  }
}
}  // namespace nano
