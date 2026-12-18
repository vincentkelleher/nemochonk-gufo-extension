#include <algorithm>
#include <cmath>
#include <cstring>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/generated/nemochonk_nano_constants.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/registry.hpp>

#include "cache.hpp"
namespace nano {
namespace g = gufo::ext;
namespace {
struct Session final : g::TextRunnerState {
  c::Adapter& cache;
  Slot& slot;
  CancellationCheck cancel;
  Session(c::Adapter& a, c::Slot& s) : cache(a), slot(dynamic_cast<Slot&>(s)) {}
  void Invalidate() noexcept override { (void)cache.Invalidate(slot); }
  void SetCancellationCheck(const CancellationCheck& check) override {
    cancel = check;
  }
};
class Runner final : public g::TextModelRunner {
  size_t cap;
  Tokenizer tokenizer;
  mutable Engine model;
  mutable std::mutex execute;

public:
  Runner(const Path& p, size_t n, bool grouped)
      : cap(n), tokenizer(p), model(p) {
    // Grouped expert dispatch: bit-identical to scalar, and the only path that
    // keeps all ten routed experts on the device (see BANDWIDTH-AUDIT.md).
    model.grouped_experts = grouped;
    // Fill the expert slab while the checkpoint is still in page cache from
    // verification. Doing it here costs one sequential pass at load; leaving it
    // to the first tokens costs ~2.3 GiB of faulted uploads on every token.
    model.preload_experts();
  }
  g::TextRunnerDescriptor Descriptor() const override {
    g::TextRunnerDescriptor d;
    d.model_id = "nemochonk-nano";
    d.max_context = uint32_t(cap);
    d.state_abi = "nemochonk-ar-v1";
    d.capabilities.incremental_prefill = true;
    d.capabilities.incremental_text_is_exact = true;
    d.capabilities.final_token_advance_required = false;
    d.scheduling = {
        .pass_tokens = 8, .max_layer_groups = 1, .max_yield_decode_width = 1};
    gufo::sampling::TextSamplingValues v;
    v.temperature = 1;
    v.top_k = 0;
    v.top_p = 1;
    v.min_p = 0.005f;
    d.sampling_defaults = gufo::sampling::TextSamplingDefaults{v, v, v};
    return d;
  }
  g::TextRunnerResourceClaim ResourceClaim() const override {
    g::TextRunnerResourceClaim r;
    size_t bytes = sizeof(Private) + sizeof(Row) * cap;
    r.resident_weights_bytes = 10150420926ULL;
    // State capacity is a budget, not the allocation size. Gufo charges
    // (per-request state + scratch) for each slot. Reserve room for lazy
    // uploads before admitting sessions against the shared UMA ceiling.
    const size_t available = g::HostAvailableBytes();
    const size_t reserve = *r.resident_weights_bytes + (4ULL << 30);
    r.state_capacity_bytes = available > reserve ? available - reserve : 0;
    r.requires_device_runtime_lock = true;
    r.per_request_state_bytes = bytes;
    r.temporary_scratch_bytes = 128ULL << 20;
    r.retained_snapshot_capacity_bytes = bytes * 2;
    r.retained_snapshot_ceiling_bytes = bytes * 4;
    return r;
  }
  std::vector<g::TextExecutionPlan> SupportedPlans() const override {
    return {{g::TextExecutionPlanKind::kSerial, 1}};
  }
  const Engine& engine() const { return model; }
  // Opt-in fast sparse attention (see `create`). Tolerance-gated, not
  // bit-identical; the host path stays the default and the fallback.
  void set_gpu_attention() const { model.gpu_attention = true; }
  // Device GDP recurrence: bit-identical (nemochonk_gdpcore parity gate) and
  // 6.7x faster including the state round trip. The host head loop stays the
  // fallback on any device failure.
  void set_gpu_recurrence() const { model.gpu_recurrence = true; }
  // Gufo 0.3.67 requires a '<' in parser markers. Translate only the
  // generated control ID, never prompt text or raw decoded vocabulary.
  std::string ToolDialectId() const override { return "nemochonk"; }
  std::string outputPiece(uint32_t id) const {
    return id == 9 ? std::string(callMarker) : tokenizer.piece(id);
  }
  std::shared_ptr<const gufo::sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    using V = gufo::sampling::ConstraintVocabulary;
    return std::make_shared<V>(vocab, [this](uint32_t t) {
      // EOS is itself the grammar's close literal; a stop-only piece
      // cannot advance the grammar. SelectNext still stops at ID 2.
      return V::Piece{outputPiece(t), false};
    });
  }
  uint32_t VocabularySize() const override { return vocab; }
  ReasoningTags ReasoningBudgetTags() const override {
    return {"[THINK]", "[/THINK]", {"[/THINK]"}};
  }
  ReasoningMarkup ReasoningDelimiters() const override {
    return {"[THINK]", "[/THINK]"};
  }
  Ids Tokenize(std::string_view s) const override {
    return tokenizer.encode(s);
  }
  Ids TokenizeControl(std::string_view s) const override {
    if (s == "[THINK]")
      return {34};
    if (s == "[/THINK]")
      return {35};
    if (s == "</s>")
      return {2};
    return Tokenize(s);
  }
  std::optional<Ids> RenderAndTokenize(
      const g::ChatRequest& req) const override {
    return tokenizer.prompt(req);
  }
  std::string Decode(std::span<const uint32_t> ids) const override {
    return tokenizer.decode(ids);
  }
  std::unique_ptr<g::ComponentCacheResources> CreateComponentCacheResources(
      c::ResourceLedger& ledger, size_t) const override {
    gufo::hip::ComponentCacheHooks hooks;
    hooks.host_ceiling = []() { return g::HostSnapshotCeilingBytes(); };
    return gufo::hip::CreateHipComponentCacheResources(adapter(cap), ledger,
                                                       std::move(hooks));
  }
  std::unique_ptr<g::TextRunnerState> BindComponentState(
      c::Adapter& a, c::Slot& s) const override {
    return std::make_unique<Session>(a, s);
  }
  size_t CheckpointPosition(const g::TextRunnerState& st) const override {
    return dynamic_cast<const Session&>(st).slot.state.p->position;
  }
  void ReconcileComponentState(g::TextRunnerState& st,
                               size_t n) const override {
    if (CheckpointPosition(st) != n ||
        !dynamic_cast<Session&>(st).slot.IsValid())
      throw std::logic_error("invalid Nano restore");
  }
  bool HasDecodeFrontier(const g::TextRunnerState& st) const override {
    return CheckpointPosition(st) > 0;
  }
  void run(Session& s, std::span<const uint32_t> tokens) const {
    std::lock_guard lock(execute);
    auto& slot = s.slot;
    auto& state = slot.state;
    auto pos = state.p->position;
    if (!slot.IsValid() || pos > cap || tokens.size() > cap - pos)
      throw std::invalid_argument("invalid NemoChonk pass");
    slot.guard.BeforeOverwrite({0}, pos, pos + tokens.size());
    // Snapshot into the slot's reusable buffer rather than allocating one per
    // call; the pass can throw on cancellation or a bad token and must then
    // leave no trace.
    *slot.rollback = *state.p;
    try {
      // One tile rather than a token loop, so the batched path is the
      // production path. `Engine::prefill` is currently a loop over `step` and
      // is bit-identical to it at every width (tests/prefillparity.cpp); the
      // batching work lands behind this seam.
      model.prefill(state, tokens, s.cancel);
    } catch (...) {
      state.p.swap(slot.rollback);
      throw;
    }
  }
  g::TextPrefillStep Prefill(g::TextRunnerState& st,
                             std::span<const uint32_t> prompt, size_t off,
                             size_t limit) const override {
    if (off > prompt.size() || off != CheckpointPosition(st) ||
        prompt.size() > cap)
      throw std::invalid_argument("NemoChonk prefill frontier or length");
    auto n = std::min({prompt.size() - off, limit, size_t(8)});
    auto& s = dynamic_cast<Session&>(st);
    try {
      run(s, prompt.subspan(off, n));
    } catch (...) {
      if (s.cancel && s.cancel())
        return {.interrupted = true};
      throw;
    }
    return {.consumed_tokens = n, .decode_ready = off + n == prompt.size()};
  }
  g::TextDecodeSelection SelectNext(
      g::TextRunnerState& st,
      gufo::sampling::SamplerState& sampler) const override {
    std::lock_guard lock(execute);
    auto& slot = dynamic_cast<Session&>(st).slot;
    if (!slot.IsValid())
      throw std::logic_error("invalid Nano state");
    if (CheckpointPosition(st) >= cap)
      return {.stop = true, .piece = {}, .logprobs = {}};
    auto logits = model.logits(slot.state);
    if (!std::all_of(logits.begin(), logits.end(),
                     [](float f) { return std::isfinite(f); }))
      throw std::runtime_error("nonfinite Nano logits");
    auto id = sampler.Sample(logits);
    bool stop = id == 2 && st.stop_at_eos();
    return {.stop = stop,
            .token = id,
            .piece = stop ? std::string{} : outputPiece(id),
            .logprobs = gufo::sampling::CollectLogprobs(
                logits, id, sampler.config().logprobs)};
  }
  void Advance(g::TextRunnerState& st, uint32_t token) const override {
    run(dynamic_cast<Session&>(st), {&token, 1});
  }
};
}  // namespace
std::shared_ptr<g::TextModelRunner> create(const g::TextRunnerOptions& o,
                                           std::string* err) {
  try {
    if (o.speculative.backend != g::TextSpeculativeBackend::kDisabled ||
        !o.speculative.draft_model_path.empty() ||
        !o.vision_model_path.empty() || o.enable_yarn)
      throw std::invalid_argument("NemoChonk supports AR text only");
    if (o.max_context > maxctx)
      throw std::invalid_argument("NemoChonk experimental context limit: 8192");
    // Grouped expert dispatch is bit-identical to the scalar path
    // (`nemochonk_routed_test`: full prompt state, KV rows and logits match the
    // scalar engine byte for byte) and measured ~41% faster at depth with the
    // GPU attention path. It is therefore the default; pass
    // `--nano-grouped-experts=false` to fall back to the scalar experts.
    const auto* grouped =
        g::FindOption<bool>(o.provider_options, "--nano-grouped-experts");
    // Device sparse attention is faster but NOT bit-identical (device expf
    // differs from libm by up to 1.4e-3 relative; `nemochonk_attnparity` and
    // `nemochonk_quantattn` gate it on tolerance, not identity). It stays
    // opt-in until a numerics qualification lands.
    const auto* attention =
        g::FindOption<bool>(o.provider_options, "--nano-gpu-attention");
    auto runner = std::make_shared<Runner>(
        o.model_path, o.max_context ? o.max_context : maxctx,
        grouped ? *grouped : true);
    if (attention && *attention) {
      // Qualify the numerics before trusting the fast attention path in
      // serving: tolerance-gated parity tests, then a greedy token match.
      // Leaving it unset keeps the exact host path.
      runner->set_gpu_attention();
    }
    return runner;
  } catch (const std::exception& e) {
    if (err)
      *err = e.what();
    return {};
  }
}
}  // namespace nano
void nemochonk_provider_register(gufo::ext::Registry& r) {
  r.AddProvider(
      gufo::ext::generated::extension_nemochonk_nano::kProvider_nemochonk_nano);
  r.AddTextProvider(
      {.id = "nemochonk-nano", .probe = &nano::probe, .create = &nano::create});
}
