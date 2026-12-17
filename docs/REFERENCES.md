# Reference implementations and what they corrected

Two upstream ports of NemoChonk were checked against this extension
(2026-12-18). Both are llama.cpp PRs; neither is a Gufo model.

## llama.cpp #35028 — base port (ngxson)

First architecture port: vision, DSA sparse attention, MTP, end-to-end weights.
Independently confirms this extension's structural reading of the checkpoint:
40 execution blocks from the 72-sublayer pattern, the `layers.N` → block
remap, top-2048 sparse selection per query, and the three-stream wide
residual. Their Nano decode figure on an M3 Max is 25.4 tok/s — the same order
this extension needs to reach.

## llama.cpp #35025 — sparse attention, MTP, conversion corrections

This PR carries the corrections that mattered here.

**1. FP8 trunk weights: round, do not rescale.** Their `_fp8_round` is

```python
scale = scale.float().repeat_interleave(block_size, dim=1)
x = (weight.float() / scale).clamp(-448.0, 448.0)
step = torch.exp2(torch.floor(torch.log2(x.abs())).clamp(min=-6.0) - 3.0)
return torch.round(x / step) * step * scale
```

The BF16 checkpoint tensors hold the real values; `qscale_weight` is only the
FP8 grid they were quantized on. Loading them means rounding to that grid, not
rescaling by it. This extension's `e4m3(v / s) * s` performs the same
round-to-grid, and the staged-expert and dense paths were verified bit-exact
against both a CPU oracle (`tests/forward.cpp`) and an inline reference
sequence, so **no change was needed** — the equivalence is now recorded rather
than assumed.

**2. GDP update reordering.** `_reorder_updates` reshapes `wk`/`wv`/`w_beta`
from `[head][householder][dim]` to `[householder][head][dim]` before use,
because "delta-net processes all heads of one update before the next update".
This extension indexes `k[3*h + j]` (update-major) straight out of file order.
**This is an open correctness question** that no local test can settle without a
teacher: it only changes results when Householder updates interact across
heads. It is tracked as the first item to check against a reference trace.

**3. Constants folded at conversion.** `read_logit → sigmoid`, `write_logit →
2·sigmoid`, `retention_logit → diag(1 − max_forget·sigmoid(−x))`, `A_log →
−exp(x)`. This extension applies the same functions at run time in
`Engine::step` and `Engine::gdp`, which is equivalent and costs a few dozen
scalar ops per layer.

**4. Other conversion details** worth checking if numbers still disagree: the
q/k/v depthwise convolution kernels are concatenated as
`cat(q, reorder(k), reorder(v))`, so the conv channel order is not file order;
`moe.routed_scale` is attached as the expert weights scale (3.16 here).

## Consequence for this extension

The two load-time questions — FP8 rounding (now confirmed equivalent) and the
GDP update order (still open) — were the likely causes of any remaining
divergence from the reference. Until a reference logit trace is available, the
GDP update order is the highest-value thing to verify, and every measurement
here should be read as "self-consistent", not "reference-equal".
