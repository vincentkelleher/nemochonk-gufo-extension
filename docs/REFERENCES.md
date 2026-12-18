# Nano reference audit

The architecture reference is Mistral's implementation. The llama.cpp ports are independent cross-checks, not a teacher-logit trace. The pins below matter because the scope of PR #35025 changed.

## GDP layout and recurrence

Mistral's `gdp.py` views K and V as `[token, head, update, dim]` and unflattens beta as `[token, head, update]` (lines 952–964). `_expand_householder_updates` then transposes head and update to sequence the recurrent kernel. Decay is applied on the first update, and the query reads on the last.[1]

Our file-order offset `3*h + u` is **head-major**. The previous description of this as update-major was wrong. `_reorder_updates` in the merged llama.cpp port serves a different consumer layout. Do not copy its permutation into the native loader without changing all of K, V, beta, convolution channels and the consumer together.[1][2][3]

## Conversion and numerical evidence

The merged #35028 converter skips the `.qscale_weight` companion when the corresponding tensor is BF16. It also folds stream coefficients at conversion time and rearranges GDP channels.[2][3] At the pinned Nano revision, all 104 `layers.*.qscale_weight` companions in the local headers pair with BF16 weights. Our `src/gemv.hip` applies `e4m3(v / s) * s` on first upload and `src/engine.cpp` quantizes the matching activations. These paths are not proven equivalent to skipping the scales. The current #35025 diff is not evidence for the earlier `_fp8_round` claim.[4]

Keep the current arithmetic as control. Compare individual scaled matrices, activations and matched-history logits to the official backend before changing cast points. A byte-exact storage repack or a scalar-vs-batched parity test cannot establish teacher parity.

## Speculation and rollback

At head `c6d7b7c1bd1352b054218084e1d097fd0950590a`, #35025 is a recurrent replay follow-up. It passes the number of Householder updates per token into recurrent attention. A rejected token requires undoing three recurrent updates, not one. Its example restored fewer checkpoints with replay, but the reported Metal timings are not performance evidence for gfx1151.[4][5]

The extension is still AR-only. For any future MTP implementation compare all accepted-prefix lengths with direct execution, including the convolution history, recurrent state, sparse rows, positions and next logits. Keep this in the extension; scheduling and cache retention remain Gufo's responsibility.[6]

## Sources

[1] https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/gdp.py
[2] https://github.com/ggml-org/llama.cpp/pull/35028
[3] https://github.com/ggml-org/llama.cpp/blob/80ca635e13fe0baadbb82861e5937b0400ce7ba2/conversion/nemochonk.py
[4] https://github.com/ggml-org/llama.cpp/pull/35025
[5] https://github.com/ggml-org/llama.cpp/blob/c6d7b7c1bd1352b054218084e1d097fd0950590a/src/models/nemochonk.cpp
[6] https://github.com/gufo-org/gufo/blob/616aafff9f1a7f34e5614e7b950dbad840685812/docs/writing-extensions.md
