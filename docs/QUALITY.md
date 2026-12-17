# Quality — experimental AR bring-up

Status: **unqualified experimental build**. Useful for development and inspection only. No claim of parity with Mistral's reference kernels, no supported service level, no long-context or concurrency qualification.

## Environment

Linux x86-64, Ryzen AI MAX+ 395 / Radeon 8060S `gfx1151`, 125 GiB UMA, ROCm 10.2, GCC 16.2.1 host, AMD clang 24.0.0git device. Gufo `616aafff9f1a7f34e5614e7b950dbad840685812` (extension API 0.3.67), pinned checkout, native CMake 4.5.1. Model revision `9cd610c3f4de49ebdaed5ca745acee74757713d6`, downloaded from Hugging Face and SHA-256 verified by the factory loader. No exclusive host reservation.

## Evidence retained

`docs/evidence/` holds the actual command output logs: `bench-32-16.log` (release CLI benchmark), `http-eos.log` (installed-server HTTP suite with EOS tool grammar), `http-disk.log` (8192-context server with cancellation and disk-restart replay), `prompt.log` (CLI greedy run) and `trace.ids` (the fixed 22-token history used for the candidate trace). Candidate logits stayed in the workspace as `candidate.f32`, 22 rows × 262,144 float32, SHA-256 `208033bbe6e02e0d91f9db4ca32bffca987abac50e54c75607fdeae3f111f222`; per the repo policy large dumps are not committed.

## What passed (real runs, 2026-12-17)

- **Inventory.** All 60,861 tensors and 63,283,851,710 payload bytes across the four shards accounted for exactly once; shard digests match the Hub LFS hashes; the 40-block schedule matches the pinned pattern; `layers.5.*` hole and `layers.1.ffn.ffn.*` dense placement handled.
- **Tokenizer.** Byte-level golden IDs from `mistral-common` 2.0.0rc1 against the pinned `tekken.json`: ASCII, digits, accented/CJK/emoji, literal markers, low/high/max settings blocks, multi-turn assistant history and ordered tool-call/result replay. Control tokens 34/35/2/9 mapped at the output boundary only.
- **Operators.** All 256 packed-byte pairs decoded against explicit E2M1 values; one real 4096×768 expert matrix matched an independent CPU decode (relative tolerance 1e-5) including E8M0 group strides; E4M3 rounding checks (500→448, ties); top-2048 ranking with deterministic ties; sparse attention future-mask and selected-row visibility tests at 2,049 rows using real indexer weights.
- **Cache.** Byte-exact capture/restore round trip of rows and private state through piece boundaries; invalidation latch; position reconciliation; layer-rule and link-graph gates green; CPU-only build reports `requires hip` without HIP.
- **Live AR (installed release, loopback).** `prompt` answered `2 + 2 = 4.` greedily after `[THINK]…[/THINK]`. HTTP: non-stream and SSE identical answers; RAM prefix reuse (22/22 cached, zero prefill); required single tool call finished with `tool_calls` after 38 tokens with correct name and arguments; tool-result replay produced `The weather in Paris is **17°C**.`; a cancelled stream reached the scheduler (`outcome=disconnected`, `finish=cancelled`) and the next request reused the prefix; after a server restart the disk cache restored the full 22-token prefix (restore 11.8 ms) and reproduced the answer.
- **Rejections.** `reasoning_effort: medium`, disabled reasoning, images, schema output, speculative/vision options fail explicitly; the malformed-pattern and malformed-checkout probes fail closed.

## What is not proven

- **Numerical parity.** No authorized NVIDIA reference run and no pinned teacher logits were available. Matched-token KL/top-1/perplexity gates (`tools/compare.py`) have fixture tests only; the candidate trace above has no teacher to compare against. Expect divergence in quantization rounding, GDP accumulation order and router tie handling until measured.
- **Context.** 8,192 was exercised only by a startup guard and one short cancellation test. No long-context, cache-restore-at-depth or million-token evidence.
- **Concurrency and performance stability.** One session, serial execution, cold and single-run numbers only.
- **Tools.** Single required call and result replay only. Parallel calls, forced-choice variants, streaming tool deltas and arbitrary schemas unqualified.
- **Not implemented.** Vision, MTP, new quantizations, multi-GPU, Windows, native JSON-schema output, demand-mapped state.

## Reproduce

```sh
ctest --test-dir "$OUT/gpu" -R '^nemochonk[.]|^extension_(layer_rules|link_graph)_gate$' --output-on-failure
"$OUT/gpu/extensions/build/nemochonk_nano/build/nemochonk_host_test" "$MODEL"
python3 tests/quality_test.py
"$OUT/gpu/extensions/build/nemochonk_nano/build/nemochonk_forward_test" "$MODEL" --trace trace.ids candidate.f32
python3 tests/functional/run_local.py "$INSTALLED/bin/gufo" "$MODEL" --tools --context 8192 --cancel --disk NEW_CACHE_DIR
```

Any future change must re-run the affected gates and update this file; a skipped or missing-weight run is not a pass.
