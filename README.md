# NemoChonk Nano — experimental Gufo extension

Single-device Linux `gfx1151` text inference for `mistralai/NemoChonk-Nano-95B-A7B-Preview`. This is a development build, **not a qualified release**. No bundled model, tokenizer, vLLM runtime or GGUF conversion. The code targets Gufo `616aafff9f1a7f34e5614e7b950dbad840685812` (extension API 0.3.67). Use the pinned Gufo checkout and rebuild together.

## Model

Read [the model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/9cd610c3f4de49ebdaed5ca745acee74757713d6/LICENSE.md) before downloading or serving. It is not the extension license. The separate commercial-license provisions include Model-as-a-Service and aggregate revenue conditions. Obtain the files from the original publisher, keep the notice, and keep the directory immutable during use.

```sh
export MODEL=/absolute/path/to/nano
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6 --local-dir "$MODEL"
```

Only that exact revision is accepted. `params.json`, `tekken.json`, `consolidated.safetensors.index.json` and all four `consolidated-*-of-00004.safetensors` files must be present. The CPU probe checks the config signature and shard sizes. The factory checks full SHA-256 digests, including each shard's header, before inference. This deliberately costs a full sequential read at startup. Do not edit the metadata to change context.

### Optional dual-disk safetensors layout

For the pinned release with shard 1 on the primary and shard 3 on the secondary filesystem, `python3 tools/balance.py "$MODEL" /absolute/secondary/directory` (Python 3.11+) verifies SHA-256, reuses both large shards and splits the tensors from shards 2 and 4 by byte count. The secondary directory must exist. Allow 12 GB free per disk. Both `balanced/` output directories must be new; interrupted writes are not resumed. The originals remain required for the symlinks. No weights are requantized. Pass `--model "$MODEL/balanced"` to select this layout; use the original path to revert. The loader pins both complete layouts independently; mixing shards fails verification.

Use `python3 tests/balance_test.py` for the weight-free test. On this two-NVMe host, `python3 tools/dual_disk_load.py "$MODEL/balanced" /path/to/nemochonk_host_test` advises the OS to release clean pages for those shards and samples whole-device reads during full verification. Avoid unrelated I/O during measurement.

## Build

Use Gufo's Linux [build dependencies](https://github.com/gufo-org/gufo/blob/616aafff9f1a7f34e5614e7b950dbad840685812/docs/install.md) plus `libpcre2-8` with Unicode support. All runtime code is native C++20 and HIP. PCRE2 is dynamically linked through pkg-config. The examples below use dedicated build trees outside the source checkout. Set `EXT` to this repository before changing directory.

```sh
export EXT=$PWD
export OUT=/absolute/path/to/empty-build-area
cd /path/to/gufo
cargo fetch --locked
cmake --preset gpu-test -B "$OUT/gpu" -DGUFO_BUILD_TOOLS=OFF \
  -DGUFO_EXTENSIONS=nemochonk_nano -DGUFO_EXTENSION_DIRS="$EXT"
cmake --build "$OUT/gpu" -j4 --target gufo nemochonk_host_test nemochonk_forward_test nemochonk_cache_test
ctest --test-dir "$OUT/gpu" -R '^nemochonk[.]|^extension_(layer_rules|link_graph)_gate$' --no-tests=error --output-on-failure
cmake --preset release -B "$OUT/build/release" \
  -DGUFO_EXTENSIONS=nemochonk_nano -DGUFO_EXTENSION_DIRS="$EXT"
cmake --build "$OUT/build/release" --target gufo -j4
cmake --install "$OUT/build/release" --prefix "$OUT/installed"
export GUFO=$OUT/installed/bin/gufo
"$GUFO" diagnose --section extensions --json
```

For CPU-only contracts configure `--preset cpu-test` in a different build tree, build `gufo nemochonk_host_test`, and run `nemochonk.host`. CPU diagnostics must report `requires hip`, not a usable inference provider. Uninstalled system libraries must be on the loader path in both build and runtime environments.

## Use

```sh
"$GUFO" prompt -m "$MODEL" -p 'What is 2+2?' -t 0 -n 128
"$GUFO" serve llm --model "$MODEL" --host 127.0.0.1 --port 19485 \
  --context 512 --sessions 1 --cache-ram-bytes 134217728
```

Use `/v1/chat/completions`, model `nemochonk-nano`, effort `low`, `high` (default) or `max`. Allow enough output tokens for both reasoning and final content. For recommended non-greedy sampling use temperature 1, top-p 1, min-p 0.005 explicitly, particularly on the CLI. This is a local development server; do not expose it publicly. Tools are requests for an application to interpret, never executed by this extension.

### Experimental grouped experts

`--nano-grouped-experts` opts `prompt`, `bench` and `serve` into the grouped HIP path. It runs the ten selected W1 projections, BF16 activation and group quantization, and W2 projections in three kernel launches with one output download. The CPU still selects experts and accumulates their contributions in rank order. Omit the option for the original scalar path. To test, build `nemochonk_routed_test` alongside the existing test targets. Run it without arguments for bounded synthetic bit-parity checks or with `"$MODEL" docs/evidence/trace.ids` for a matched short-context comparison on an idle GPU.

## Implementation and limits

- Forty execution blocks compiled from 72 sublayers. GDP recurrence, convolutions, triple residual streams, sparse selection/attention, routing and norms are host operations. GPU kernels perform the dense and packed matrix-vector products, including the output head. Scaled projections round to E4M3 using the supplied scale; routed experts stay packed E2M1 with E8M0 scales. Arithmetic parity with Mistral's NVIDIA kernels has **not** been established.
- Dense projections are retained on the GPU after first use. The original weights are file-mapped. Only selected expert matrices are staged to a reusable GPU buffer; this reduces persistent memory, but can cause page faults and substantial CPU/GPU synchronization. The 59 GiB checkpoint is not a recommended RAM limit. Check free memory and cgroup headroom before starting.
- The runner serializes work. The host cache stores one interleaved append row for all eight sparse layers and one private payload with the recurrent matrices, convolution tails, normalized frontier and token position. This version uses fixed host allocations, not demand-mapped device regions. It snapshots the private payload for rollback. RAM and disk budget, slot ownership and retention are Gufo's responsibility.
- The tokenizer uses the exact Tekken file's split regex and byte ranks. Only ordered tool result replay is implemented. Gufo requires `<` in a tool marker; ID 9 is translated at the output boundary only. The model still receives native `[TOOL_CALLS]` and `[ARGS]` IDs. Constrained parallel calls, arbitrary tool schemas and tool streaming have not been qualified.
- Maximum accepted context is 8,192 total tokens. This is a guardrail, **not** a tested context claim. No vision, MTP, new quantizations, multi-GPU or native JSON-schema output. The reference source is [Mistral's fork](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia), not a runtime dependency.

See `docs/QUALITY.md` and `docs/BENCHMARKS.md` for evidence and outstanding gates.
