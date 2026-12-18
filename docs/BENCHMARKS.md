# Measurements — experimental AR only

2026-12-17, Linux x86-64 Strix Halo gfx1151. Gufo `616aafff9f1a7f34e5614e7b950dbad840685812`, extension API 0.3.67, native CMake 4.5.1 release preset, GCC 16.2.1, AMD clang 24.0.0git, ROCm packages 10.2. Model revision `9cd610c3f4de49ebdaed5ca745acee74757713d6`. Default staged packed experts, no draft, no GPU batching. The host was not reserved exclusively. These numbers characterize bring-up only, not a speedup or a supported service level.

## Release CLI

`build/release/gufo bench --model "$MODEL" -p 32 -n 16 -r 1 --temperature 0 --seed 41` on the initial AR build before the tool EOS change: pp32 **2.19325 tok/s**; tg16 **2.46788 tok/s**. One run. Model loaded in 40.1664 s. The first forward also pays lazy HIP uploads. The full model must be hashed before creating the runner. Do not compare this small cold workload with warmed longer runs.

## Installed release, HTTP

The run in `http-eos.log`, after the EOS change: private loopback server, 512 context, one session, 134217728-byte RAM cache, disk off, temperature 0, effort low. Startup 29.701 s. Each row is a separate request. TTFT and throughput are from Gufo's request log.

| Request | Prompt / reused | Generated | TTFT ms | Decode tok/s |
|---|---:|---:|---:|---:|
| Arithmetic | 22 / 0 | 44 | 9076.9 | 3.6 |
| Same prompt, SSE | 22 / 22 | 44 | 13.0 | 5.2 |
| Required single tool | 77 / 0 | 38 | 15653.6 | 4.7 |
| Tool result | 98 / 77 | 55 | 4232.2 | 4.7 |

Timing controls, matched reference quality, stress, memory peak qualification, large prompt rates and confidence intervals are outstanding. In particular, do not extrapolate these timings to the card's million-token context. The first implementation executes even prefill token-by-token. Profiling targets are per-expert transfer and kernel launch overhead, repeated host/device synchronization, scalar GDP updates, and long-prefix index scoring. No new fast path should replace the control until matched-token gates pass.

## Served through llama-swap (2026-12-18)

Entry `mistral-5-nano`, hardcoded port 8091, front door :8080. First completion
after a cold load, greedy-ish (temperature 0), effort low:

| Request | Prompt | Generated | Content | Decode |
|---|---:|---:|---|---:|
| "What is 2+2?" | 22 | 32 (cap) | reasoning only, `finish=length` | 5.17 tok/s |
| "…answer with only the number" | not retained | not retained | `"4"`, `finish=stop` | not retained |

The second request had a separate `reasoning_content` field. Neither run
isolates proxy overhead.

## Balanced safetensors control — 2026-12-18

Gufo `616aafff9f1a7f34e5614e7b950dbad840685812`, storage change `b13bf87`,
RelWithDebInfo, gfx1151. The original and balanced layouts matched in name,
dtype, shape and raw bytes for all 60,861 tensors. Active shard bytes per disk:
31,645,227,382 and 31,645,333,696. The host loader, after file-specific
`POSIX_FADV_DONTNEED`, verified the checkpoint in 19.7 s. Whole-device counters
showed 29.61 GiB and 29.47 GiB read; 100 samples of approximately 100 ms had
at least 1 MiB read on each disk. This shows overlap, not a speedup estimate.

With llama-swap stopped, `nemochonk_forward_test MODEL/balanced --trace trace.ids balanced.f32`
matched the original 22-row FP32 trace byte for byte (SHA-256
`208033bbe6e02e0d91f9db4ca32bffca987abac50e54c75607fdeae3f111f222`).
`nemochonk_bwbench MODEL/balanced trace.ids 64 --head` stopped at EOS after
42 steps in 6.35757 s: **6.6063 tok/s**; head-only 174.969 GB/s. The legacy
numerator gives 62.658 GB/s. Counting only the matrices actually projected at
short context (9,290,907,648 bytes/token, including routed scales but not folded
dense scales) gives **61.38 GB/s, 23.98%** of 256 GB/s. This single control run
misses 128 GB/s. It does not qualify performance or independent teacher parity.
