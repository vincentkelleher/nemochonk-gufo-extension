"""Exact per-token weight-read bytes for the pinned NemoChonk Nano checkpoint.

Sums, for one decode step, every weight the forward pass reads:
  - all dense projections + norms of the 40 execution blocks,
  - the 10 routed experts of each of the 28 MoE blocks (weight + scale),
  - the shared expert, router, latent projections of each MoE block,
  - the indexer of each of the 8 sparse-attention blocks,
  - the output head and one embedding row,
  - the qscale companions of every scaled projection actually read.

This is the useful-bytes floor for the bandwidth criterion. Measured DRAM
throughput is higher (activation traffic, cache lines, staging overhead).
"""
import json
import struct
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "Inference/nemochunk/model")
idx = json.loads((root / "consolidated.safetensors.index.json").read_text())
wmap = idx["weight_map"]

meta = {}
for n in range(1, 5):
    p = root / f"consolidated-0000{n}-of-00004.safetensors"
    with p.open("rb") as f:
        ln = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(ln))
    for k, v in h.items():
        if k != "__metadata__":
            meta[k] = (v["dtype"], v["shape"])

PER = {"BF16": 2, "F32": 4, "U8": 1, "F8_E4M3": 1}
def nbytes(name):
    dt, shape = meta[name]
    n = 1
    for d in shape:
        n *= d
    return n * PER[dt]

PAT = json.loads((root / "params.json").read_text())["hybrid_layer_pattern"]
blocks = []
for i, c in enumerate(PAT):
    if c in "M*":
        blocks.append([i, c, None])
    elif blocks and blocks[-1][2] is None:
        blocks[-1][2] = c
assert len(blocks) == 40 and len(PAT) == 72

total = 0
detail = {}
def add(tag, name, mult=1):
    global total
    if name not in meta:
        return False
    b = nbytes(name) * mult
    detail[tag] = detail.get(tag, 0) + b
    total += b
    return True

for mixer, kind, ffn in blocks:
    p = f"layers.{mixer}."
    for n in ("attention.wq", "attention.wk", "attention.wv", "attention.wo",
              "attention.wo_gate", "attention.w_decay", "attention.w_beta",
              "attention.q_conv1d", "attention.k_conv1d", "attention.v_conv1d"):
        add("mixer_projections", p + n + ".weight")
    for n in ("attention_norm", "o_norm", "routed_expert_norm",
              "shortcut_moe_pre_norm"):
        add("norms", p + n + ".weight")
    for n in ("attention_connection.reader.read_logit",
              "attention_connection.writer.write_logit",
              "attention_connection.writer.discount.retention_logit"):
        add("wide_residual", p + n)
    if kind == "*":
        ip = p + "attention.indexer."
        for n in ("wq_b", "wk", "weights_proj", "k_norm", "q_input_norm"):
            add("indexer", ip + n + ".weight")
            add("indexer", ip + n + ".bias")
    if ffn == "E":
        for n in ("gate", "router_biases", "routed_expert_down_proj",
                  "routed_expert_up_proj", "shared_experts.w1",
                  "shared_experts.w2", "shortcut_moe_reader.read_logit",
                  "ffn_connection.reader.read_logit",
                  "ffn_connection.writer.write_logit",
                  "ffn_connection.writer.discount.retention_logit",
                  "ffn_norm"):
            add("moe_dense", p + n + (".weight" if n not in
                ("router_biases", "shortcut_moe_reader.read_logit",
                 "ffn_connection.reader.read_logit",
                 "ffn_connection.writer.write_logit",
                 "ffn_connection.writer.discount.retention_logit") else ""))
        # 10 routed experts, each w1/w2 weight + scale
        for e in range(10):
            for n in ("w1", "w2"):
                add("routed_experts", f"{p}experts.{e}.{n}.weight")
                add("routed_experts", f"{p}experts.{e}.{n}.weight_scale")
    elif ffn == "-":
        fp = f"layers.{mixer + 1}."
        add("dense_ffn", fp + "ffn.ffn.w1.weight")
        add("dense_ffn", fp + "ffn.ffn.w2.weight")

add("head", "output.weight")
add("norms", "norm.weight")
emb_row = nbytes("tok_embeddings.weight") // 262144
detail["embedding_row"] = emb_row
total += emb_row

# qscale companions: every scaled projection read above also reads its scale.
qs = 0
for name in list(meta):
    if name.endswith(".qscale_weight"):
        qs += nbytes(name)
detail["qscale_companions"] = qs
total += qs

GiB = 1024**3
print(json.dumps({k: round(v / GiB, 4) for k, v in sorted(detail.items())}, indent=2))
print("useful bytes/token:", round(total / GiB, 4), "GiB =", total, "bytes")
print("tok/s for 128 GB/s (50% of 256 theoretical):", round(128e9 / total, 2))
print("tok/s ceiling at measured 239.76 GB/s:", round(239.76e9 / total, 2))
print("tok/s at 50% of measured 239.76 (119.88):", round(119.88e9 / total, 2))
