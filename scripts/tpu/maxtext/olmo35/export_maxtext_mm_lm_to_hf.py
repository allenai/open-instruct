"""Export the language model of a MaxText Olmo 3.5 (multimodal or text) training checkpoint to HF `Olmo3MoeForCausalLM`.

  export_maxtext_mm_lm_to_hf.py ITEMS REF TOKENIZER OUT [--ref-header HEADER.json]

ITEMS      a MaxText trainer checkpoint's `items` dir, staged to local disk (zarr v2, non-OCDBT; every
           `params.params.*` array in full, e.g. by `scripts/tpu/maxtext/olmo35-mm/stage_items.sh`, or a plain
           `gcloud storage cp` of the `params.params.*` entries). The optimizer state is not read.
REF        an existing HF export of the same architecture (e.g. H263's
           /weka/olmo-3p5-post-checkpoints/abhishekr/h263/c16-agent5/hf_step16152). Its tensor names, shard
           assignment (model.safetensors.index.json), config.json, generation_config.json and remote modeling code are
           the target; its safetensors headers give the shapes (or --ref-header, a {name: [dtype, shape, shard]} JSON
           of them, when the shards are not readable from here).
TOKENIZER  the registered tokenizer dir (tokenizer.json, tokenizer_config.json, chat_template.jinja), copied as is.
OUT        a new directory (refused if it exists and is not empty).

Layout handled (the pre_train trainer layout of `olmo35-small-e256k8-sh2x` with `scan_layers=true`): params under
`params.params.*`; decoder layers 0-7 unrolled under `decoder.layers_0.layer_{0..7}`, layers 8.. under
`decoder.scanned_blocks.layer_{k}` with the scan (repeat) axis at position 1: layer 8 + 8 r + k = scanned_blocks.layer_k
index r. `vision_encoder.*` (ViT + connector) is dropped: this is the text export. The padded vocabulary (100352) is
trimmed to the reference's `vocab_size`; the LM head is untied. Weights are written in bf16 (as the reference), in the
reference's shards, with model.safetensors.sha256. The per-tensor mapping is `export_maxtext_to_hf.py`'s (verified on
Tiny); this script only changes the reader (tensorstore on zarr v2, no Orbax restore of a trainer checkpoint), the
scan depth (any number of cycles) and the output sharding.

EMo: the export has no EMo router block. It is exact only when the eval expert pool is all experts (H273's runs use
eval pool 256 of 256).
"""

import argparse
import concurrent.futures as cf
import ctypes
import hashlib
import json
import os
import shutil
import struct
import sys
import time

import numpy as np
import tensorstore as ts
import torch
from safetensors.torch import save_file

# Large numpy passes over ~290 GB crawl in the kernel with transparent huge pages on a shared box (H251's note);
# disable THP for this process only.
ctypes.CDLL(None, use_errno=True).prctl(41, 1, 0, 0, 0)

PREFIX = "params.params."
CYCLE = 8
EOS = [100265, 100257]

ap = argparse.ArgumentParser()
ap.add_argument("items")
ap.add_argument("ref")
ap.add_argument("tokenizer")
ap.add_argument("out")
ap.add_argument("--ref-header", default=None)
ap.add_argument("--workers", type=int, default=48)
args = ap.parse_args()
out = os.path.abspath(args.out)
if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
    sys.exit(f"{out} exists and is not empty; never overwrite an export")

# ---- reference: names, shapes, shards, config
with open(os.path.join(args.ref, "model.safetensors.index.json")) as f:
    ref_index = json.load(f)
weight_map = ref_index["weight_map"]
if args.ref_header:
    with open(args.ref_header) as f:
        target = {k: list(v[1]) for k, v in json.load(f).items()}
else:
    target = {}
    for shard in sorted(set(weight_map.values())):
        with open(os.path.join(args.ref, shard), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            target.update({k: v["shape"] for k, v in json.loads(f.read(n)).items() if k != "__metadata__"})
assert set(target) == set(weight_map), "reference header and index disagree"
with open(os.path.join(args.ref, "config.json")) as f:
    cfg = json.load(f)
V, L, NH, HD = cfg["vocab_size"], cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["head_dim"]

# ---- read every LM array (fp32) with tensorstore
names = sorted(
    d
    for d in os.listdir(args.items)
    if d.startswith(PREFIX)
    and not d.startswith(PREFIX + "vision_encoder.")
    and os.path.isdir(os.path.join(args.items, d))
)
assert names and all(os.path.exists(os.path.join(args.items, d, ".zarray")) for d in names), "no zarr v2 params"
n_vision = sum(1 for d in os.listdir(args.items) if d.startswith(PREFIX + "vision_encoder."))
ctx = ts.Context({"data_copy_concurrency": {"limit": args.workers}, "file_io_concurrency": {"limit": args.workers}})


def _open(name):
    return ts.open(
        {"driver": "zarr", "kvstore": {"driver": "file", "path": os.path.join(args.items, PREFIX + name)}}, context=ctx
    ).result()


def _read(item):
    name, r = item
    arr = _open(name)
    a = arr[:, r] if r is not None else arr  # a scanned leaf: read only cycle r (scan axis at position 1)
    a = np.ascontiguousarray(a.read().result(), dtype=np.float32)
    assert np.isfinite(a).all(), f"non-finite values in {name}[{r}]"
    return name, a


keys = [d[len(PREFIX) :] for d in names]
shapes = {k: tuple(_open(k).shape) for k in keys}
print(
    f"EXPORT-ARRAYS {len(keys)} LM arrays ({sum(int(np.prod(v)) for v in shapes.values()) / 1e9:.3f}B elements), "
    f"dropped {n_vision} vision_encoder arrays",
    flush=True,
)
pool = cf.ThreadPoolExecutor(args.workers)
n_scanned = None


def load(items):
    """Read [(name, cycle or None)] in parallel, lazily (peak memory is one layer of fp32)."""
    return dict(pool.map(_read, items))


def layer(i):
    """Layer i's parameters as {dotted name: array}; scanned leaves carry the scan axis at position 1."""
    global n_scanned
    if i < CYCLE:
        p = f"decoder.layers_0.layer_{i}."
        return {k[len(p) :]: v for k, v in load([(k, None) for k in keys if k.startswith(p)]).items()}
    r, c = divmod(i - CYCLE, CYCLE)
    p = f"decoder.scanned_blocks.layer_{c}."
    ks = [k for k in keys if k.startswith(p)]
    depth = {shapes[k][1] for k in ks}
    assert len(depth) == 1 and all(len(shapes[k]) >= 2 for k in ks), depth
    n_scanned = depth.pop()
    assert r < n_scanned, (i, n_scanned)
    return {k[len(p) :]: v for k, v in load([(k, r) for k in ks]).items()}


t0 = time.time()


def T(x):
    return np.ascontiguousarray(np.asarray(x).T)


top = load(
    [
        (k, None)
        for k in (
            "token_embedder.embedding",
            "decoder.logits_dense.kernel",
            "decoder.embedding_norm.scale",
            "decoder.decoder_norm.scale",
        )
    ]
)
emb = top["token_embedder.embedding"]
head = top["decoder.logits_dense.kernel"]
assert emb.shape[0] >= V and head.shape[1] >= V, (emb.shape, head.shape)


class _BF16(dict):
    """Each mapped tensor is cast to bf16 as it is stored, so the fp32 copies never pile up (peak ~1.5x the fp32 model)."""

    def __setitem__(self, k, v):
        super().__setitem__(k, torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)).to(torch.bfloat16))


hf = _BF16()
hf.update = None  # every entry goes through __setitem__
for _k, _v in {
    "model.embed_tokens.weight": emb[:V],
    "model.embed_norm.weight": top["decoder.embedding_norm.scale"],
    "model.norm.weight": top["decoder.decoder_norm.scale"],
    "lm_head.weight": T(head[:, :V]),
}.items():
    hf[_k] = _v
used = {
    "token_embedder.embedding",
    "decoder.logits_dense.kernel",
    "decoder.embedding_norm.scale",
    "decoder.decoder_norm.scale",
}
for i in range(L):
    lp, b = layer(i), f"model.layers.{i}."
    hf[b + "pre_attention_layernorm.weight"] = lp["attn_in_norm.scale"]
    hf[b + "post_attention_layernorm.weight"] = lp["attn_out_norm.scale"]
    hf[b + "pre_feedforward_layernorm.weight"] = lp["ffn_in_norm.scale"]
    hf[b + "post_feedforward_layernorm.weight"] = lp["ffn_out_norm.scale"]
    a = b + "self_attn."
    if cfg["layer_types"][i] == "full_attention":
        q = lp["mixer.attention.query.kernel"]  # (D, NH, 2*HD): [query | output gate] per head
        D = q.shape[0]
        hf[a + "q_proj.weight"] = T(q[..., :HD].reshape(D, NH * HD))
        hf[a + "g_proj.weight"] = T(q[..., HD:].reshape(D, NH * HD))
        hf[a + "k_proj.weight"] = T(lp["mixer.attention.key.kernel"].reshape(D, -1))
        hf[a + "v_proj.weight"] = T(lp["mixer.attention.value.kernel"].reshape(D, -1))
        hf[a + "o_proj.weight"] = T(lp["mixer.attention.out.kernel"].reshape(-1, D))
        hf[a + "q_norm.weight"] = lp["mixer.attention.query_norm.scale"]
        hf[a + "k_norm.weight"] = lp["mixer.attention.key_norm.scale"]
        hf[a + "ssmax_scale"] = lp["mixer.attention.ssmax_scale"]
    else:
        hf[a + "A_log"] = lp["mixer.A_log"]
        hf[a + "dt_bias"] = lp["mixer.dt_bias"]
        for hn, mn in [
            ("q_proj", "w_q"),
            ("k_proj", "w_k"),
            ("v_proj", "w_v"),
            ("f_proj_1", "f_proj_1"),
            ("f_proj_2", "f_proj_2"),
            ("beta_proj", "w_b"),
            ("g_proj_1", "g_proj_1"),
            ("g_proj_2", "g_proj_2"),
            ("o_proj", "w_out"),
        ]:
            hf[a + hn + ".weight"] = T(lp[f"mixer.{mn}.kernel"])
        hf[a + "g_proj_2.bias"] = lp["mixer.g_proj_2.bias"]
        for c in "qkv":
            hf[a + f"{c}_conv1d.weight"] = lp[f"mixer.{c}_conv"][:, None, :]
        hf[a + "o_norm.weight"] = lp["mixer.o_norm.scale"]
    if "moe_block.wi_0" in lp:
        mlp = b + "mlp."
        hf[mlp + "shared_expert.gate_proj.weight"] = T(lp["shared_ffn.wi_0.kernel"])
        hf[mlp + "shared_expert.up_proj.weight"] = T(lp["shared_ffn.wi_1.kernel"])
        hf[mlp + "shared_expert.down_proj.weight"] = T(lp["shared_ffn.wo.kernel"])
        hf[mlp + "latent_down_proj.weight"] = T(lp["latent_down.kernel"])
        hf[mlp + "latent_up_proj.weight"] = T(lp["latent_up.kernel"])
        hf[mlp + "router.gate.weight"] = T(lp["moe_block.gate.kernel"])
        wi0, wi1, wo = lp["moe_block.wi_0"], lp["moe_block.wi_1"], lp["moe_block.wo"]  # (E, D_lat, H), (E, H, D_lat)
        for e in range(wi0.shape[0]):
            hf[mlp + f"experts.{e}.gate_proj.weight"] = T(wi0[e])
            hf[mlp + f"experts.{e}.up_proj.weight"] = T(wi1[e])
            hf[mlp + f"experts.{e}.down_proj.weight"] = T(wo[e])
    else:  # the dense layer: the shared FFN is the whole MLP
        hf[b + "mlp.gate_proj.weight"] = T(lp["shared_ffn.wi_0.kernel"])
        hf[b + "mlp.up_proj.weight"] = T(lp["shared_ffn.wi_1.kernel"])
        hf[b + "mlp.down_proj.weight"] = T(lp["shared_ffn.wo.kernel"])

del top, emb, head
assert n_scanned is None or CYCLE + CYCLE * n_scanned == L, (n_scanned, L)
missing, extra = sorted(set(target) - set(hf)), sorted(set(hf) - set(target))
assert not missing and not extra, (missing[:10], extra[:10])
bad = [(k, list(v.shape), target[k]) for k, v in hf.items() if list(v.shape) != list(target[k])]
assert not bad, bad[:10]
n_params = sum(int(np.prod(target[k])) for k in target)
print(
    f"EXPORT-MAPPED ({time.time() - t0:.0f}s) {len(hf)} tensors, {n_params:,} parameters, scanned cycles {n_scanned}",
    flush=True,
)

# ---- write the reference's shards (bf16), its index, and the metadata files
os.makedirs(out, exist_ok=True)
shards = {}
for k, s in weight_map.items():
    shards.setdefault(s, []).append(k)
total = 0
sums = []
for s in sorted(shards):
    tensors = {k: hf[k] for k in sorted(shards[s])}
    total += sum(t.numel() * t.element_size() for t in tensors.values())
    save_file(tensors, os.path.join(out, s), metadata={"format": "pt"})
    del tensors
    h = hashlib.sha256()
    with open(os.path.join(out, s), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    sums.append(f"{h.hexdigest()}  {s}")
    print(f"EXPORT-SHARD {s} {len(shards[s])} tensors", flush=True)
with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
    json.dump({"metadata": {"total_parameters": n_params, "total_size": total}, "weight_map": weight_map}, f, indent=2)
with open(os.path.join(out, "model.safetensors.sha256"), "w") as f:
    f.write("\n".join(sums) + "\n")
for name in (
    "config.json",
    "generation_config.json",
    "configuration_olmo3moe.py",
    "modeling_olmo3moe.py",
    "moe_numerics.py",
):
    shutil.copy(os.path.join(args.ref, name), os.path.join(out, name))
for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
    shutil.copy(os.path.join(args.tokenizer, name), os.path.join(out, name))
with open(os.path.join(out, "generation_config.json")) as f:
    assert json.load(f)["eos_token_id"] == EOS, "generation_config eos_token_id must be [100265, 100257]"
with open(os.path.join(out, "EXPORT_SOURCE.json"), "w") as f:
    json.dump(
        {
            "items": os.path.abspath(args.items),
            "reference": args.ref,
            "tokenizer": args.tokenizer,
            "script": "open-instruct scripts/tpu/maxtext/olmo35/export_maxtext_mm_lm_to_hf.py",
            "dropped_vision_arrays": n_vision,
            "scanned_cycles": n_scanned,
            "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        f,
        indent=1,
    )
print(f"EXPORT-OK {out} {total} bytes", flush=True)
