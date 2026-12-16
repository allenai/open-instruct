"""Export a MaxText `olmoe3` (Olmo 3.5) parameter checkpoint to HF `Olmo3MoeForCausalLM` safetensors.

  export_maxtext_to_hf.py <params dir> <reference HF dir> <out dir> [--kda-decay MODE] [--router-dtype bf16|fp32]

<params dir> is either to_maxtext's layout (…/0/items, tree under params/params) or a Tunix SFT checkpoint's
model_params (leaves wrapped as {"value": …}). <reference HF dir> is an OLMo-core HF export of the same
architecture (e.g. H045's hf_step11768): its tensor names and shapes are the target, and its config.json, modeling
code, tokenizer and chat template are copied. The inverse of convert_olmocore_to_maxtext.py composed with
OLMo-core's olmo3moe HF converter: kernels (in, out) -> torch Linear (out, in); the full-attention query kernel
splits into q_proj | g_proj per head; wi_0 is the gate, wi_1 the up projection. Scanned checkpoints store the first
eight layers under layers_0 and later cycles in scanned_blocks with the scan axis at position 1. Unscanned
checkpoints store one layers_<i> entry per layer. The padded vocabulary is trimmed to the reference's.

--kda-decay: an export must store the value the training forward used. Five tensors per KDA layer can be float32 in
a MaxText forward: the decay weights A_log and dt_bias, and the q/k/v_conv1d weights.

- decay-fp32 (default, the behaviour before this option): A_log and dt_bias are float32 masters; the convolution
  weights are rounded to bfloat16. For a forward with float32 decay weights and bfloat16 convolution weights:
  kda_conv_in_compute_dtype true, without MAXTEXT_FORWARD_BF16_ALL_PARAMS.
- fp32: all five are float32 masters. For a checkpoint whose forward used them in float32: pre_train.train
  (pretraining, midtraining, the Small joint SFT), which leaves small tensors in float32, with
  kda_conv_in_compute_dtype false.
- bf16-grid: every KDA value is rounded to the bfloat16 grid; A_log and dt_bias are stored as float32 holding the rounded
  value, the convolution weights as bfloat16. For a Tunix SFT checkpoint trained with
  MAXTEXT_FORWARD_BF16_ALL_PARAMS=1, whose forward saw every weight rounded to bfloat16.

--router-dtype: use fp32 for a forward that keeps the MoE router gate in float32, including the Small joint SFT.
Use bf16 (the default) for a forward that rounds the gate. All remaining weights are stored as bfloat16.
"""

import argparse
import json
import os
import shutil
import struct

import jax
import numpy as np
import torch
from orbax import checkpoint as ocp
from safetensors.torch import save_file

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("params_dir")
parser.add_argument("reference_hf_dir")
parser.add_argument("out_dir")
parser.add_argument(
    "--kda-decay",
    choices=("decay-fp32", "fp32", "bf16-grid"),
    default="decay-fp32",
    help="which KDA weights keep float32 masters, by what the training forward used: decay-fp32 (default) A_log and "
    "dt_bias; fp32 those and the q/k/v_conv1d weights; bf16-grid none (all rounded to the bfloat16 grid)",
)
parser.add_argument(
    "--router-dtype", choices=("bf16", "fp32"), default="bf16", help="MoE gate precision in the training forward"
)
args = parser.parse_args()
src, ref, out = args.params_dir, args.reference_hf_dir, os.path.abspath(args.out_dir)
if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
    raise ValueError("out must be a new or empty directory; do not mix exports")
CYCLE = 8

ckpt = ocp.PyTreeCheckpointer()
meta = ckpt.metadata(src)
meta = meta.item_metadata.tree if hasattr(meta, "item_metadata") else meta.tree
state = ckpt.restore(src, restore_args=jax.tree.map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), meta))
p = state["params"]["params"] if "params" in state else state
is_wrapped = lambda x: isinstance(x, dict) and set(x) == {"value"}  # noqa: E731
p = jax.tree.map(lambda x: x["value"] if is_wrapped(x) else x, p, is_leaf=is_wrapped)


def drop_rngs(t):  # Tunix also saves the modules' RNG streams (moe_block/rngs/*/{key,count})
    return {k: drop_rngs(v) for k, v in t.items() if k != "rngs"} if isinstance(t, dict) else t


p = drop_rngs(p)

index_path = os.path.join(ref, "model.safetensors.index.json")
if os.path.exists(index_path):
    with open(index_path) as f:
        reference_shards = sorted(set(json.load(f)["weight_map"].values()))
else:
    reference_shards = ["model.safetensors"]
target = {}
for shard in reference_shards:
    with open(os.path.join(ref, shard), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        target.update({k: v["shape"] for k, v in json.loads(f.read(n)).items() if k != "__metadata__"})
with open(os.path.join(ref, "config.json")) as f:
    cfg = json.load(f)
V, L = cfg["vocab_size"], cfg["num_hidden_layers"]
NH, HD = cfg["num_attention_heads"], cfg["head_dim"]
if "layer_0" not in p["decoder"]["layers_0"]:  # unscanned: refuse a checkpoint deeper than the reference
    depth = sum(key.startswith("layers_") for key in p["decoder"])
    assert depth == L, f"checkpoint has {depth} decoder layers, the reference config {L}"


def layer_params(i):
    """Layer i's parameters: layers_<i> when unscanned; when scanned, layers_0 holds the first CYCLE layers and
    scanned_blocks the later cycles, with the scan axis at position 1."""
    decoder = p["decoder"]
    if "layer_0" not in decoder["layers_0"]:
        return decoder[f"layers_{i}"]
    if i < CYCLE:
        return decoder["layers_0"][f"layer_{i}"]
    repeat, layer = divmod(i - CYCLE, CYCLE)
    return jax.tree.map(lambda x: np.take(x, repeat, axis=1), decoder["scanned_blocks"][f"layer_{layer}"])


T = lambda x: np.ascontiguousarray(np.asarray(x).T)  # noqa: E731
hf = {
    "model.embed_tokens.weight": p["token_embedder"]["embedding"][:V],
    "model.embed_norm.weight": p["decoder"]["embedding_norm"]["scale"],
    "model.norm.weight": p["decoder"]["decoder_norm"]["scale"],
    "lm_head.weight": T(p["decoder"]["logits_dense"]["kernel"][:, :V]),
}
for i in range(L):
    lp, b = layer_params(i), f"model.layers.{i}."
    hf[b + "pre_attention_layernorm.weight"] = lp["attn_in_norm"]["scale"]
    hf[b + "post_attention_layernorm.weight"] = lp["attn_out_norm"]["scale"]
    hf[b + "pre_feedforward_layernorm.weight"] = lp["ffn_in_norm"]["scale"]
    hf[b + "post_feedforward_layernorm.weight"] = lp["ffn_out_norm"]["scale"]
    a, m = b + "self_attn.", lp["mixer"]
    if cfg["layer_types"][i] == "full_attention":
        at = m["attention"]
        q = at["query"]["kernel"]  # (D, NH, 2*HD): [query | output gate] per head
        D = q.shape[0]
        hf[a + "q_proj.weight"] = T(q[..., :HD].reshape(D, NH * HD))
        hf[a + "g_proj.weight"] = T(q[..., HD:].reshape(D, NH * HD))
        hf[a + "k_proj.weight"] = T(at["key"]["kernel"].reshape(D, -1))
        hf[a + "v_proj.weight"] = T(at["value"]["kernel"].reshape(D, -1))
        hf[a + "o_proj.weight"] = T(at["out"]["kernel"].reshape(-1, D))
        hf[a + "q_norm.weight"] = at["query_norm"]["scale"]
        hf[a + "k_norm.weight"] = at["key_norm"]["scale"]
        hf[a + "ssmax_scale"] = at["ssmax_scale"]
    else:
        hf[a + "A_log"] = m["A_log"]
        hf[a + "dt_bias"] = m["dt_bias"]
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
            hf[a + hn + ".weight"] = T(m[mn]["kernel"])
        hf[a + "g_proj_2.bias"] = m["g_proj_2"]["bias"]
        for c in "qkv":
            hf[a + f"{c}_conv1d.weight"] = m[f"{c}_conv"][:, None, :]
        hf[a + "o_norm.weight"] = m["o_norm"]["scale"]
    sh = lp["shared_ffn"]
    if "moe_block" in lp:
        mlp = b + "mlp."
        hf[mlp + "shared_expert.gate_proj.weight"] = T(sh["wi_0"]["kernel"])
        hf[mlp + "shared_expert.up_proj.weight"] = T(sh["wi_1"]["kernel"])
        hf[mlp + "shared_expert.down_proj.weight"] = T(sh["wo"]["kernel"])
        hf[mlp + "latent_down_proj.weight"] = T(lp["latent_down"]["kernel"])
        hf[mlp + "latent_up_proj.weight"] = T(lp["latent_up"]["kernel"])
        mb = lp["moe_block"]
        hf[mlp + "router.gate.weight"] = T(mb["gate"]["kernel"])
        for e in range(mb["wi_0"].shape[0]):  # wi_* (E, D_lat, H), wo (E, H, D_lat)
            hf[mlp + f"experts.{e}.gate_proj.weight"] = T(mb["wi_0"][e])
            hf[mlp + f"experts.{e}.up_proj.weight"] = T(mb["wi_1"][e])
            hf[mlp + f"experts.{e}.down_proj.weight"] = T(mb["wo"][e])
    else:  # dense layer: the shared FFN is the whole MLP
        hf[b + "mlp.gate_proj.weight"] = T(sh["wi_0"]["kernel"])
        hf[b + "mlp.up_proj.weight"] = T(sh["wi_1"]["kernel"])
        hf[b + "mlp.down_proj.weight"] = T(sh["wo"]["kernel"])

assert set(hf) == set(target), (sorted(set(target) - set(hf))[:10], sorted(set(hf) - set(target))[:10])
bad = [(k, list(np.shape(v)), target[k]) for k, v in hf.items() if list(np.shape(v)) != target[k]]
assert not bad, bad[:10]
os.makedirs(out, exist_ok=True)
DECAY = (".self_attn.A_log", ".self_attn.dt_bias")
CONVS = tuple(f".self_attn.{c}_conv1d.weight" for c in "qkv")
tensors = {}
for name, value in hf.items():
    tensor = torch.from_numpy(np.ascontiguousarray(np.asarray(value, np.float32)))
    if name.endswith(DECAY):
        # Always a float32 container; bf16-grid stores the value the bfloat16-rounding forward used.
        if args.kda_decay == "bf16-grid":
            tensor = tensor.to(torch.bfloat16).to(torch.float32)
    elif name.endswith(".mlp.router.gate.weight"):
        if args.router_dtype == "bf16":
            tensor = tensor.to(torch.bfloat16)
    elif not (name.endswith(CONVS) and args.kda_decay == "fp32"):
        tensor = tensor.to(torch.bfloat16)
    tensors[name] = tensor
save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
for f in os.listdir(ref):
    # Copy model/tokenizer metadata, never the reference's weights or an index pointing to them.
    if f.endswith((".safetensors", ".bin", ".safetensors.index.json", ".bin.index.json")):
        continue
    if os.path.isfile(os.path.join(ref, f)):
        shutil.copy(os.path.join(ref, f), os.path.join(out, f))
    elif f == "chat_templates":
        shutil.copytree(os.path.join(ref, f), os.path.join(out, f))
print(f"wrote {len(tensors)} tensors to {out} (--kda-decay {args.kda_decay} --router-dtype {args.router_dtype})")
