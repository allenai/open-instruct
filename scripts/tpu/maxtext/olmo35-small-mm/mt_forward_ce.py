"""Token-weighted CE of a MaxText Olmo 3.5 Small multimodal checkpoint on a fixed batch, on CPU (fp32, XLA reference
kernels): the MaxText side of the C18 multimodal export's forward parity check.

  JAX_PLATFORMS=cpu python mt_forward_ce.py ITEMS BATCH.npz OUT.json [CONFIG.yml] [key=value ...]

ITEMS      a staged MaxText trainer `items` dir (zarr v2 `params.params.*`, LM + vision_encoder).
BATCH.npz  maxtext_batch.npz of build_parity_batch.py (meta.json next to it): MaxText's own olmo_core_batch_to_maxtext_batch
           of OLMo-core image rows + text rows.
CONFIG     the training config (default olmo35_small_mm_sft_64k.yml), with the overrides of
           ../olmo35/maxtext_cpu_doc_ce.py (fp32 weights and activations, highest matmul precision, dot-product attention,
           XLA KDA reference, ragged-dot MoE without capacity, EMo at its eval pool = all experts, no fused LM-head CE)
           plus use_multimodal=True with the batch's crop / pooled-patch caps and fp32 image inputs (the batch's bf16
           pixels, exactly).
Each row runs alone (batch 1): CE = sum(loss_weights * (logsumexp(logits) - logit[target])) / sum(loss_weights), with
the batch's own targets / segments / positions (labels are pre-shifted, as in training). Writes per-row loss sums,
image-row / text-row / overall token-weighted CE (OUT.json) and the per-token NLL and logsumexp (OUT_per_token.npz).
"""

import json
import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp
import numpy as np
import tensorstore as ts
from jax.sharding import Mesh

import types

import importlib.abc
import importlib.machinery


# MaxText imports tokamax's GPU/TPU kernels (Triton attention, splash attention) at module load, and released tokamax
# wheels may not ship the modules this MaxText expects. None of them runs here (attention=dot_product, XLA KDA, ragged
# dot on CPU), so any tokamax module that cannot be found is replaced by a placeholder whose attributes are inert.
class _Inert(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (), {"__init__": lambda self, *a, **k: None, "__call__": lambda self, *a, **k: None})


class _TokamaxStubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if not fullname.startswith("tokamax."):
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            try:
                spec = finder.find_spec(fullname, path, target)
            except Exception:  # noqa: BLE001
                spec = None
            if spec is not None:
                return None  # the real module exists
        return importlib.machinery.ModuleSpec(fullname, self, is_package=True)

    def create_module(self, spec):
        print(f"MTCE-STUB {spec.name}", flush=True)
        m = _Inert(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, _TokamaxStubFinder())

from maxtext.configs import pyconfig
from maxtext.layers import quantizations
from maxtext.models import models, olmoe3
from maxtext.utils import maxtext_utils
from maxtext.utils.globals import MAXTEXT_PKG_DIR

jax.config.update("jax_default_matmul_precision", "highest")

items, batch_path, out_path = sys.argv[1:4]
rest = sys.argv[4:]
cfg_file = os.path.join(MAXTEXT_PKG_DIR, "configs", "olmo", "olmo35_small_mm_sft_64k.yml")
if rest and rest[0].endswith(".yml"):
    cfg_file, rest = rest[0], rest[1:]
B = dict(np.load(batch_path))
meta = json.load(open(os.path.join(os.path.dirname(batch_path), "meta.json")))
N, S = B["inputs"].shape
C = B["images"].shape[1]
P = B["pooled_patches_idx"].shape[1]
cfg = pyconfig.initialize(
    [
        "",
        cfg_file,
        "run_name=c18_mm_cpu_ce",
        "enable_checkpointing=False",
        "skip_jax_distributed_system=True",
        "dataset_type=synthetic",
        "use_multimodal=True",
        "ici_data_parallelism=1",
        "ici_fsdp_parallelism=1",
        "ici_expert_parallelism=1",
        "per_device_batch_size=1",
        f"max_target_length={S}",
        f"olmo_max_crops_per_seq={C}",
        f"olmo_max_pooled_patches_per_seq={P}",
        "olmo_vit_cp_shard_crops=False",
        "olmo_vit_remat_blocks=False",
        "olmo_vit_balance_crops=False",
        "dtype=float32",
        "dtype_mm=float32",
        "weight_dtype=float32",
        "matmul_precision=highest",
        "float32_qk_product=True",
        "float32_logits=True",
        "logits_dot_in_fp32=True",
        "attention=dot_product",
        "megablox=False",
        "sparse_matmul=True",
        "moe_fused_swiglu_gmm=False",
        "moe_lean_routing=False",
        "capacity_factor=-1",
        "ragged_buffer_factor=-1.0",
        "log_required_ragged_buffer_factor=False",
        "log_moe_dropped_tokens=False",
        "use_tokamax_kda=False",
        "kda_pallas_fused=False",
        "kda_flat_head_layout=False",
        "kda_fused_input_proj=False",
        "kda_conv_in_compute_dtype=False",
        "fused_lm_head_ce=False",
        "num_vocab_tiling=1",
        "remat_policy=full",
        "olmoe3_per_layer_remat=False",
        "decoder_layer_input=device",
        *rest,
    ]
)
mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
model = models.transformer_as_linen(cfg, mesh, quant=quantizations.configure_quantization(cfg))
tok1 = jnp.zeros((1, S), jnp.int32)
img1 = jnp.zeros((1,) + B["images"].shape[1:], jnp.float32)
pp1 = jnp.full((1,) + B["pooled_patches_idx"].shape[1:], -1, jnp.int32)
abstract = jax.eval_shape(
    lambda r: model.init({"params": r, "dropout": r}, tok1, tok1, decoder_segment_ids=tok1 + 1,
                         encoder_images=img1, encoder_image_masks=pp1, enable_dropout=False),
    jax.random.PRNGKey(0),
)["params"]

# MTCE_SMOKE=1 with base_num_decoder_layers=16: a shortened model (first 16 layers) to test the script on a small box.
SMOKE = os.environ.get("MTCE_SMOKE") == "1"
ctx = ts.Context({"data_copy_concurrency": {"limit": 48}, "file_io_concurrency": {"limit": 48}})
t0 = time.time()
n_loaded = 0


def fill(path, leaf):
    global n_loaded
    keys = [getattr(p, "key", getattr(p, "name", None)) for p in path]
    if keys and keys[-1] == "value":  # the NNX variable wrapper
        keys = keys[:-1]
    name = "params.params." + ".".join(str(k) for k in keys)
    arr = ts.open({"driver": "zarr", "kvstore": {"driver": "file", "path": os.path.join(items, name)}}, context=ctx).result()
    if SMOKE and "scanned_blocks" in name and arr.shape[1] != leaf.shape[1]:
        arr = arr[:, : leaf.shape[1]]  # smoke test only: the first scan cycles of a shortened stack
    a = np.asarray(arr.read().result(), dtype=np.float32)
    assert a.shape == tuple(leaf.shape), (name, a.shape, leaf.shape)
    n_loaded += 1
    return jnp.asarray(a)


params = jax.tree_util.tree_map_with_path(fill, abstract)
n_files = len([d for d in os.listdir(items) if d.startswith("params.params.")])
print(f"MTCE-LOADED {n_loaded} arrays of {n_files} in {time.time() - t0:.0f}s", flush=True)
assert n_loaded == n_files, (n_loaded, n_files)


@jax.jit
def row_loss(p, toks, pos, seg, img, pp, tgt, w):
    logits = model.apply({"params": p}, toks, pos, decoder_segment_ids=seg, encoder_images=img,
                         encoder_image_masks=pp, enable_dropout=False).astype(jnp.float32)
    lse = jax.nn.logsumexp(logits, axis=-1)
    picked = jnp.take_along_axis(logits, tgt[..., None], axis=-1)[..., 0]
    nll = (lse - picked) * w
    return jnp.sum(nll, axis=-1), nll, lse


res = []
per_tok = {}
n_img = int(meta["image_rows"])
with olmoe3.emo_eval_pools():
    for i in range(N):
        t1 = time.time()
        sl = slice(i, i + 1)
        is_img = bool((B["pooled_patches_idx"][i] >= 0).any())
        ls, nll, lse = row_loss(params, jnp.asarray(B["inputs"][sl]), jnp.asarray(B["inputs_position"][sl]),
                                jnp.asarray(B["inputs_segmentation"][sl]),
                                jnp.asarray(B["images"][sl] if is_img else np.zeros_like(B["images"][sl])),
                                jnp.asarray(B["pooled_patches_idx"][sl]), jnp.asarray(B["targets"][sl]),
                                jnp.asarray(B["loss_weights"][sl]))
        ls = float(ls[0]); wt = float(B["loss_weights"][i].sum())
        per_tok[f"nll_{i}"] = np.asarray(nll[0]); per_tok[f"lse_{i}"] = np.asarray(lse[0])
        res.append({"row": i, "kind": "image" if i < n_img else "text", "has_images": is_img,
                    "loss_sum": ls, "weight": wt, "ce": ls / max(wt, 1e-9)})
        print(f"MTCE row={i} kind={res[-1]['kind']} weight={wt:.2f} ce={ls / max(wt, 1e-9):.6f} ({time.time() - t1:.0f}s)", flush=True)


def agg(rs):
    w = sum(r["weight"] for r in rs)
    return {"ce": sum(r["loss_sum"] for r in rs) / w, "weight": w, "rows": len(rs)}


out = {"rows": res, "all": agg(res), "image_rows": agg([r for r in res if r["kind"] == "image"]),
       "text_rows": agg([r for r in res if r["kind"] == "text"]), "items": items, "batch": batch_path}
json.dump(out, open(out_path, "w"), indent=1)
np.savez(out_path.replace(".json", "_per_token.npz"), **per_tok)
print(f"MTCE-TOTAL all={out['all']['ce']:.6f} image={out['image_rows']['ce']:.6f} text={out['text_rows']['ce']:.6f}", flush=True)
