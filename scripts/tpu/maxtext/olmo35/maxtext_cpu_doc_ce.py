"""Per-document CE of a MaxText Olmo 3.5 checkpoint on CPU (fp32, XLA reference kernels), for HF export parity (G4).

  JAX_PLATFORMS=cpu python maxtext_cpu_doc_ce.py ITEMS DOCS.npz OUT.json [CONFIG.yml] [key=value ...]

ITEMS     a staged MaxText trainer `items` dir (zarr v2 `params.params.*`, as export_maxtext_mm_lm_to_hf.py reads).
DOCS.npz  from hf_doc_ce.py --make-docs: `tokens` (N, S) int32 (each row one document from its start, padded with 0),
          `lens` (N,), `weights` (N, S) float32 (the label mask of each target, aligned so position t predicts t+1).
CONFIG    the training config (default src/maxtext/configs/olmo/olmo35_small_mm_sft_64k.yml of a MaxText checkout on
          PYTHONPATH / installed `maxtext`), loaded with the overrides below: language model only, fp32 weights and
          activations, highest matmul precision, dot-product attention, the XLA KDA reference (no Pallas), ragged-dot
          MoE without capacity, EMo at its eval pool (all experts), no fused LM-head CE. Each document is its own
          segment (id 1, padding 0), positions from 0, so nothing crosses a document boundary.
Writes {"docs": [{"loss_sum", "weight", "ce"}...], "ce": token-weighted mean} and prints MTCE lines.
"""

import json
import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import importlib.abc
import importlib.machinery
import types

import jax
import jax.numpy as jnp
import numpy as np
import tensorstore as ts
from jax.sharding import Mesh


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

from maxtext.configs import pyconfig  # noqa: E402  (stubs installed before import)
from maxtext.layers import quantizations  # noqa: E402  (stubs installed before import)
from maxtext.models import models, olmoe3  # noqa: E402  (stubs installed before import)
from maxtext.utils import maxtext_utils  # noqa: E402  (stubs installed before import)
from maxtext.utils.globals import MAXTEXT_PKG_DIR  # noqa: E402  (stubs installed before import)

jax.config.update("jax_default_matmul_precision", "highest")

items, docs_path, out_path = sys.argv[1:4]
rest = sys.argv[4:]
cfg_file = os.path.join(MAXTEXT_PKG_DIR, "configs", "olmo", "olmo35_small_mm_sft_64k.yml")
if rest and rest[0].endswith(".yml"):
    cfg_file, rest = rest[0], rest[1:]
d = np.load(docs_path)
tokens, lens, weights = d["tokens"], d["lens"], d["weights"]
N, S = tokens.shape
cfg = pyconfig.initialize(
    [
        "",
        cfg_file,
        "run_name=g4_cpu_ce",
        "enable_checkpointing=False",
        "skip_jax_distributed_system=True",
        "dataset_type=synthetic",
        "use_multimodal=False",
        "ici_data_parallelism=1",
        "ici_fsdp_parallelism=1",
        "ici_expert_parallelism=1",
        "per_device_batch_size=1",
        f"max_target_length={S}",
        "dtype=float32",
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
abstract = jax.eval_shape(
    lambda r: model.init({"params": r, "dropout": r}, tok1, tok1, decoder_segment_ids=tok1 + 1, enable_dropout=False),
    jax.random.PRNGKey(0),
)["params"]

ctx = ts.Context({"data_copy_concurrency": {"limit": 48}, "file_io_concurrency": {"limit": 48}})
t0 = time.time()
n_loaded = 0


def fill(path, leaf):
    global n_loaded
    keys = [getattr(p, "key", getattr(p, "name", None)) for p in path]
    if keys and keys[-1] == "value":  # the NNX variable wrapper (a module can be named "value" too)
        keys = keys[:-1]
    name = "params.params." + ".".join(str(k) for k in keys)
    arr = ts.open(
        {"driver": "zarr", "kvstore": {"driver": "file", "path": os.path.join(items, name)}}, context=ctx
    ).result()
    a = np.asarray(arr.read().result(), dtype=np.float32)
    assert a.shape == tuple(leaf.shape), (name, a.shape, leaf.shape)
    n_loaded += 1
    return jnp.asarray(a)


params = jax.tree_util.tree_map_with_path(fill, abstract)
print(f"MTCE-LOADED {n_loaded} arrays in {time.time() - t0:.0f}s", flush=True)


@jax.jit
def doc_loss(p, toks, seg, pos, w):
    logits = model.apply({"params": p}, toks, pos, decoder_segment_ids=seg, enable_dropout=False)
    logits = logits[:, :-1].astype(jnp.float32)
    tgt = toks[:, 1:]
    lse = jax.nn.logsumexp(logits, axis=-1)
    picked = jnp.take_along_axis(logits, tgt[..., None], axis=-1)[..., 0]
    return jnp.sum((lse - picked) * w[:, :-1], axis=-1)


res = []
with olmoe3.emo_eval_pools():
    for i in range(N):
        t1 = time.time()
        L = int(lens[i])
        seg = (np.arange(S) < L).astype(np.int32)[None]
        pos = (np.arange(S) * seg[0]).astype(np.int32)[None]
        w = weights[i : i + 1].astype(np.float32) * seg  # label mask of each token (padding 0)
        w_at = np.concatenate([w[:, 1:], np.zeros((1, 1), np.float32)], 1)  # position t carries target t+1's weight
        ls = float(
            doc_loss(params, jnp.asarray(tokens[i : i + 1]), jnp.asarray(seg), jnp.asarray(pos), jnp.asarray(w_at))[0]
        )
        wt = float(w[0, 1:L].sum())
        res.append({"doc": i, "len": L, "loss_sum": ls, "weight": wt, "ce": ls / max(wt, 1.0)})
        print(f"MTCE doc={i} len={L} weight={wt:.0f} ce={ls / max(wt, 1.0):.6f} ({time.time() - t1:.0f}s)", flush=True)
tot = sum(r["loss_sum"] for r in res) / sum(r["weight"] for r in res)
with open(out_path, "w") as f:
    json.dump({"docs": res, "ce": tot, "items": items}, f, indent=1)
print(f"MTCE-TOTAL ce={tot:.6f} docs={N} weight={sum(r['weight'] for r in res):.0f}", flush=True)
