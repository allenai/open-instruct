"""Check an OLMo-core multimodal config against a MaxText trainer checkpoint, by name and shape, without weights.

  check_config.py CONFIG.json MAXTEXT_ITEMS [--out result.json]

Three key sets must agree exactly (no missing / unexpected keys, equal shapes):
  A  the OLMo-core model built from CONFIG on the meta device: named_parameters() of MultimodalLMConfig.build()
  B  what the converter writes: lm.<olmo_core_shapes(get_maxtext_config(model.lm))> + the vision/connector names of
     maxtext_vision_to_olmo_core_params applied to the checkpoint's vision arrays (shapes from their .zarray)
  C  the checkpoint's own params.params.* arrays (.zarray shapes), unscanned with the config's ScanLayout, against
     maxtext_shapes(get_maxtext_config(model.lm)) + the vision arrays
Prints CONFIG-CHECK-OK / CONFIG-CHECK-FAIL.
"""

import json
import os
import sys

import torch
from maxtext.models import olmoe3_vision
from olmo_core.nn.maxtext.checkpoint import unscan_params
from olmo_core.nn.maxtext.config import get_maxtext_config
from olmo_core.nn.maxtext.convert import maxtext_shapes, olmo_core_shapes
from olmo_core.nn.vision import MultimodalLMConfig

PREFIX = "params.params."


class S:
    """A shape stand-in with .T and .shape (the vision map only transposes and renames)."""

    def __init__(self, shape):
        self.shape = tuple(shape)

    @property
    def T(self):
        return S(self.shape[::-1])

    def select(self, axis, i):
        return S(self.shape[:axis] + self.shape[axis + 1 :])


def diff(name, got, want):
    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    bad = [(k, got[k], want[k]) for k in sorted(set(got) & set(want)) if tuple(got[k]) != tuple(want[k])]
    print(f"{name}: {len(got)} vs {len(want)} keys; missing {len(missing)} extra {len(extra)} shape-mismatch {len(bad)}")
    for k in missing[:10]:
        print("  missing", k, want[k])
    for k in extra[:10]:
        print("  extra", k, got[k])
    for b in bad[:10]:
        print("  shape", *b)
    return {"missing": missing, "extra": extra, "shape_mismatch": [list(map(str, b)) for b in bad]}


def main():
    cfg_path, items = sys.argv[1], sys.argv[2]
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    exp = json.load(open(cfg_path))
    mcfg = MultimodalLMConfig.from_dict(exp["model"])
    with torch.device("meta"):
        model = mcfg.build(init_device="meta")
    a = {k: tuple(p.shape) for k, p in model.named_parameters()}
    n_a = sum(p.numel() for p in model.parameters())
    print(f"A model: {len(a)} params, {n_a / 1e9:.3f}B values", flush=True)

    mt_cfg = get_maxtext_config(exp["model"]["lm"])
    n_vit = int(exp["model"]["vision"]["image_num_layers"])
    ck = {}
    for d in sorted(os.listdir(items)):
        if d.startswith(PREFIX):
            z = json.load(open(os.path.join(items, d, ".zarray")))
            assert z["dtype"] == "<f4", (d, z["dtype"])
            ck[d[len(PREFIX) :].replace(".", "/")] = S(z["shape"])
    vis = {k: ck.pop(k) for k in list(ck) if k.startswith("vision_encoder/")}
    vis_oc = olmoe3_vision.maxtext_vision_to_olmo_core_params(vis, num_layers=n_vit)
    assert len(vis_oc) == len(vis), (len(vis_oc), len(vis))
    b = {f"lm.{k}": v for k, v in olmo_core_shapes(mt_cfg).items()}
    b.update({k: v.shape for k, v in vis_oc.items()})
    unscanned = unscan_params(ck, mt_cfg.scan_layout)
    c_got = {k: v.shape for k, v in unscanned.items()}
    res = {
        "A_vs_B": diff("A (model) vs B (converter output)", a, b),
        "C_vs_maxtext_shapes": diff("C (checkpoint, unscanned) vs maxtext_shapes", c_got, maxtext_shapes(mt_cfg)),
        "model_params": len(a),
        "model_values": n_a,
        "checkpoint_arrays": len(ck) + len(vis),
    }
    ok = all(not v["missing"] and not v["extra"] and not v["shape_mismatch"] for k, v in res.items() if k[0] in "AC")
    res["ok"] = ok
    if out:
        json.dump(res, open(out, "w"), indent=1)
    print("CONFIG-CHECK-OK" if ok else "CONFIG-CHECK-FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
