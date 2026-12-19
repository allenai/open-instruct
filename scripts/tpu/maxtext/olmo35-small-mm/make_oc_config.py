"""Build the OLMo-core experiment config.json for Olmo 3.5 Small (A4B) + vision (SigLIP2 25L + 2x2 attention pool +
SwiGLU connector), the model of the TPU multimodal SFT runs (ledger H269 / #1608), for MaxText -> OLMo-core exports.

  make_oc_config.py SMALL_TEXT_CONFIG TINY_MM_CONFIG OUT.json [--source NOTE] [--bidirectional-image-attention]

SMALL_TEXT_CONFIG  OLMo-core config of the Small text model (7:1 KDA:attention), the one the text team's Small exports
                   use: gs://ai2-olmo-dev/olmo-3p5-maxtext/configs/olmo-core-cx1-small71-config.json
TINY_MM_CONFIG     an OLMo-core multimodal config at the multimodal SFT code (#942): the Tiny B2e base
                   gs://ai2-olmo-dev/post-training/checkpoints/olmo35-mm-b2e-emocausal-step22240-thinkseed/
                   olmo_core_config.json. Its vision tower, connector and top-level MultimodalLMConfig fields are taken
                   as is (the Small hero's MaxText config has the same: SigLIP2-so400m/14-378 cut to 25 blocks,
                   feature layers [24, 18], 2x2 attention_meanq pooling, MLP 9728, <im_patch> 100280) except the
                   connector's output_dim, which becomes Small's d_model (1536).
model.lm is Small's text model with the fields the #942 config classes added since filled in from the Tiny config's
LM at the matching place (block_overrides of Small's attention layers 23/31/39 from Tiny's 15), and
  - KDA use_cute_kernel (older OLMo-core) dropped: #942's KimiDeltaAttentionConfig does not know it;
  - EMo causal_pool=true (the MaxText run trained with emo_causal_pool=true); the eval pool stays 256 = all experts.
--bidirectional-image-attention sets model.bidirectional_image_attention: true, for a run trained with MaxText's
olmo_bidirectional_image_attention=true (H308). Without it the key is left out, as before. The flag needs OLMo-core
jasonr/olmo35-bidir-eval (8a1e205b8 or later) to load; olmo-eval's olmo_core_vlm provider (jasonr/olmo35-bidir-eval)
reads it from this config, so evals of such a run see the attention it was trained with.
The non-model sections (dataset, trainer, ...) are the Tiny config's: the exporters and olmo_core_vlm read only
`model` (and the dataset's tokenizer); train_module/recipe are kept so the file parses as the Tiny one does.
"""

import argparse
import copy
import json

SKIP_FROM_SMALL = {"use_cute_kernel"}


def fill(small, tiny):
    """Small's values; keys only Tiny has (newer fields) added from Tiny; Small-only unknown keys dropped."""
    if not isinstance(small, dict) or not isinstance(tiny, dict):
        return copy.deepcopy(small)
    out = {}
    for k, v in small.items():
        if k in SKIP_FROM_SMALL:
            continue
        out[k] = fill(v, tiny[k]) if k in tiny else copy.deepcopy(v)
    for k, v in tiny.items():
        if k not in out and k not in SKIP_FROM_SMALL and k != "block_overrides":
            out[k] = copy.deepcopy(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("small")
    ap.add_argument("tiny_mm")
    ap.add_argument("out")
    ap.add_argument("--source", default="")
    ap.add_argument("--bidirectional-image-attention", action="store_true",
                    help="the run trained with olmo_bidirectional_image_attention=true (H308)")
    a = ap.parse_args()
    small = json.load(open(a.small))["model"]
    tiny_exp = json.load(open(a.tiny_mm))
    tiny = tiny_exp["model"]["lm"]
    assert small["_CLASS_"] == tiny["_CLASS_"], (small["_CLASS_"], tiny["_CLASS_"])

    lm = fill({k: v for k, v in small.items() if k != "block_overrides"}, tiny)
    lm["block_overrides"] = {}
    for n, ov in small["block_overrides"].items():
        # Tiny's analog: layer 0 (dense KDA) -> 0, attention layers -> Tiny's first attention override (7)
        t_ov = tiny["block_overrides"]["0" if n == "0" else "7"]
        lm["block_overrides"][n] = fill(ov, t_ov)
    for blk in [lm["block"], *[o for n, o in lm["block_overrides"].items() if "routed_experts_router" in o]]:
        blk["routed_experts_router"]["emo"]["causal_pool"] = True
        assert blk["routed_experts_router"]["emo"]["eval_document_expert_pool"] == 256

    exp = copy.deepcopy(tiny_exp)
    exp["model"]["lm"] = lm
    exp["model"]["connector"]["output_dim"] = lm["d_model"]
    if a.bidirectional_image_attention:
        exp["model"]["bidirectional_image_attention"] = True
    exp["run_name"] = "olmo35-small-mm-tpu-export"
    exp["tpu_export_note"] = (
        "model.lm = Small (olmo-core-cx1-small71) at the #942 config classes; vision/connector = the Tiny B2e mm "
        "config's with connector.output_dim = 1536; everything outside `model` is the Tiny config's and does not "
        "describe the TPU run. " + a.source
    )
    json.dump(exp, open(a.out, "w"), indent=2)
    print(f"wrote {a.out}: d_model={lm['d_model']} n_layers={lm['n_layers']} overrides={sorted(lm['block_overrides'], key=int)} "
          f"bidirectional_image_attention={a.bidirectional_image_attention}")


if __name__ == "__main__":
    main()
