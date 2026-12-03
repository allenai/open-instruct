# Olmo 3.5 Small (A4B) multimodal SFT: MaxText -> OLMo-core export

Exports a TPU (MaxText) multimodal SFT checkpoint of Olmo 3.5 Small + vision (olmo35-small-e256k8-sh2x + SigLIP2 25L +
2x2 attention-pool connector; trainer layout `decoder.layers_0.layer_0..7` + `decoder.scanned_blocks.layer_0..7`
(layers 8-39, 4 cycles on axis 1), `vision_encoder.*`) to the OLMo-core DCP that the vision eval suite
(`scripts/eval/olmo35_mm/run_eval.sh`) takes, and verifies it. First used for ledger H269's C18 hero
(`h269-joint-c18-s0`, save 13121).

Why an OLMo-core DCP: `run_eval.sh` takes an OLMo-core step dir; its export stage turns it into the consolidated
`olmo-core-export` that olmo-eval's `olmo_core_vlm` provider serves (vision suites) and the HF text export (text cells).
The whole-model HF multimodal format (`EXPORT_HF_MM`) is not what the vision suites read.

| file | what |
|---|---|
| `make_oc_config.py` | the OLMo-core config.json: Small's LM (`olmo-core-cx1-small71-config.json`) at the #942 config classes + the Tiny B2e multimodal config's vision tower / connector (connector `output_dim` 1536), EMo `causal_pool` on, eval pool 256 |
| `check_config.py` | names and shapes, no weights: model built from the config (meta) == converter output, and the checkpoint's arrays (unscanned) == `maxtext_shapes` |
| `build_parity_batch.py` | the fixed parity batch: 2 image rows of the hero's stage-2 v1 image mixture (OLMo-core loader) + 2 text rows of its C16 prepacked stream, 8,192 tokens, as an OLMo-core batch and as MaxText's own converted batch |
| `mt_forward_ce.py` | MaxText CPU fp32 CE on that batch (per row, per token) |
| `oc_forward_ce.py` | OLMo-core GPU CE on that batch: `fp32` (reference, model split over GPUs), `bf16` (as `olmo_core_vlm` serves it), `bf16_router_fp32` |
| `compare_ce.py` | MaxText vs OLMo-core CE, overall / image rows / text rows; PARITY-OK within 1e-3 |
| `export_job.sh` | Beaker job body: convert (`../olmo35-mm/fast_maxtext_loader.py` + MaxText's converter, validate) -> `../olmo35-mm/verify_roundtrip.py` (bitwise) -> CE both sides -> `export_multimodal_olmoddp.py --verify` -> `sanity_vlm.py` |
| `launch.sh`, `beaker_export.yaml.tmpl` | launches `export_job.sh` (ai2/holmes, 8 GPUs for the node's RAM; weka mounts) |

The converter and round-trip check are the Tiny pipeline's (`../olmo35-mm/`, H271): they are layout-generic given
the OLMo-core config (`olmo_core.nn.maxtext` mapping, `ScanLayout` from the config, the vision map of MaxText's
`olmoe3_vision.py`). Every weight stays fp32 (MaxText trains fp32 weights), router weights included.

Session (C18): staged params at `/weka/oe-training-default/jasonr/c18mm/items`, CPU venv
`/weka/oe-training-default/jasonr/c18mm/venv-job` (build_venv.sh; self-contained CPython under c18mm/uvpython) (MaxText @8425c22cb = the H269 hero image's code, OLMo-core 7074cf4,
jax 0.12.1 cpu, torch 2.13 cpu), output `/weka/olmo-3p5-post-checkpoints/jasonr/h269-c18-mm/step13121`.
