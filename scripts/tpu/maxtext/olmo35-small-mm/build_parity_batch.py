"""Build the fixed multimodal parity batch for MaxText <-> OLMo-core forward checks of the Small (A4B) mm SFT.

  build_parity_batch.py OUT_DIR [--image-config CFG.json] [--text-npz-dir DIR] [--seq-len 8192] [--image-rows 2]
                        [--text-rows 2:2,7:2] [--max-crops 64] [--v8]

Writes OUT_DIR/
  olmo_core_batch.pt   {"image": the OLMo-core MultimodalCollator batch of the image rows (exactly as the image loader
                        yields it, compact bf16 images), "text": [1-row OLMo-core batches of the text rows],
                        "padding_input_token_id": int, "meta": {...}}
  maxtext_batch.npz    the same rows (image rows first, then text rows) through MaxText's own
                        olmo_core_batch_to_maxtext_batch, at max_target_length=SEQ_LEN, olmo_max_crops_per_seq=MAX_CROPS,
                        olmo_max_pooled_patches_per_seq=SEQ_LEN (the MaxText forward must use these caps)
  meta.json
Image rows: the H269 hero's image-only stage-2 v1 mixture (MaxText configs/olmo/olmo_mm/
  olmo35_small_mmsft_images_s2v1_1p55b.json, data on /weka/oe-training-default) through OLMo-core's MixtureDataLoader,
  first batch, with sequence_length / pack_max_crops shrunk to SEQ_LEN / MAX_CROPS (CPU-sized) and no workers.
Text rows: whole documents from the start of rows of the C16 prepacked text stream the hero trained (step00001.npz
  of gs://ai2-olmo-dev/post-training/data/c16-small-tpu-1501/prepacked/control/steps), "row:n_docs", as a 1-row OLMo-core
  batch (prepacked_row_to_olmo_core_batch) padded to SEQ_LEN. The H270 replay-EOS mask is not applied (both sides
  see the same labels).
"""

import argparse
import json
import os

import numpy as np
import torch
from maxtext.input_pipeline import olmo_mm_data_processing as mm

HERE_CFG = "configs/olmo/olmo_mm/olmo35_small_mmsft_images_s2v1_1p55b.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--image-config", default=None)
    ap.add_argument("--text-npz-dir", required=True)
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--image-rows", type=int, default=2)
    ap.add_argument("--text-rows", default="2:2,7:2")
    ap.add_argument("--max-crops", type=int, default=64)
    ap.add_argument(
        "--v8",
        action="store_true",
        help="pass include_bidir_image_attention=True so maxtext_batch.npz carries image_span_ids and ssmax_positions",
    )
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    from maxtext.utils.globals import MAXTEXT_PKG_DIR

    cfg_path = a.image_config or os.path.join(MAXTEXT_PKG_DIR, HERE_CFG)
    raw = json.load(open(cfg_path))
    raw["data_loader"].update(
        sequence_length=a.seq_len,
        pack_max_crops=a.max_crops,
        global_batch_size=a.seq_len * a.image_rows,
    )
    small_cfg = os.path.join(a.out, "image_loader_config.json")
    json.dump(raw, open(small_cfg, "w"), indent=1)
    pad_id = int(raw["train_module"]["padding_input_token_id"])

    loader, _ = mm.build_olmo_core_mixture_loader(small_cfg, work_dir=os.path.join(a.out, "work"), num_workers=0)
    img = next(iter(loader))
    img = {k: (v.tensor() if hasattr(v, "tensor") and not isinstance(v, torch.Tensor) else v) for k, v in img.items()}
    assert img["input_ids"].shape == (a.image_rows, a.seq_len), img["input_ids"].shape

    rows = mm.PrepackedTextRows(a.text_npz_dir)
    text = []
    text_meta = []
    for spec in a.text_rows.split(","):
        r, n_docs = map(int, spec.split(":"))
        ids, lm, dl, path, rr = rows.row(r)
        dl = np.asarray(dl, np.int64)[:n_docs]
        used = int(dl.sum())
        assert used <= a.seq_len, (spec, used)
        b = mm.prepacked_row_to_olmo_core_batch(
            np.pad(ids[:used], (0, a.seq_len - used)), np.pad(lm[:used], (0, a.seq_len - used)), dl
        )
        text.append({k: torch.from_numpy(np.ascontiguousarray(v)) if isinstance(v, np.ndarray) else v for k, v in b.items()})
        text_meta.append({"row": r, "docs": dl.tolist(), "tokens": used, "file": path,
                          "targets": int((b["labels"] >= 0).sum())})

    caps = dict(max_target_length=a.seq_len, max_crops_per_seq=a.max_crops, max_pooled_patches_per_seq=a.seq_len,
                n_patches_per_crop=729, patch_dim=588, pool_size=4, dtype_mm=np.float32,
                reset_positions_on_segment=True, padding_input_token_id=pad_id, use_loss_weights=True,
                include_router_token_mask=True)
    if a.v8:
        caps["include_bidir_image_attention"] = True
    parts = [mm.olmo_core_batch_to_maxtext_batch(img, **caps)] + [
        mm.olmo_core_batch_to_maxtext_batch(t, **caps) for t in text]
    mt = {k: np.concatenate([p[k] for p in parts], 0) for k in parts[0]}
    np.savez(os.path.join(a.out, "maxtext_batch.npz"), **mt)

    lw = mt["loss_weights"]
    meta = {
        "seq_len": a.seq_len, "max_crops": a.max_crops, "image_rows": a.image_rows, "text_rows": text_meta,
        "padding_input_token_id": pad_id, "image_config": cfg_path, "v8": a.v8,
        "image_crop_counts": img["image_crop_counts"].tolist() if "image_crop_counts" in img else None,
        "image_row_targets": [int((img["labels"][i] >= 0).sum()) for i in range(a.image_rows)],
        "image_row_loss_mass": [float(lw[i].sum()) for i in range(a.image_rows)],
        "text_row_loss_mass": [float(lw[a.image_rows + i].sum()) for i in range(len(text))],
        "image_patch_tokens": [int((img["input_ids"][i] == 100280).sum()) for i in range(a.image_rows)],
        "batch_keys": {k: [list(v.shape), str(v.dtype)] for k, v in img.items() if isinstance(v, torch.Tensor)},
        "loss_group_names": img.get("loss_group_names"),
        "pack_source_names": img.get("pack_source_names"),
    }
    torch.save({"image": img, "text": text, "padding_input_token_id": pad_id, "meta": meta},
               os.path.join(a.out, "olmo_core_batch.pt"))
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1, default=str)
    print(json.dumps(meta, indent=1, default=str)[:3000])
    print("PARITY-BATCH-OK", a.out)


if __name__ == "__main__":
    main()
