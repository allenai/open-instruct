"""Token-weighted CE of an OLMo-core multimodal DCP (MaxText export) on the fixed parity batch, on GPU: the OLMo-core
side of the C18 multimodal export's forward parity check.

  oc_forward_ce.py STEP_DIR BATCH_DIR OUT.json [--mode fp32|bf16|bf16_router_fp32] [--gpus N]

STEP_DIR   OLMo-core DCP step dir (config.json + model_and_optim/ model.* fp32).
BATCH_DIR  build_parity_batch.py output (olmo_core_batch.pt: the OLMo-core collator batch of the image rows + 1-row text
           batches).
--mode     fp32: every weight and activation fp32, TF32 off (torch and Triton: TRITON_F32_DEFAULT=ieee), MoE grouped
                 matmuls as a per-expert matmul loop, the reference to compare with MaxText's CPU fp32 forward.
           bf16: the model cast to bfloat16 as olmo_core_vlm serves an OLMoDDP checkpoint (export_multimodal_olmoddp.py's
                 default dtype; routers included), torch's native grouped_mm.
           bf16_router_fp32: bf16 with the router weights kept fp32 (OLMo-core's router computes x.float() @ w.float()).
--gpus     the LM blocks are split over N GPUs (vision, connector, embeddings on cuda:0, LM head on the last), since the
           fp32 model (292 GB) does not fit one GPU.
The model is built from config.json with every attention backend set to "torch" (as export_multimodal_olmoddp.py
does); the torch SDPA backend gets the documents as a block-diagonal and-mask (it refuses cu_doc_lens), which is what
the varlen kernels compute. Rows run one at a time, as the batch's own OLMo-core inputs (padding slots fed the train
module's padding_input_token_id, as MultimodalOLMoDDPTrainModule._prepare_batch does), in eval mode (EMo eval pool).
CE per row = sum(loss_masks * (logsumexp - logit[label])) over loss_masks > 0. Writes OUT.json and OUT_per_token.npz
(per-token NLL and logsumexp), as mt_forward_ce.py does.
Needs OLMo-core (#942) and olmo-eval (olmo_core_vlm's moe_fallback: TransformerEngine-free MoE permutation) importable.
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")

import numpy as np
import torch
import torch.nn.functional as F


def with_torch_attention(c):
    if isinstance(c, dict):
        return {k: "torch" if k == "backend" and isinstance(v, str) else with_torch_attention(v) for k, v in c.items()}
    if isinstance(c, list):
        return [with_torch_attention(v) for v in c]
    return c


def patch_torch_backend_doc_masks():
    from olmo_core.nn.attention import backend as B

    cls = B.TorchAttentionBackend
    orig = cls.forward

    def forward(self, qkv, *args, cu_doc_lens=None, max_doc_len=None, and_mask=None, **kw):
        if cu_doc_lens is not None:
            q = qkv[0] if isinstance(qkv, (tuple, list)) else qkv
            bsz, seq = q.shape[0], q.shape[1]
            cu = cu_doc_lens.to(q.device).long()
            doc = torch.zeros(bsz * seq, dtype=torch.long, device=q.device)
            doc[cu[1:-1]] = 1
            doc = doc.cumsum(0).view(bsz, seq)
            same = (doc[:, :, None] == doc[:, None, :]).unsqueeze(1)
            and_mask = same if and_mask is None else (and_mask.to(q.device, torch.bool) & same)
            cu_doc_lens = max_doc_len = None
        return orig(self, qkv, *args, cu_doc_lens=cu_doc_lens, max_doc_len=max_doc_len, and_mask=and_mask, **kw)

    cls.forward = forward


def to_dev(x, dev):
    if isinstance(x, torch.Tensor):
        return x.to(dev)
    if isinstance(x, dict):
        return {k: to_dev(v, dev) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_dev(v, dev) for v in x)
    if not isinstance(x, torch.nn.Module) and callable(getattr(x, "to", None)):
        return x.to(dev)
    return x


def force_dense_attention_plan(model):
    """In fp32 parity mode, keep hybrid multimodal masks on dense Torch SDPA instead of Triton FlexAttention."""
    if not hasattr(model, "_resolve_attention_plan"):
        return
    orig_plan = model._resolve_attention_plan

    def _dense_plan(*args, **kwargs):
        use_flex_attn, hybrid_needs_mask, hybrid_use_dense, hybrid_bidir_image = orig_plan(*args, **kwargs)
        if hybrid_needs_mask:
            hybrid_use_dense = True
        return False, hybrid_needs_mask, hybrid_use_dense, hybrid_bidir_image

    model._resolve_attention_plan = _dense_plan


def hook(dev):
    """Move a module's tensor inputs to its GPU and make that GPU current: the MoE blocks allocate their permutation
    buffers on the current device ("cuda"), not on their inputs' device."""

    def pre(m, a, k):
        torch.cuda.set_device(dev)
        return to_dev(a, dev), to_dev(k, dev)

    return pre


def place(model, n_gpus):
    lm = model.lm
    d0 = torch.device("cuda:0")
    blocks = list(lm.blocks.values())
    sizes = [sum(p.numel() for p in b.parameters()) for b in blocks]
    per = sum(sizes) / n_gpus
    acc, assign = 0, []
    for s in sizes:
        assign.append(min(int(acc // per), n_gpus - 1))
        acc += s
    model.vision.to(d0)
    model.connector.to(d0)
    for name, mod in lm.named_children():
        if name not in ("blocks", "lm_head"):
            mod.to(d0)
    for b, g in zip(blocks, assign):
        dev = torch.device(f"cuda:{g}")
        b.to(dev)
        b.register_forward_pre_hook(hook(dev), with_kwargs=True)
    last = torch.device(f"cuda:{n_gpus - 1}")
    lm.lm_head.to(last)
    lm.lm_head.register_forward_pre_hook(hook(last), with_kwargs=True)
    lm._device = d0
    return assign


def place_offload(model):
    """One GPU: everything but the LM blocks on cuda:0; each block lives on the CPU and visits cuda:0 for its own
    forward. Avoids splitting the model over GPUs (an fp32 split over 4 B300s hit illegal memory accesses)."""
    d0 = torch.device("cuda:0")
    lm = model.lm
    model.vision.to(d0)
    model.connector.to(d0)
    for name, mod in lm.named_children():
        if name != "blocks":
            mod.to(d0)
    for b in lm.blocks.values():
        b.register_forward_pre_hook(lambda m, a, k: (m.to(d0), (to_dev(a, d0), to_dev(k, d0)))[1], with_kwargs=True)
        b.register_forward_hook(lambda m, a, o: (m.to("cpu"), o)[1])
    lm._device = d0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("batch_dir")
    ap.add_argument("out")
    ap.add_argument("--mode", default="fp32", choices=["fp32", "bf16", "bf16_router_fp32"])
    ap.add_argument("--gpus", type=int, default=torch.cuda.device_count())
    ap.add_argument("--offload", action="store_true", help="one GPU, LM blocks streamed from the CPU (place_offload)")
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    from olmo_core.distributed.checkpoint import load_keys
    from olmo_core.nn.vision.multimodal import MultimodalLMConfig
    from olmo_eval.inference.providers.olmo_core_vlm import moe_fallback

    moe_fallback.install_torch_moe_permutation()
    if a.mode == "fp32" or a.gpus > 1:
        # fp32: torch's grouped_mm is bf16-only. Split over GPUs, the native bf16 grouped_mm hit an illegal memory access
        # (B300, torch 2.13); the per-expert loop computes the same products.
        setattr(F, "grouped_mm", moe_fallback.grouped_mm_loop)
    patch_torch_backend_doc_masks()

    cfg = json.load(open(os.path.join(a.step, "config.json")))
    mcfg = MultimodalLMConfig.from_dict(with_torch_attention(cfg["model"]))
    t0 = time.time()
    model = mcfg.build(init_device="meta")  # no buffers; every parameter comes from the DCP (assign=True below)
    names = list(model.state_dict())
    dcp = os.path.join(a.step, "model_and_optim")
    sd = {}
    for n, t in zip(names, load_keys(dcp, [f"model.{n}" for n in names])):
        assert t.dtype == torch.float32, (n, t.dtype)
        sd[n] = t
    model.load_state_dict(sd, strict=True, assign=True)
    del sd
    print(f"OCCE-LOADED {len(names)} tensors in {time.time() - t0:.0f}s", flush=True)
    if a.mode != "fp32":
        router = {n: p.detach().clone() for n, p in model.named_parameters() if "routed_experts_router" in n}
        model.to(torch.bfloat16)
        if a.mode == "bf16_router_fp32":
            for n, p in model.named_parameters():
                if n in router:
                    p.data = router[n]
        print(f"OCCE-DTYPE {a.mode}: {len(router)} router weights {'fp32' if a.mode.endswith('fp32') else 'bf16'}", flush=True)
    model.eval()
    model.requires_grad_(False)
    if a.mode == "fp32":
        force_dense_attention_plan(model)
    if a.offload:
        a.gpus = 1
        place_offload(model)
        print("OCCE-PLACED offload: LM blocks streamed to cuda:0", flush=True)
    else:
        assign = place(model, a.gpus)
        print(f"OCCE-PLACED blocks per gpu {[assign.count(g) for g in range(a.gpus)]}", flush=True)

    blob = torch.load(os.path.join(a.batch_dir, "olmo_core_batch.pt"), weights_only=False)
    pad_id = int(blob["padding_input_token_id"])
    img = blob["image"]
    rows = []
    counts = img["image_crop_counts"].tolist()
    offs = np.concatenate([[0], np.cumsum(counts)])
    for i in range(img["input_ids"].shape[0]):
        r = {k: img[k][i : i + 1] for k in ("input_ids", "labels", "loss_masks", "router_token_mask", "example_ids",
                                             "position_ids", "token_type_ids", "subsegment_ids", "pooled_patches_idx")
             if k in img}
        r["images"] = img["images"][offs[i] : offs[i + 1]]
        r["image_crop_counts"] = img["image_crop_counts"][i : i + 1]
        rows.append(("image", r))
    for t in blob["text"]:
        rows.append(("text", dict(t)))

    res, per_tok = [], {}
    with torch.no_grad():
        for i, (kind, r) in enumerate(rows):
            t1 = time.time()
            torch.cuda.set_device(0)
            ids = r.pop("input_ids").long()
            labels = r.pop("labels").long()
            lm_w = r.pop("loss_masks").float()
            rtm = r.pop("router_token_mask").bool()
            ids = ids.masked_fill(~rtm, pad_id)
            kw = {k: v for k, v in r.items() if v is not None}
            if "document_ids" in kw:
                kw["example_ids"] = kw.pop("document_ids")
            logits = model(ids, labels=None, loss_masks=lm_w, **kw).float()
            logits = logits[0]
            dev = logits.device
            w = lm_w[0].to(dev)
            lab = torch.where(w > 0, labels[0].to(dev), torch.zeros_like(labels[0].to(dev)))
            lse = torch.logsumexp(logits, -1)
            picked = logits.gather(-1, lab[:, None])[:, 0]
            nll = (lse - picked) * w
            ls, wt = float(nll.sum()), float(w.sum())
            per_tok[f"nll_{i}"] = nll.cpu().numpy()
            per_tok[f"lse_{i}"] = lse.cpu().numpy()
            res.append({"row": i, "kind": kind, "loss_sum": ls, "weight": wt, "ce": ls / max(wt, 1e-9),
                        "n_trained": int((w > 0).sum())})
            print(f"OCCE row={i} kind={kind} weight={wt:.2f} ce={ls / max(wt, 1e-9):.6f} ({time.time() - t1:.0f}s)", flush=True)
            del logits

    def agg(rs):
        w = sum(r["weight"] for r in rs)
        return {"ce": sum(r["loss_sum"] for r in rs) / w, "weight": w, "rows": len(rs)}

    out = {"mode": a.mode, "rows": res, "all": agg(res), "image_rows": agg([r for r in res if r["kind"] == "image"]),
           "text_rows": agg([r for r in res if r["kind"] == "text"]), "step": a.step, "batch": a.batch_dir}
    json.dump(out, open(a.out, "w"), indent=1)
    np.savez(a.out.replace(".json", "_per_token.npz"), **per_tok)
    print(f"OCCE-TOTAL mode={a.mode} all={out['all']['ce']:.6f} image={out['image_rows']['ce']:.6f} "
          f"text={out['text_rows']['ce']:.6f}", flush=True)


if __name__ == "__main__":
    main()
