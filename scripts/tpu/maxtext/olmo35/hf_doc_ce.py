"""HF side of the G4 export check for Olmo 3.5 exports: per-document CE on a fixed prepacked batch, plus a greedy chat
generation that must stop at <|im_end|>.

  python hf_doc_ce.py --make-docs STEP.npz DOCS.npz [--docs r:i,r:i,...] [--pad 128]
      cut documents out of a prepacked step file (input_ids, label_mask, doc_lens_flat, doc_lens_offsets): each chosen
      document (row r, i-th document of the row) becomes one row from its first token, padded with 0 to a common
      length; `weights` is its label mask. maxtext_cpu_doc_ce.py reads the same DOCS.npz.
  python hf_doc_ce.py HF_DIR DOCS.npz OUT.json [--dtype float32] [--gen]
      per-document CE of the HF export (trust_remote_code; device_map=auto over the visible GPUs), position t
      predicting t+1 with the label mask of t+1 (maxtext_cpu_doc_ce.py's convention), and with --gen a greedy
      generation of two chat prompts through the export's chat template (stops on generation_config's eos ids).
Prints HFCE lines and GEN lines; GEN-STOP PASS iff every generation ended on <|im_end|> (100265) before the budget.
"""

import argparse
import json
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("c", nargs="?")
ap.add_argument("--make-docs", action="store_true")
ap.add_argument("--docs", default="1:0,2:0,2:1,3:0,7:0,7:1,12:0")
ap.add_argument("--pad", type=int, default=128)
ap.add_argument("--dtype", default="float32")
ap.add_argument("--gen", action="store_true")
ap.add_argument("--max-new-tokens", type=int, default=256)
args = ap.parse_args()

if args.make_docs:
    d = np.load(args.a)
    ids, mask, flat, off = d["input_ids"], d["label_mask"], d["doc_lens_flat"], d["doc_lens_offsets"]
    pieces = []
    for spec in args.docs.split(","):
        r, i = map(int, spec.split(":"))
        lens = flat[off[r] : off[r + 1]]
        s = int(lens[:i].sum())
        L = int(lens[i])
        pieces.append((r, i, ids[r, s : s + L], mask[r, s : s + L]))
    S = -(-max(len(p[2]) for p in pieces) // args.pad) * args.pad
    tokens = np.zeros((len(pieces), S), np.int32)
    weights = np.zeros((len(pieces), S), np.float32)
    for j, (_, _, t, m) in enumerate(pieces):
        tokens[j, : len(t)] = t
        weights[j, : len(t)] = m
    lens = np.array([len(p[2]) for p in pieces], np.int32)
    np.savez(
        args.b, tokens=tokens, weights=weights, lens=lens, rows=np.array([[p[0], p[1]] for p in pieces], np.int32)
    )
    print(
        f"DOCS {args.docs} -> {args.b}: S={S} lens={lens.tolist()} supervised={[int(w[1:n].sum()) for w, n in zip(weights, lens)]}"
    )
    sys.exit(0)

import torch  # noqa: E402  (env set before import)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402  (env set before import)

hf_dir, docs_path, out_path = args.a, args.b, args.c
dtype = getattr(torch, args.dtype)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(hf_dir, trust_remote_code=True, dtype=dtype, device_map="auto")
model.eval()
# device_map="auto" splits the layers over GPUs, but fla's Triton KDA kernels launch on the *current* CUDA device: set
# it to each layer's device before the layer runs (otherwise layers off cuda:0 read garbage), and report the first
# module whose output is not finite.
_bad = []


def _set_dev(mod, args):
    dev = next(mod.parameters()).device
    if dev.type == "cuda":
        torch.cuda.set_device(dev)


def _check(name):
    def hook(mod, args, out):
        o = out[0] if isinstance(out, (tuple, list)) else out
        if not _bad and torch.is_tensor(o) and not torch.isfinite(o).all():
            _bad.append(name)
            print(f"HFCE-NONFINITE first at {name}", flush=True)

    return hook


for name, mod in model.named_modules():
    if name.count(".") == 2 and name.startswith("model.layers."):
        mod.register_forward_pre_hook(_set_dev)
        mod.register_forward_hook(_check(name))
    if name.count(".") == 3 and name.startswith("model.layers.") and name.split(".")[-1] in ("self_attn", "mlp"):
        mod.register_forward_hook(_check(name))
print(f"HFCE-LOADED {hf_dir} dtype={args.dtype} {time.time() - t0:.0f}s", flush=True)
first = next(model.parameters()).device
d = np.load(docs_path)
res = []
with torch.no_grad():
    for i in range(len(d["lens"])):
        L = int(d["lens"][i])
        toks = torch.as_tensor(d["tokens"][i : i + 1, :L], dtype=torch.long, device=first)
        w = torch.as_tensor(d["weights"][i, 1:L], dtype=torch.float32)
        logits = model(input_ids=toks, use_cache=False).logits[0, :-1].float().cpu()
        nll = torch.nn.functional.cross_entropy(logits, toks[0, 1:].cpu(), reduction="none")
        ls, wt = float((nll * w).sum()), float(w.sum())
        res.append({"doc": i, "len": L, "loss_sum": ls, "weight": wt, "ce": ls / max(wt, 1.0)})
        print(f"HFCE doc={i} len={L} weight={wt:.0f} ce={ls / max(wt, 1.0):.6f}", flush=True)
        del logits, nll
tot = sum(r["loss_sum"] for r in res) / sum(r["weight"] for r in res)
print(f"HFCE-TOTAL ce={tot:.6f} docs={len(res)} weight={sum(r['weight'] for r in res):.0f}", flush=True)
out = {"docs": res, "ce": tot, "hf_dir": hf_dir, "dtype": args.dtype}

if args.gen:
    tok = AutoTokenizer.from_pretrained(hf_dir)
    with open(out_path, "w") as f:  # CE first, in case generation fails
        json.dump(out, f, indent=1)
    with open(f"{hf_dir}/generation_config.json") as f:
        gen_cfg = json.load(f)
    eos = gen_cfg["eos_token_id"]
    prompts = [
        [{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
        [{"role": "user", "content": "Write one sentence about the ocean."}],
    ]
    gens, ok = [], True
    for msgs in prompts:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)[
            "input_ids"
        ]
        torch.cuda.set_device(first)
        with torch.no_grad():
            o = model.generate(
                ids.to(first), max_new_tokens=args.max_new_tokens, do_sample=False, eos_token_id=eos, use_cache=True
            )
        new = o[0, ids.shape[1] :].tolist()
        stopped = bool(new) and new[-1] == 100265
        ok &= stopped
        text = tok.decode(new)
        gens.append({"prompt": msgs[0]["content"], "n_new": len(new), "last": new[-1] if new else None, "text": text})
        print(
            f"GEN n_new={len(new)} last={new[-1] if new else None} stopped_im_end={stopped} text={text!r}", flush=True
        )
    out["gen"] = gens
    print(f"GEN-STOP {'PASS' if ok else 'FAIL'}", flush=True)
with open(out_path, "w") as f:
    json.dump(out, f, indent=1)
