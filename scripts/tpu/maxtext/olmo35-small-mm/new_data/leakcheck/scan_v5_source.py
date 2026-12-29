#!/usr/bin/env python3
"""Hash every training image of one v5 source, read the way v5's loaders read it, and match against eval_ref_v2.

The source's dataset is built from its entry in the v5 mixture config with Rustin's OLMo-core checkout
(the code v5 trained with). ``encode_sft_example`` -- the call every dataset's ``__getitem__`` ends in --
is replaced by a function that captures the image(s) and turns it was about to encode, so each row yields
exactly the pixels the model was trained on, without tokenizing.

Matching (Rustin's decontam_sources.py rules, plus verification):
  kind 0  exact md5 of the 256x256 RGB resize
  kind 1  dHash Hamming distance <= 4 (never against md5-only document-page entries); the 32x32 thumbnail
          mean absolute difference (MAD) is recorded where the eval entry has a thumbnail, -1 otherwise
  kind 2  document pages (md5-only entries): same aspect ratio (3%) and thumbnail MAD <= 8, best match only
  questions: normalized question text (>= 30 chars) found in eval_questions_v2.json

Run: PYTHONPATH=<Rustin OLMo-core>/src:<leakcheck>/scripts HF_HUB_OFFLINE=1 python scan_v5_source.py --source NAME
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from leakhash import THUMB, hash_pil, norm_q, thumb_of, to_images

LEAK = Path("/weka/oe-training-default/jasonr/leakcheck")
OUT = LEAK / "v5"
V5_CONFIG = "/weka/oe-training-default/rustin/mmsft/maxtext/src/maxtext/configs/olmo/olmo_mm/olmo35_small_mmsft_images_s2v5_3p0b.json"
WORK_DIR = "/tmp/claude-0/s/223504732158/scratchpad/v5_work"
N_OLD = 106623
MAX_DIST = 4
MIN_Q = 30
DOC_ASPECT_TOL = 0.03
DOC_MAD_RECORD = 8.0
SAME_MAD = 1.5      # thumbnail MAD at or below this: the same picture (calibration in manifest.json)
TEXT_MAD = 6.0      # rows with a match at or below this also store their question text for the pair check

CANON = {"mmiu": "MMIU", "BLINK-Benchmark": "BLINK", "MUIRBENCH": "MuirBench", "xai-org/RealworldQA": "RealWorldQA",
         "nielsr/countbench": "CountBenchQA"}


def canon_family(label: str) -> str:
    f = label.split(":")[0]
    return CANON.get(f, f)


class _Captured(BaseException):
    """Raised by the patched encode call; BaseException so a dataset's own ``except Exception`` cannot swallow it."""


_CAP: dict = {}
DS = None
R: dict = {}


def _fake_encode(tokenizer, pil_image=None, turns=None, *args, **kwargs):
    _CAP["image"] = pil_image
    _CAP["turns"] = turns
    raise _Captured()


def patch_seam() -> list[str]:
    patched = []
    for name, mod in list(sys.modules.items()):
        if mod is not None and name.startswith("olmo_core") and "encode_sft_example" in getattr(mod, "__dict__", {}):
            setattr(mod, "encode_sft_example", _fake_encode)
            patched.append(name)
    return patched


def set_work_dirs(obj, work_dir):
    if isinstance(obj, list):
        return [set_work_dirs(v, work_dir) for v in obj]
    if isinstance(obj, dict):
        return {k: (work_dir if k == "work_dir" and isinstance(v, str) else set_work_dirs(v, work_dir)) for k, v in obj.items()}
    return obj


_MIX: dict = {}


def load_mixture():
    from olmo_core.data.multimodal.alignment import MultimodalMixtureConfig

    raw = json.loads(Path(V5_CONFIG).read_text())
    ds_dict = set_work_dirs(dict(raw["dataset"]), WORK_DIR)
    cfg = MultimodalMixtureConfig.from_dict(ds_dict)
    tokenizer, token_ids = cfg.build_tokenizer()
    _MIX.update(cfg=cfg, tokenizer=tokenizer, token_ids=token_ids)


def build_source(name: str):
    token_ids = _MIX["token_ids"]

    def assign_token_ids(config):
        if hasattr(config, "token_ids"):
            config.token_ids = token_ids

    config = _MIX["cfg"].sources[name].copy()  # the same steps as MultimodalMixtureConfig.build_sources
    config.apply(assign_token_ids)
    return config.build(_MIX["tokenizer"]), type(config).__name__


def load_ref():
    z = np.load(LEAK / "eval_ref_v2.npz")
    D, M, L, MO, TI = z["dhash"], z["md5"], z["label"], z["md5_only"], z["thumb_idx"]
    t = np.load(LEAK / "eval_ref_v2_thumbs.npz")
    T = t["thumb"].reshape(len(t["thumb"]), -1).astype(np.int16)
    WH = t["wh"]
    fams = sorted({canon_family(str(x)) for x in L})
    fam_id = {f: i for i, f in enumerate(fams)}
    FID = np.array([fam_id[canon_family(str(x))] for x in L], dtype=np.int16)
    md5map: dict[str, list[int]] = {}
    for i, m in enumerate(M.tolist()):
        md5map.setdefault(m, []).append(i)
    near_idx = np.flatnonzero(~MO)
    doc_idx = np.flatnonzero(MO & (TI >= 0))
    doc_wh = WH[TI[doc_idx]].astype(np.float64)
    R.update(D=D, M=M, L=L, MO=MO, TI=TI, T=T, FID=FID, fams=fams, md5map=md5map, near_idx=near_idx, near_D=D[near_idx],
             near_M=M[near_idx], doc_idx=doc_idx, doc_T=T[TI[doc_idx]], doc_A=np.log(doc_wh[:, 0] / doc_wh[:, 1]),
             Q=json.loads((LEAK / "eval_questions_v2.json").read_text()))


def user_texts(turns) -> list[str]:
    out: list[str] = []

    def rec(t):
        if isinstance(t, (list, tuple)):
            if len(t) == 2 and isinstance(t[0], str):
                out.append(t[0])
                return
            for x in t:
                rec(x)

    rec(turns)
    return out


def q_variants(u: str) -> set[str]:
    vs = {u, u.split("\n")[0]}
    u2 = re.sub(r"^[a-z0-9_]+:\s+", "", u)
    vs |= {u2, u2.split("\n")[0]}
    return vs


def match_image(im):
    """-> (dhash, md5, [(ref_idx, kind, dist, mad)])."""
    d, m = hash_pil(im)
    flags = []
    for r in R["md5map"].get(m, ()):
        flags.append((r, 0, 0, 0.0))
    thumb = None
    dist = np.bitwise_count(R["near_D"] ^ np.uint64(d))
    hit = np.flatnonzero(dist <= MAX_DIST)
    if hit.size:
        best: dict[tuple, tuple] = {}
        same = []
        for h in hit.tolist():
            r = int(R["near_idx"][h])
            if R["near_M"][h] == m:
                continue  # already an exact match
            ti = int(R["TI"][r])
            if ti >= 0:
                if thumb is None:
                    thumb = thumb_of(im).reshape(-1).astype(np.int16)
                mad = float(np.abs(R["T"][ti] - thumb).mean())
            else:
                mad = -1.0
            cand = (r, 1, int(dist[h]), mad)
            if 0 <= mad <= SAME_MAD:
                same.append(cand)  # the same picture: keep every such eval entry (capped below)
                continue
            key = (int(R["FID"][r]), r < N_OLD)
            cur = best.get(key)
            # otherwise keep the best match per (benchmark, old/new): verified (lowest MAD) beats unverified, then lowest distance
            rank = (0, mad, int(dist[h])) if mad >= 0 else (1, 0.0, int(dist[h]))
            if cur is None or rank < cur[0]:
                best[key] = (rank, cand)
        same.sort(key=lambda c: c[3])
        flags.extend(same[:24])
        flags.extend(c for _, c in best.values())
    if R["doc_idx"].size:
        w, h = im.size
        cand = np.flatnonzero(np.abs(R["doc_A"] - math.log(w / h)) < DOC_ASPECT_TOL)
        if cand.size:
            if thumb is None:
                thumb = thumb_of(im).reshape(-1).astype(np.int16)
            mads = np.abs(R["doc_T"][cand] - thumb).mean(axis=1)
            j = int(mads.argmin())
            if mads[j] <= DOC_MAD_RECORD:
                r = int(R["doc_idx"][cand[j]])
                if R["M"][r] != m:
                    flags.append((r, 2, -1, float(mads[j])))
    return d, m, flags


def scan_chunk(idxs):
    H, F, QH, errs, RT = [], [], [], [], []
    n_img = 0
    for i in idxs:
        _CAP.clear()
        try:
            DS[i]
            errs.append((i, "row returned without reaching encode_sft_example"))
            continue
        except _Captured:
            pass
        except Exception as e:
            errs.append((i, f"{type(e).__name__}: {str(e)[:160]}"))
            continue
        try:
            ims = to_images(_CAP.get("image"))
        except Exception as e:
            errs.append((i, f"image: {type(e).__name__}: {str(e)[:160]}"))
            continue
        if not ims:
            errs.append((i, "row has no image"))
        want_text = False
        for k, im in enumerate(ims):
            try:
                d, m, flags = match_image(im)
            except Exception as e:
                errs.append((i, f"hash: {type(e).__name__}: {str(e)[:160]}"))
                continue
            n_img += 1
            H.append((i, k, d, int(m[:16], 16), int(m[16:], 16)))
            for r, kind, dist, mad in flags:
                F.append((i, k, r, kind, dist, mad))
                if kind == 0 or (kind == 1 and 0 <= mad <= TEXT_MAD) or (kind == 2 and mad <= 2.5):
                    want_text = True
        if want_text:
            RT.append((i, [norm_q(u)[:600] for u in user_texts(_CAP.get("turns"))][:16]))
        seen = set()
        for u in user_texts(_CAP.get("turns")):
            for v in q_variants(u):
                nq = norm_q(v)
                if len(nq) >= MIN_Q and nq not in seen and nq in R["Q"]:
                    seen.add(nq)
                    QH.append((i, R["Q"][nq], nq[:120]))
        _CAP.clear()
    return len(idxs), n_img, H, F, QH, errs, RT


def scan_one(name: str, args) -> int:
    global DS
    DS = None
    marker = OUT / f"{name}.started"
    if not args.probe:
        if marker.exists() and not args.force:
            (OUT / f"{name}.report.json").write_text(json.dumps({"source": name, "status": "crashed", "error": "an earlier attempt started this source and the process died before writing a report"}, indent=1))
            print(f"{name}: CRASHED in an earlier attempt, skipping", flush=True)
            return 3
        marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    rep = {"source": name, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    out_json = OUT / (f"{name}.probe.json" if args.probe else f"{name}.report.json")
    t0 = time.time()
    try:
        DS, cls = build_source(name)
        n = len(DS)
    except BaseException as e:
        rep.update(status="unreadable", error=f"{type(e).__name__}: {str(e)[:500]}", trace=traceback.format_exc(limit=6)[-1500:])
        out_json.write_text(json.dumps(rep, indent=1))
        print(f"{name}: UNREADABLE {rep['error'][:200]}", flush=True)
        return 2
    rep.update(dataset_class=cls, rows_total=n, build_seconds=round(time.time() - t0, 1))
    patched = patch_seam()
    rep["seam_modules"] = len(patched)
    t1 = time.time()
    H, F, QH, errs, RT = [], [], [], [], []
    rows_done = n_img = 0
    partial_reason = None
    if args.probe:
        idxs = sorted({int(x) for x in np.linspace(0, n - 1, min(args.probe, n))})
        rows_done, n_img, H, F, QH, errs, RT = scan_chunk(idxs)
        rep["probe_flags"] = [[i, str(R["L"][r]), ["md5", "dhash", "docthumb"][kind], dist, round(mad, 2)] for i, k, r, kind, dist, mad in F][:40]
        rep["probe_question_hits"] = [[i, lab] for i, lab, _ in QH][:20]
    else:
        chunks = [list(range(s, min(n, s + args.chunk))) for s in range(0, n, args.chunk)]
        np.random.RandomState(0).shuffle(chunks)  # so a time-limited scan is a uniform sample of rows
        ctx = mp.get_context("fork")
        pool = ctx.Pool(args.procs)
        it = pool.imap_unordered(scan_chunk, chunks)
        last = time.time()
        try:
            for _ in range(len(chunks)):
                try:
                    a, b, h, f, q, e, rt = it.next(timeout=1800)
                except mp.TimeoutError:
                    partial_reason = "a worker made no progress for 30 minutes"
                    break
                rows_done += a
                n_img += b
                H.extend(h)
                F.extend(f)
                QH.extend(q)
                errs.extend(e)
                RT.extend(rt)
                now = time.time()
                if now - last > 120:
                    last = now
                    print(f"{name}: {rows_done}/{n} rows, {n_img} images, {len(F)} flags, {len(errs)} failures, {rows_done / (now - t1):.0f} rows/s", flush=True)
                if now - t1 > args.max_seconds:
                    partial_reason = f"time limit of {args.max_seconds:.0f}s reached"
                    break
        finally:
            pool.terminate()
    secs = time.time() - t1
    L = R["L"]
    Ha = np.array(H, dtype=np.uint64).reshape(-1, 5) if H else np.zeros((0, 5), np.uint64)
    if not args.probe:
        np.savez_compressed(OUT / "hashes" / f"{name}.npz", row=Ha[:, 0].astype(np.int64), k=Ha[:, 1].astype(np.int16),
                            dhash=Ha[:, 2], md5_hi=Ha[:, 3], md5_lo=Ha[:, 4])
        with gzip.open(OUT / f"{name}.flags.jsonl.gz", "wt") as fh:
            for i, k, r, kind, dist, mad in F:
                fh.write(json.dumps({"row": i, "k": k, "ref": r, "label": str(L[r]), "old": bool(r < N_OLD),
                                     "kind": ["md5", "dhash", "docthumb"][kind], "dist": dist, "mad": round(mad, 2)}) + "\n")
            for i, lab, nq in QH:
                fh.write(json.dumps({"row": i, "kind": "question", "label": lab, "q": nq}) + "\n")
            for i, texts in RT:
                fh.write(json.dumps({"row": i, "kind": "rowtext", "user": texts}) + "\n")
    err_kinds: dict[str, int] = {}
    for _, e in errs:
        k = e.split(":")[0][:60]
        err_kinds[k] = err_kinds.get(k, 0) + 1
    rep.update(
        status="ok" if partial_reason is None else "partial",
        partial_reason=partial_reason,
        rows_scanned=rows_done,
        rows_failed=len({i for i, _ in errs}),
        images_hashed=n_img,
        unique_images=int(len({(int(a), int(b)) for a, b in Ha[:, 3:5]})) if len(Ha) else 0,
        flags_md5=sum(1 for f in F if f[3] == 0),
        flags_dhash=sum(1 for f in F if f[3] == 1),
        flags_docthumb=sum(1 for f in F if f[3] == 2),
        question_hits=len(QH),
        failure_kinds=err_kinds,
        failure_examples=[list(e) for e in errs[:8]],
        scan_seconds=round(secs, 1),
        rows_per_second=round(rows_done / max(secs, 1e-6), 1),
        finished=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    out_json.write_text(json.dumps(rep, indent=1))
    print(f"{name}: {rep['status']} cls={cls} rows={rows_done}/{n} failed={rep['rows_failed']} images={n_img} md5={rep['flags_md5']} "
          f"dhash={rep['flags_dhash']} doc={rep['flags_docthumb']} q={len(QH)} build={rep['build_seconds']}s scan={secs:.0f}s "
          f"{rep['rows_per_second']} rows/s {json.dumps(err_kinds)[:200]}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--procs", type=int, default=30)
    ap.add_argument("--probe", type=int, default=0, help="scan only this many rows, spread evenly, in one process")
    ap.add_argument("--max-seconds", type=float, default=3 * 3600)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    load_mixture()
    load_ref()
    print(f"mixture config, tokenizer and reference list ({len(R['D'])} entries, {len(R['Q'])} questions) loaded in {time.time() - t0:.0f}s", flush=True)
    for name in args.sources:
        done = OUT / (f"{name}.probe.json" if args.probe else f"{name}.report.json")
        if done.exists() and not args.force:
            print(f"{name}: already done, skipping", flush=True)
            continue
        try:
            scan_one(name, args)
        except Exception as e:  # keep going; the failure is on record
            done.write_text(json.dumps({"source": name, "status": "error", "error": f"{type(e).__name__}: {str(e)[:500]}",
                                        "trace": traceback.format_exc(limit=6)[-1500:]}, indent=1))
            print(f"{name}: ERROR {type(e).__name__}: {str(e)[:300]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
