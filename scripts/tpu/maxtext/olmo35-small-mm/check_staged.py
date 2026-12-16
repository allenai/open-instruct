"""Completeness check of staged MaxText params:
- zarr v2 (`params.params.*`): every array has all its chunk files and no leftover `.gstmp` files.
- OCDBT+Zarr3 (`manifest.ocdbt` / `ocdbt.process_0` / `_METADATA`): `commit_success.txt`, `_METADATA`, and
  `manifest.ocdbt` are present, there are no leftover `.gstmp` files, and param array count matches `--expect` if given.

  check_staged.py ITEMS [--expect 858]   # Run-9: 858, v8 (connector.pre_norm): 860

Expected chunks per zarr v2 array = prod(ceil(shape / chunks)) (fill_value is null, so every chunk is written). Prints
STAGED-OK / STAGED-FAIL with any incomplete arrays or missing files.
"""

import argparse
import ast
import json
import math
import os
import sys


def _count_metadata_params(md):
    tm = md.get("tree_metadata")
    if not isinstance(tm, dict):
        return 0
    parsed = []
    for k in tm:
        if isinstance(k, str) and k.startswith("(") and k.endswith(")"):
            try:
                v = ast.literal_eval(k)
            except (ValueError, SyntaxError):
                v = None
            if isinstance(v, tuple):
                parsed.append(v)
    if parsed:
        double = sum(1 for t in parsed if len(t) >= 3 and t[:2] == ("params", "params"))
        if double:
            return double
        return sum(1 for t in parsed if len(t) >= 2 and t[0] == "params")

    def _count_leaves(node):
        if isinstance(node, dict):
            return sum(_count_leaves(v) for v in node.values())
        return 1

    if "params" in tm:
        p = tm["params"]
        if isinstance(p, dict) and "params" in p:
            p = p["params"]
        return _count_leaves(p)
    return 0


def check_staged_ocdbt(items, expect=None):
    bad = []
    for req in ("commit_success.txt", "_METADATA", "manifest.ocdbt"):
        if not os.path.isfile(os.path.join(items, req)):
            bad.append((req, "missing"))

    n = 0
    md_path = os.path.join(items, "_METADATA")
    if os.path.isfile(md_path):
        try:
            with open(md_path) as f:
                md = json.load(f)
            n = _count_metadata_params(md)
        except Exception as err:  # noqa: BLE001
            bad.append(("_METADATA", f"invalid JSON: {err}"))

    files = 0
    for root, _, fnames in os.walk(items):
        for fname in fnames:
            files += 1
            if fname.endswith(".gstmp"):
                bad.append((os.path.relpath(os.path.join(root, fname), items), "incomplete .gstmp"))

    if expect is not None and n != expect:
        bad.append(("_METADATA", f"{n}/{expect} param arrays"))
    elif n == 0 and os.path.isfile(md_path):
        bad.append(("_METADATA", "0 param arrays in tree_metadata"))

    ok = not bad
    print(f"OCDBT+Zarr3: {n} param arrays, {files} files; issues {len(bad)}")
    for b in bad[:20]:
        print("  ", *b)
    return ok


def check_staged_zarr2(items, expect=None):
    bad, n, files = [], 0, 0
    for d in sorted(os.listdir(items)):
        if not d.startswith("params.params."):
            continue
        n += 1
        p = os.path.join(items, d)
        try:
            with open(os.path.join(p, ".zarray")) as f:
                z = json.load(f)
        except FileNotFoundError:
            bad.append((d, "no .zarray"))
            continue
        want = math.prod(math.ceil(s / c) for s, c in zip(z["shape"], z["chunks"])) if z["shape"] else 1
        have = [f for f in os.listdir(p) if not f.startswith(".")]
        tmp = [f for f in have if f.endswith(".gstmp")]
        files += len(have)
        if len(have) - len(tmp) != want or tmp:
            bad.append((d, f"{len(have) - len(tmp)}/{want} chunks, {len(tmp)} tmp"))
    ok = not bad and n > 0 and (expect is None or n == expect)
    print(f"{n} arrays, {files} chunk files; incomplete {len(bad)}")
    for b in bad[:20]:
        print("  ", *b)
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("items")
    ap.add_argument("--expect", type=int, default=None, help="expected param array count (e.g. 858 for Run-9, 860 for v8)")
    a = ap.parse_args(argv)
    entries = set(os.listdir(a.items))
    has_zarr2 = any(d.startswith("params.params.") for d in entries)
    is_ocdbt = (not has_zarr2) and bool(entries & {"manifest.ocdbt", "ocdbt.process_0", "_METADATA"})
    ok = check_staged_ocdbt(a.items, a.expect) if is_ocdbt else check_staged_zarr2(a.items, a.expect)
    print("STAGED-OK" if ok else "STAGED-FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
