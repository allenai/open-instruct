"""Completeness check of staged MaxText params: every params.params.* zarr v2 array has all its chunk files.

  check_staged.py ITEMS [--expect 858]
Expected chunks per array = prod(ceil(shape / chunks)) (fill_value is null, so every chunk is written). Prints
STAGED-OK / STAGED-FAIL with the incomplete arrays.
"""

import json
import math
import os
import sys


def main():
    items = sys.argv[1]
    expect = int(sys.argv[sys.argv.index("--expect") + 1]) if "--expect" in sys.argv else None
    bad, n, files = [], 0, 0
    for d in sorted(os.listdir(items)):
        if not d.startswith("params.params."):
            continue
        n += 1
        p = os.path.join(items, d)
        try:
            z = json.load(open(os.path.join(p, ".zarray")))
        except FileNotFoundError:
            bad.append((d, "no .zarray"))
            continue
        want = math.prod(math.ceil(s / c) for s, c in zip(z["shape"], z["chunks"])) if z["shape"] else 1
        have = [f for f in os.listdir(p) if not f.startswith(".")]
        tmp = [f for f in have if f.endswith(".gstmp")]
        files += len(have)
        if len(have) - len(tmp) != want or tmp:
            bad.append((d, f"{len(have) - len(tmp)}/{want} chunks, {len(tmp)} tmp"))
    ok = not bad and (expect is None or n == expect)
    print(f"{n} arrays, {files} chunk files; incomplete {len(bad)}")
    for b in bad[:20]:
        print("  ", *b)
    print("STAGED-OK" if ok else "STAGED-FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
