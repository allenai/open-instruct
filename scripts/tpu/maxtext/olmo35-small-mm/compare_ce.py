"""Compare the MaxText (mt_forward_ce.py) and OLMo-core (oc_forward_ce.py) CE of the parity batch.

  compare_ce.py MTCE.json OCCE.json [--out compare.json] [--tol 1e-3]

Reports token-weighted CE overall, on image rows and on text rows for both sides and their differences, per-row
differences, and per-token max |d nll| / |d logsumexp| over trained tokens (from the *_per_token.npz files).
PARITY-OK when |d CE| <= tol overall, on image rows and on text rows.
"""

import json
import sys

import numpy as np


def main():
    mt_p, oc_p = sys.argv[1], sys.argv[2]
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    tol = float(sys.argv[sys.argv.index("--tol") + 1]) if "--tol" in sys.argv else 1e-3
    mt, oc = json.load(open(mt_p)), json.load(open(oc_p))
    mtt = np.load(mt_p.replace(".json", "_per_token.npz"))
    oct_ = np.load(oc_p.replace(".json", "_per_token.npz"))
    res = {"mode": oc.get("mode"), "tol": tol, "rows": []}
    for a, b in zip(mt["rows"], oc["rows"]):
        i = a["row"]
        assert a["row"] == b["row"] and abs(a["weight"] - b["weight"]) < 1e-3 * max(1.0, a["weight"]), (a, b)
        nm, no = mtt[f"nll_{i}"], oct_[f"nll_{i}"]
        lm, lo = mtt[f"lse_{i}"], oct_[f"lse_{i}"]
        trained = nm != 0
        res["rows"].append({
            "row": i, "kind": b["kind"], "weight": a["weight"], "ce_maxtext": a["ce"], "ce_olmo_core": b["ce"],
            "d_ce": b["ce"] - a["ce"],
            "max_abs_d_weighted_nll": float(np.abs(nm - no).max()),
            "max_abs_d_lse_trained": float(np.abs(lm - lo)[trained | (no != 0)].max()) if trained.any() else None,
            "mean_abs_d_lse_trained": float(np.abs(lm - lo)[trained].mean()) if trained.any() else None,
        })
    for k in ("all", "image_rows", "text_rows"):
        res[k] = {"ce_maxtext": mt[k]["ce"], "ce_olmo_core": oc[k]["ce"], "d_ce": oc[k]["ce"] - mt[k]["ce"],
                  "weight": mt[k]["weight"]}
    res["ok"] = all(abs(res[k]["d_ce"]) <= tol for k in ("all", "image_rows", "text_rows"))
    if out:
        json.dump(res, open(out, "w"), indent=1)
    for r in res["rows"]:
        print(f"ROW {r['row']} {r['kind']:5s} w={r['weight']:.1f} mt={r['ce_maxtext']:.6f} oc={r['ce_olmo_core']:.6f} "
              f"d={r['d_ce']:+.2e} max|dlse|={r['max_abs_d_lse_trained']}")
    for k in ("all", "image_rows", "text_rows"):
        print(f"{k.upper()} mt={res[k]['ce_maxtext']:.6f} oc={res[k]['ce_olmo_core']:.6f} d={res[k]['d_ce']:+.2e}")
    print(("PARITY-OK" if res["ok"] else "PARITY-FAIL") + f" mode={res['mode']} tol={tol}")


if __name__ == "__main__":
    main()
