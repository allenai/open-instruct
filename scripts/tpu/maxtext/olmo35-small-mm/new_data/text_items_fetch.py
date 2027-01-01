#!/usr/bin/env python3
"""Fetch the per-question results of a run's text and agentic cells, for paired intervals (text_margins.py).

usage: python3 -I text_items_fetch.py KEY [KEY ...] [--workers 6]
  KEY   v8v5 (H318's v5-3p0b) | h319vlr | h319lowlr (those runs' records, read only) or a key of the v8 new-data
        chain (h321s1, h323, ...)

For every cell of KEY whose Beaker job exited 0, fetches metrics.json, predictions/ and the agentic *_results.json
into CACHE/<cell name>/ (this script's own cache; nothing is written to another chain's folders). requests/ is not
fetched unless --requests is given: its files carry the prompts (300 MB a cell for RULER+ at 256K, most of the
download), and every prediction row already holds its native_id (on 2027-01-01 the ids of all 401 prediction files
of three runs equalled their request files'). The ledger's parser reads the row's id when there is no request file
and refuses a row without one. With --requests the prompts are dropped after the fetch. A cell is fetched once (marker .fetched holds the result dataset's id); a cell that is not
finished is reported and left for the next call.
"""
import concurrent.futures as cf, glob, json, os, subprocess, sys

CACHE = "/weka/olmo-3p5-post-checkpoints/jasonr/v8nd/text_items/"
H319 = "/weka/olmo-3p5-post-checkpoints/jasonr/h319/"
ND = "/weka/olmo-3p5-post-checkpoints/jasonr/v8nd/"
KEEP = 2000   # a request field longer than this (JSON) is a prompt, not an id
REQUESTS = "--requests" in sys.argv


def cells(key):
    arm = key[4:] if key.startswith("h319") else None
    if key == "v8v5":
        files = ["/weka/oe-training-default/jasonr/h306abl/textguard/launched_v8v5.tsv",
                 "/weka/olmo-3p5-post-checkpoints/jasonr/v8v5/textguard-records/agentic_v8v5.tsv"]
    else:
        files = glob.glob(f"{H319}{arm}/records/*_{key}.tsv") if arm else glob.glob(f"{ND}{key}/records/*_{key}.tsv")
    out = {}
    for f in sorted(files):
        for line in open(f):
            q = line.rstrip("\n").split("\t")
            if len(q) > 2 and q[2].startswith("01"):
                out[q[1]] = q[2]          # a later line for the same cell (a relaunch) wins
    return out


def slim(path):
    tmp = path + ".slim"
    with open(path) as src, open(tmp, "w") as dst:
        for line in src:
            row = json.loads(line)
            dst.write(json.dumps({k: v for k, v in row.items() if len(json.dumps(v)) <= KEEP}) + "\n")
    os.replace(tmp, path)


def fetch(item):
    name, exp = item
    d = CACHE + name
    if os.path.exists(d + "/.fetched"):
        return name, "cached"
    try:
        e = json.loads(subprocess.run(["beaker", "experiment", "get", exp, "--format", "json"], capture_output=True,
                                      text=True, timeout=90).stdout)[0]
        j = e["jobs"][-1]
        st = j["status"]
        if st.get("exitCode") != 0 or not st.get("finalized"):
            return name, "not finished" if "exited" not in st else f"exit {st.get('exitCode')}"
        ds = (j.get("result") or {}).get("beaker") or j["execution"]["result"]["beaker"]
        os.makedirs(d, exist_ok=True)
        listing = subprocess.run(["beaker", "dataset", "ls", ds], capture_output=True, text=True, timeout=120).stdout
        tops = {line.split()[0].split("/")[0] for line in listing.splitlines()[1:] if line.strip()}
        want = [t for t in tops if t in ("metrics.json", "predictions") + (("requests",) if REQUESTS else ())
                or t.endswith("_results.json")]
        for t in want:
            r = subprocess.run(["beaker", "dataset", "fetch", ds, "--prefix", t, "--output", d], capture_output=True,
                               text=True, timeout=3000)
            if r.returncode != 0:
                return name, f"fetch {t} failed: {r.stderr.strip()[-120:]}"
        for f in glob.glob(d + "/requests/**/*.jsonl", recursive=True):
            slim(f)
        open(d + "/.fetched", "w").write(ds + "\n")
        return name, "fetched"
    except Exception as x:   # one cell's failure must not hide the others
        return name, f"error {type(x).__name__}: {str(x)[:120]}"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6
    if "--workers" in sys.argv:
        args.remove(str(workers))
    for key in args:
        c = cells(key)
        if not c:
            sys.exit(f"{key}: no record files")
        res = dict(cf.ThreadPoolExecutor(workers).map(fetch, c.items()))
        tally = {}
        for v in res.values():
            tally[v.split(":")[0] if v.startswith("error") else v] = tally.get(v.split(":")[0] if v.startswith("error") else v, 0) + 1
        print(f"{key}: {len(c)} cells {tally}")
        for n, v in sorted(res.items()):
            if v not in ("cached", "fetched"):
                print(f"  {n}: {v}")


if __name__ == "__main__":
    main()
