#!/usr/bin/env python3
"""Exit with one "CHANGE: ..." line per new event among the things the new-data plan waits on; else "NO-CHANGE ...".

  python3 -I watch_runs.py CONFIG.json STATE.json [--max-hours 6] [--sleep 600] [--once]

CONFIG (all keys optional):
  runs:    [{"label": "H323", "jobset": "...", "wandb": "<run name>", "pods": 64}]   our TPU runs: terminal state,
           pods not all Running or restarted, W&B stalled (no update for stall_min minutes) or ended
  slices:  ["8x8x8"]                      report when a slice has no Running pod, and when it is busy again (by whom)
  chains:  ["h321s1"]                     export+eval chain drivers: FAILED lines, TEXT-ALL-SUBMITTED, driver gone early
  jobs:    [{"label": "...", "file": "...", "expect": 11}]   Beaker job lists (vision "<model> <tag> <id> ..." lines or
           text "<time>\t<name>\t<id>" lines): reported once when the file has `expect` jobs and all have finished
  issues:  [2113, 2115]                   ledger issues: a new comment
  stall_min: 40
STATE remembers what was already reported, so the watcher can be started again without repeating itself.
Nothing here changes anything: it only reads (kubectl get, beaker experiment get, gh, W&B's API with the key in ~/.netrc).
"""
import json, os, re, subprocess, sys, time

REPO = "allenai/olmo-post-training-ledger"
K = ["kubectl", "--context", "gke_ai2-olmo_us-central2-b_gke-tpu-v4", "-n", "olmo"]
CHAIN_ROOT = "/weka/olmo-3p5-post-checkpoints/jasonr/v8nd/"


def sh(cmd, timeout=90, **kw):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)
        return p.returncode, p.stdout, p.stderr
    except Exception as e:  # timeout, missing binary
        return 99, "", str(e)


def wandb(run):
    q = {"query": 'query { project(name:"olmo35-maxtext", entityName:"ai2-llm") { run(name:"%s") { state summaryMetrics } } }' % run}
    rc, out, _ = sh(["curl", "-s", "--netrc", "-A", "run-status-check", "-H", "Content-Type: application/json",
                     "-d", json.dumps(q), "https://api.wandb.ai/graphql"], timeout=60)
    try:
        r = json.loads(out)["data"]["project"]["run"]
        s = json.loads(r.get("summaryMetrics") or "{}")
        return r["state"], int(s["_step"]), int((time.time() - float(s["_timestamp"])) / 60)
    except Exception:
        return "unknown", -1, -1


def job_state(i):
    rc, out, _ = sh(["beaker", "experiment", "get", i, "--format", "json"], timeout=60)
    try:
        d = json.loads(out)
        e = d[0] if isinstance(d, list) else d
        j = (e.get("jobs") or [{}])[-1].get("status", {})
        if j.get("exited"):
            return "exit=%s" % j.get("exitCode")
        return "canceled" if j.get("canceled") else ("running" if j.get("started") else "queued")
    except Exception:
        return "unknown"


def job_lines(path):
    """[(name, id)] for every line holding a Beaker experiment id; lines starting with # are skipped."""
    out = []
    try:
        for line in open(path):
            if line.startswith("#"):
                continue
            t = re.split(r"[\t ]+", line.strip())
            ids = [x for x in t if re.fullmatch(r"01[A-Z0-9]{24}", x)]
            if not ids:
                continue
            k = t.index(ids[0])
            out.append((t[k - 1] if k else ids[0], ids[0]))
    except OSError:
        pass
    return out


def main():
    cfg = json.load(open(sys.argv[1]))
    state_path = sys.argv[2]
    a = sys.argv[3:]
    max_hours = float(a[a.index("--max-hours") + 1]) if "--max-hours" in a else 6.0
    pause = int(a[a.index("--sleep") + 1]) if "--sleep" in a else 600
    st = json.load(open(state_path)) if os.path.exists(state_path) else {}
    st.setdefault("reported", [])
    st.setdefault("finished", {})
    st.setdefault("issues", {})
    st.setdefault("slice_busy", {})
    end = time.time() + max_hours * 3600
    passes = 0
    summary = ""
    while True:
        ev, notes = [], []

        def once(key, text):
            if key not in st["reported"]:
                st["reported"].append(key)
                ev.append(text)

        # cluster: one pods listing serves the runs and the slices
        rc, out, err = sh(K + ["get", "pods", "-o", "json"], timeout=120)
        pods = None
        if rc == 0:
            try:
                pods = json.loads(out)["items"]
            except Exception:
                rc = 98
        if pods is None:
            why = re.search(r"Reauthentication failed|Unauthorized|timed out|i/o timeout|connection refused|no such host", err or "")
            once("cluster:unreadable", "cluster not readable (%s): run and slice states unknown; the cloud login may have expired" % (why.group(0) if why else "rc=%d" % rc))
            notes.append("cluster unreadable")
        else:
            if "cluster:unreadable" in st["reported"]:
                st["reported"].remove("cluster:unreadable")
                ev.append("cluster readable again")
            by_js, by_slice = {}, {}
            for p in pods:
                js = p["metadata"].get("labels", {}).get("jobset.sigs.k8s.io/jobset-name", "?")
                ph = p.get("status", {}).get("phase", "?")
                rs = sum(c.get("restartCount", 0) for c in p.get("status", {}).get("containerStatuses", []) or [])
                d = by_js.setdefault(js, {"phases": {}, "restarts": 0})
                d["phases"][ph] = d["phases"].get(ph, 0) + 1
                d["restarts"] += rs
                if ph == "Running":
                    topo = p["spec"].get("nodeSelector", {}).get("cloud.google.com/gke-tpu-topology", "?")
                    by_slice.setdefault(topo, {}).setdefault(js, 0)
                    by_slice[topo][js] += 1
            for r in cfg.get("runs", []):
                L, js = r["label"], r["jobset"]
                rc2, out2, _ = sh(K + ["get", "jobset", js, "-o", "json"], timeout=60)
                cond = ""
                if rc2 == 0:
                    try:
                        cond = " ".join(c["type"] for c in json.loads(out2).get("status", {}).get("conditions", []) if c.get("status") == "True")
                    except Exception:
                        pass
                elif "NotFound" in (_ or ""):
                    once("run:%s:gone" % L, "%s: JobSet %s no longer exists" % (L, js))
                    continue
                d = by_js.get(js, {"phases": {}, "restarts": 0})
                ps = " ".join("%s=%d" % kv for kv in sorted(d["phases"].items())) + " restarts=%d" % d["restarts"]
                if "Completed" in cond or "Failed" in cond:
                    once("run:%s:terminal" % L, "%s: JobSet is %s (pods: %s)" % (L, cond.strip(), ps))
                elif d["phases"].get("Running", 0) != r.get("pods") or d["restarts"]:
                    once("run:%s:pods:%s" % (L, ps), "%s: pods are not all Running or restarted: %s" % (L, ps))
                notes.append("%s %s%s" % (L, ps, " [" + cond.strip() + "]" if cond.strip() else ""))
            for s in cfg.get("slices", []):
                users = by_slice.get(s, {})
                was = st["slice_busy"].get(s)
                now = ",".join(sorted(users)) if users else ""
                if was is None:
                    st["slice_busy"][s] = now
                    if not now:
                        ev.append("slice %s is free" % s)
                elif now != was:
                    st["slice_busy"][s] = now
                    ev.append("slice %s is free (was: %s)" % (s, was) if not now else "slice %s is now used by %s (was: %s)" % (s, now, was or "free"))
                notes.append("%s:%s" % (s, now or "free"))
        # W&B: the only stall check, and the only view of a run while the cluster is not readable
        for r in cfg.get("runs", []):
            if not r.get("wandb") or "run:%s:terminal" % r["label"] in st["reported"]:
                continue
            w, step, age = wandb(r["wandb"])
            if w in ("finished", "failed", "crashed", "killed"):
                once("run:%s:wandb:%s" % (r["label"], w), "%s: W&B says the run is %s at step %d" % (r["label"], w, step))
            elif w == "running" and age > cfg.get("stall_min", 40):
                once("run:%s:stall:%d" % (r["label"], step), "%s looks stalled: W&B's last update is step %d, %d min ago" % (r["label"], step, age))
            notes.append("%s wandb %s step %d" % (r["label"], w, step))
        for key in cfg.get("chains", []):
            log = CHAIN_ROOT + key + "/logs/go.log"
            try:
                lines = open(log).read().splitlines()
            except OSError:
                lines = []
            for ln in lines:
                if " FAILED: " in ln:
                    once("chain:%s:%s" % (key, ln[:60]), "chain %s: %s" % (key, ln[:220]))
            done = any("TEXT-ALL-SUBMITTED" in ln for ln in lines)
            if done:
                once("chain:%s:submitted" % key, "chain %s: every text cell is submitted (the driver is no longer needed)" % key)
            alive = sh(["pgrep", "-f", "go.sh %s --run" % key])[0] == 0
            if not alive and not done:
                once("chain:%s:dead:%d" % (key, len(lines)), "chain %s: its driver is not running and the text cells are not all submitted (last line: %s)" % (key, lines[-1][:160] if lines else "none"))
            notes.append("chain %s %s" % (key, "submitted" if done else ("driver up" if alive else "driver DOWN")))
        if passes % max(1, cfg.get("jobs_every", 3)) == 0:
            for j in cfg.get("jobs", []):
                L = j["label"]
                if "jobs:%s" % L in st["reported"]:
                    continue
                rows = job_lines(j["file"])
                left, bad = 0, []
                for name, i in rows:
                    s = st["finished"].get(i)
                    if s is None:
                        s = job_state(i)
                        if s.startswith("exit=") or s == "canceled":
                            st["finished"][i] = s
                    if s == "exit=0":
                        continue
                    if s.startswith("exit=") or s == "canceled":
                        bad.append("%s:%s" % (name, s))
                    else:
                        left += 1
                if len(rows) >= j.get("expect", 1) and left == 0:
                    once("jobs:%s" % L, "eval jobs %s: all %d finished%s" % (L, len(rows), " (not ok: %s)" % ", ".join(bad) if bad else ""))
                for b in bad:
                    once("jobs:%s:bad:%s" % (L, b), "eval jobs %s: %s" % (L, b))
                notes.append("%s %d/%d done" % (L, len(rows) - left, max(len(rows), j.get("expect", 0))))
        for n in cfg.get("issues", []):
            rc3, out3, _ = sh(["gh", "issue", "view", str(n), "--repo", REPO, "--json", "comments", "--jq", ".comments|length"], timeout=60)
            if rc3 == 0 and out3.strip().isdigit():
                c = int(out3)
                was = st["issues"].get(str(n))
                st["issues"][str(n)] = c
                if was is not None and c > was:
                    ev.append("ledger issue #%d has %d new comment(s)" % (n, c - was))
        json.dump(st, open(state_path + ".tmp", "w"), indent=1)
        os.replace(state_path + ".tmp", state_path)
        summary = "; ".join(notes)
        if ev:
            for e in ev:
                print("CHANGE: " + e)
            print("state: " + summary)
            return
        passes += 1
        if "--once" in a or time.time() + pause > end:
            break
        time.sleep(pause)
    print("NO-CHANGE after %.1fh: %s" % (max_hours, summary))


if __name__ == "__main__":
    main()
