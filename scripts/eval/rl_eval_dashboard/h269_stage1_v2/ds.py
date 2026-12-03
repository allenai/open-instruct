import json, sys, datetime
blobs = json.load(open('blobs.json'))
T = {"scores": ("Scores by model, eval and cap", "One row per model, eval and output-token cap from the ledger's records: score with its 95% item-bootstrap interval, cap-hit rate and items."),
     "gains": ("Score change from raising the cap", "One row per model and eval: score at 32K and at the highest cap run, the change, and 95% item-bootstrap intervals."),
     "rl": ("Update 373 minus C18 final, Test suite", "One row per Test-suite eval: update 373 and C18 final at the highest cap both ran, the difference with its 95% item-bootstrap interval, and the peers' scores."),
     "dev": ("Update 373 minus C18 final, dev and agentic evals", "One row per dev or agentic eval from H287's recorded read: both scores and the difference with its 95% item-bootstrap interval."),
     "pending": ("Update 373 runs not finished", "One row per eval and cap of update 373 that has no result yet, with its Beaker job state."),
     "published": ("Our peer scores beside published scores", "From the H291 dashboard: one row per model, benchmark and published source, our score with its interval, the published score and the difference.")}
now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
for k, (t, d) in T.items():
    json.dump({"title": t, "description": d, "fixed": True, "source": {"kind": "file", "url": "/_blob/" + blobs[k], "name": k + ".json", "format": "json"},
               "updated": {"at": now, "by": "Claude Code session, stage-1 RL test suite"}}, open(f"ds_{k}.json", "w"))
