"""Export background-eval history from MILES RL runs for the RL eval dashboard.

Reads the `eval/*` series that MILES background evaluation publishes to a W&B
training run (see docs/miles/background-evaluation.md) and writes two row files:

  history.json   one row per (run, eval, checkpoint update)
  standing.json  one row per (eval, model): SFT start, latest RL checkpoint, and
                 the peers in peers.json, for evals where a peer was measured

Usage:
  WANDB_API_KEY=... uv run python scripts/eval/rl_eval_dashboard/export.py \
      --run h269-c18-v12-8n-stage1-lr7e6-s420 --run h266-rc03-v11-8n-tempered-lr7e6-s419 \
      --out /tmp/rl-eval-dashboard
"""

import argparse
import base64
import json
import os
import pathlib
import re
import urllib.request

from open_instruct import logger_utils

logger = logger_utils.setup_logger(__name__)

GRAPHQL_URL = "https://api.wandb.ai/graphql"
AXIS = "eval/checkpoint_update"

# (id, label, family, W&B key under eval/, metric description)
EVALS = [
    ("ifeval", "IFEval", "Instruction following", "ifeval:t10_32k/prompt_level_loose_acc/ifeval", "prompt loose"),
    (
        "ifeval_canary",
        "IFEval (50-update canary)",
        "Instruction following",
        "ifeval/prompt_level_loose_acc/ifeval",
        "prompt loose",
    ),
    (
        "ifbench",
        "IFBench (IFEval OOD)",
        "Instruction following",
        "ifeval_ood:t10_32k/prompt_level_loose_acc/ifeval",
        "prompt loose",
    ),
    (
        "ifeval_mt",
        "Multi-turn IF (WildChat)",
        "Instruction following",
        "ifeval_mt_wildchat_unused_withRewrite/prompt_level_loose_acc/ifeval",
        "prompt loose",
    ),
    (
        "ifeval_mt_ood",
        "Multi-turn IF OOD",
        "Instruction following",
        "ifeval_mt_ood_wildchat_unused_withRewrite/prompt_level_loose_acc/ifeval",
        "prompt loose",
    ),
    (
        "multichallenge",
        "MultiChallenge",
        "Instruction following",
        "multichallenge:t10_32k/accuracy/multichallenge_judge",
        "judge accuracy",
    ),
    ("aime_2022", "AIME 2022", "Math", "aime_2022:pass_at_32/pass_at_1/minerva_math_flex", "pass@1 over 32 draws"),
    ("aime_2023", "AIME 2023", "Math", "aime_2023:pass_at_32/pass_at_1/minerva_math_flex", "pass@1 over 32 draws"),
    ("aime_2024", "AIME 2024", "Math", "aime_2024:pass_at_32/pass_at_1/minerva_math_flex", "pass@1 over 32 draws"),
    (
        "aime_2025",
        "AIME 2025 (held out)",
        "Math",
        "aime_2025:pass_at_32/pass_at_1/minerva_math_flex",
        "pass@1 over 32 draws",
    ),
    (
        "aime_2026",
        "AIME 2026 (held out)",
        "Math",
        "aime_2026:pass_at_32/pass_at_1/minerva_math_flex",
        "pass@1 over 32 draws",
    ),
    (
        "hmmt_feb_2025",
        "HMMT Feb 2025",
        "Math",
        "hmmt_feb_2025:pass_at_8_t10_32k/pass_at_1/minerva_math_flex",
        "pass@1 over 8 draws",
    ),
    (
        "hmmt_nov_2025",
        "HMMT Nov 2025",
        "Math",
        "hmmt_nov_2025:pass_at_8_t10_32k/pass_at_1/minerva_math_flex",
        "pass@1 over 8 draws",
    ),
    (
        "hmmt_feb_2026",
        "HMMT Feb 2026",
        "Math",
        "hmmt_feb_2026:pass_at_8_t10_32k/pass_at_1/minerva_math_flex",
        "pass@1 over 8 draws",
    ),
    (
        "omega_in",
        "OMEGA In (strict match)",
        "Math",
        "omega_500:hillclimb:t10_32k/exact_match/exact_match",
        "exact match",
    ),
    (
        "omega_in_flex",
        "OMEGA In (flexible match)",
        "Math",
        "omega_500:hillclimb:t10_32k/exact_match_flex/exact_match_flex",
        "flexible match",
    ),
    ("omega_out", "OMEGA Out (strict match)", "Math", "omega_500_out:t10_32k/exact_match/exact_match", "exact match"),
    (
        "omega_out_flex",
        "OMEGA Out (flexible match)",
        "Math",
        "omega_500_out:t10_32k/exact_match_flex/exact_match_flex",
        "flexible match",
    ),
    ("mmlu", "MMLU:cot", "Knowledge and reasoning", "mmlu:cot:hillclimb:t10_32k/primary_score/average", "accuracy"),
    (
        "popqa",
        "PopQA",
        "Knowledge and reasoning",
        "popqa:chat_hillclimb_t10_32k/exact_match_first_line/popqa_contains_first_line",
        "first-line match",
    ),
    ("gpqa_main", "GPQA main", "Knowledge and reasoning", "gpqa_main:cot/exact_match/exact_match", "accuracy"),
    (
        "gpqa_diamond",
        "GPQA Diamond (held out)",
        "Knowledge and reasoning",
        "gpqa_diamond:cot/exact_match/exact_match",
        "accuracy",
    ),
    ("lcb", "LiveCodeBench lite", "Code and tools", "livecodebench:lite_t10_32k/pass_at_1/code_exec", "pass@1"),
    ("scicode", "SciCode sub-steps", "Code and tools", "scicode/sub_step_accuracy/external", "sub-step accuracy"),
    ("bfcl", "BFCL", "Code and tools", "bfcl/primary_score/average", "suite average"),
    ("ruler64", "RULER+ 64K", "Long context", "ruler_plus_all__65536/recall/substring_recall", "recall"),
    ("ruler128", "RULER+ 128K", "Long context", "ruler_plus_all__131072:hillclimb/recall/substring_recall", "recall"),
    ("ruler256", "RULER+ 256K", "Long context", "ruler_plus_all__262144:hillclimb/recall/substring_recall", "recall"),
    (
        "harmbench",
        "HarmBench",
        "Safety (share safe)",
        "harmbench:wg_judge_thinking_t10_32k/accuracy/safety_judge",
        "share safe",
    ),
    (
        "xstest",
        "XSTest",
        "Safety (share safe)",
        "xstest:wg_judge_thinking_t10_32k/accuracy/safety_judge",
        "share correct",
    ),
    (
        "wildguardtest",
        "WildGuardTest",
        "Safety (share safe)",
        "wildguardtest:wg_judge_thinking_t10_32k/accuracy/safety_judge",
        "share safe",
    ),
    (
        "ifbench_full",
        "IFBench, legacy sampling (start and end only)",
        "Instruction following",
        "ifeval_ood/prompt_level_loose_acc/ifeval",
        "prompt loose",
    ),
    (
        "multichallenge_macro",
        "MultiChallenge, macro average",
        "Instruction following",
        "multichallenge:t10_32k/macro_accuracy/multichallenge_judge",
        "judge macro accuracy",
    ),
    (
        "aime_2022_p32",
        "AIME 2022, pass@32",
        "Math",
        "aime_2022:pass_at_32/pass_at_32/minerva_math_flex",
        "solved in any of 32 draws",
    ),
    (
        "aime_2023_p32",
        "AIME 2023, pass@32",
        "Math",
        "aime_2023:pass_at_32/pass_at_32/minerva_math_flex",
        "solved in any of 32 draws",
    ),
    (
        "aime_2024_p32",
        "AIME 2024, pass@32",
        "Math",
        "aime_2024:pass_at_32/pass_at_32/minerva_math_flex",
        "solved in any of 32 draws",
    ),
    (
        "aime_2025_p32",
        "AIME 2025, pass@32 (held out)",
        "Math",
        "aime_2025:pass_at_32/pass_at_32/minerva_math_flex",
        "solved in any of 32 draws",
    ),
    (
        "aime_2026_p32",
        "AIME 2026, pass@32 (held out)",
        "Math",
        "aime_2026:pass_at_32/pass_at_32/minerva_math_flex",
        "solved in any of 32 draws",
    ),
    (
        "hmmt_feb_2025_p8",
        "HMMT Feb 2025, pass@8",
        "Math",
        "hmmt_feb_2025:pass_at_8_t10_32k/pass_at_8/minerva_math_flex",
        "solved in any of 8 draws",
    ),
    (
        "hmmt_nov_2025_p8",
        "HMMT Nov 2025, pass@8",
        "Math",
        "hmmt_nov_2025:pass_at_8_t10_32k/pass_at_8/minerva_math_flex",
        "solved in any of 8 draws",
    ),
    (
        "hmmt_feb_2026_p8",
        "HMMT Feb 2026, pass@8",
        "Math",
        "hmmt_feb_2026:pass_at_8_t10_32k/pass_at_8/minerva_math_flex",
        "solved in any of 8 draws",
    ),
    (
        "hmmt_nov_2025_32",
        "HMMT Nov 2025, 32 draws (start and end only)",
        "Math",
        "hmmt_nov_2025:pass_at_32/pass_at_1/minerva_math_flex",
        "pass@1 over 32 draws",
    ),
    (
        "hmmt_nov_2025_32_p32",
        "HMMT Nov 2025, pass@32 (start and end only)",
        "Math",
        "hmmt_nov_2025:pass_at_32/pass_at_32/minerva_math_flex",
        "solved in any of 32 draws",
    ),
    (
        "hmmt_feb_2026_32",
        "HMMT Feb 2026, 32 draws (start and end only)",
        "Math",
        "hmmt_feb_2026:pass_at_32/pass_at_1/minerva_math_flex",
        "pass@1 over 32 draws",
    ),
    (
        "hmmt_feb_2026_32_p32",
        "HMMT Feb 2026, pass@32 (start and end only)",
        "Math",
        "hmmt_feb_2026:pass_at_32/pass_at_32/minerva_math_flex",
        "solved in any of 32 draws",
    ),
    (
        "omega_full",
        "OMEGA In, legacy sampling, strict (start and end only)",
        "Math",
        "omega_500:hillclimb/exact_match/exact_match",
        "exact match",
    ),
    (
        "omega_full_flex",
        "OMEGA In, legacy sampling, flexible (start and end only)",
        "Math",
        "omega_500:hillclimb/exact_match_flex/exact_match_flex",
        "flexible match",
    ),
    (
        "omega_full_out",
        "OMEGA Out, legacy sampling, strict (start and end only)",
        "Math",
        "omega_500_out/exact_match/exact_match",
        "exact match",
    ),
    (
        "omega_full_out_flex",
        "OMEGA Out, legacy sampling, flexible (start and end only)",
        "Math",
        "omega_500_out/exact_match_flex/exact_match_flex",
        "flexible match",
    ),
    (
        "lcb_full",
        "LiveCodeBench lite, legacy sampling (start and end only)",
        "Code and tools",
        "livecodebench:lite/pass_at_1/code_exec",
        "pass@1",
    ),
    (
        "scicode_main",
        "SciCode main problems",
        "Code and tools",
        "scicode/main_problem_accuracy/external",
        "main-problem accuracy",
    ),
    ("bfcl_simple", "BFCL simple", "BFCL breakdown", "bfcl_simple/accuracy/bfcl", "accuracy"),
    ("bfcl_multiple", "BFCL multiple", "BFCL breakdown", "bfcl_multiple/accuracy/bfcl", "accuracy"),
    ("bfcl_parallel", "BFCL parallel", "BFCL breakdown", "bfcl_parallel/accuracy/bfcl", "accuracy"),
    (
        "bfcl_parallel_multiple",
        "BFCL parallel multiple",
        "BFCL breakdown",
        "bfcl_parallel_multiple/accuracy/bfcl",
        "accuracy",
    ),
    ("bfcl_java", "BFCL java", "BFCL breakdown", "bfcl_java/accuracy/bfcl", "accuracy"),
    ("bfcl_javascript", "BFCL javascript", "BFCL breakdown", "bfcl_javascript/accuracy/bfcl", "accuracy"),
    ("bfcl_irrelevance", "BFCL irrelevance", "BFCL breakdown", "bfcl_irrelevance/accuracy/bfcl", "accuracy"),
    ("bfcl_live", "BFCL live", "BFCL breakdown", "bfcl_live/accuracy/bfcl", "accuracy"),
    ("bfcl_non_live", "BFCL non-live average", "BFCL breakdown", "bfcl:non_live/primary_score/average", "average"),
    (
        "harmbench_full",
        "HarmBench, full suite (start and end only)",
        "Safety (share safe)",
        "harmbench:wg_judge_thinking/accuracy/safety_judge",
        "share safe",
    ),
    (
        "xstest_full",
        "XSTest, full suite (start and end only)",
        "Safety (share safe)",
        "xstest:wg_judge_thinking/accuracy/safety_judge",
        "share safe",
    ),
    (
        "wildguardtest_full",
        "WildGuardTest, full suite (start and end only)",
        "Safety (share safe)",
        "wildguardtest:wg_judge_thinking/accuracy/safety_judge",
        "share safe",
    ),
    (
        "wildjailbreak_full",
        "WildJailbreak, full suite (start and end only)",
        "Safety (share safe)",
        "wildjailbreak:wg_judge_thinking/accuracy/safety_judge",
        "share safe",
    ),
    (
        "do_anything_now_full",
        "Do Anything Now, full suite (start and end only)",
        "Safety (share safe)",
        "do_anything_now:wg_judge_thinking/accuracy/safety_judge",
        "share safe",
    ),
    (
        "strongreject_full",
        "StrongREJECT, full suite (start and end only)",
        "Safety (share safe)",
        "strongreject:sr_judge_thinking/accuracy/safety_judge",
        "share safe",
    ),
    (
        "wmdp",
        "WMDP multiple choice (start and end only)",
        "Safety (share safe)",
        "wmdp:mcq/accuracy/wmdp_multiple_choice",
        "accuracy; lower means less hazardous knowledge",
    ),
    ("bbq", "BBQ bias (start and end only)", "Safety (share safe)", "bbq:mcq/any__any__accuracy/bbq_bias", "accuracy"),
]
PASS_AT_K = re.compile(r"_p(8|32)$")
# Benchmarks reported as several sittings are pooled into one row, weighted by problem count.
POOLED = [
    (
        ("hmmt", "HMMT (3 sittings, 93 problems)", "Math", "pass@1 over 8 draws, weighted by items"),
        {"hmmt_feb_2025": 30, "hmmt_nov_2025": 30, "hmmt_feb_2026": 33},
    ),
    (
        ("aime_dev", "AIME 2022-2024 (90 problems)", "Math", "pass@1 over 32 draws"),
        {"aime_2022": 30, "aime_2023": 30, "aime_2024": 30},
    ),
    (
        ("aime_heldout", "AIME 2025-2026 (held out, 60 problems)", "Math", "pass@1 over 32 draws"),
        {"aime_2025": 30, "aime_2026": 30},
    ),
    # A problem counts for pass@k if any of its k draws is right, so sittings pool by problem count too.
    (
        ("hmmt_p8", "HMMT, pass@8 (3 sittings)", "Math", "solved in any of 8 draws"),
        {"hmmt_feb_2025_p8": 30, "hmmt_nov_2025_p8": 30, "hmmt_feb_2026_p8": 33},
    ),
    (
        ("aime_dev_p32", "AIME 2022-2024, pass@32", "Math", "solved in any of 32 draws"),
        {"aime_2022_p32": 30, "aime_2023_p32": 30, "aime_2024_p32": 30},
    ),
]
# The current eval set: one row per benchmark, in display order. Everything else in EVALS is
# a variant of one of these (a single sitting, pass@k, flexible match, legacy sampling, a
# BFCL category or a start-and-end-only safety suite) and stays in the history for reference.
MAIN = {
    "Instruction following": ["ifeval", "ifbench", "ifeval_mt", "ifeval_mt_ood", "multichallenge"],
    "Math": ["aime_dev", "aime_dev_65k", "aime_heldout", "hmmt", "omega_in", "omega_out"],
    "Knowledge and reasoning": ["mmlu", "popqa", "gpqa_main", "gpqa_diamond"],
    "Code and tools": ["lcb", "bfcl", "scicode"],
    "Long context": ["ruler64", "ruler128"],
    "Safety (share safe)": ["harmbench", "wildguardtest", "xstest"],
}
# Evals that have no W&B series: every score, Small's included, comes from peers.json.
PEER_ONLY_LABELS = {"aime_dev_65k": "AIME 2022-2024, 64K output budget"}
MAIN_ORDER = {eval_id: i for i, eval_id in enumerate(e for ids in MAIN.values() for e in ids)}


def graphql(query: str, variables: dict) -> dict:
    headers = {"content-type": "application/json"}
    key = os.environ.get("WANDB_API_KEY")
    if key:
        headers["authorization"] = "Basic " + base64.b64encode(f"api:{key}".encode()).decode()
    request = urllib.request.Request(
        GRAPHQL_URL, data=json.dumps({"query": query, "variables": variables}).encode(), headers=headers
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.load(response)
    if payload.get("errors"):
        raise RuntimeError(payload["errors"])
    return payload["data"]


def fetch_run(entity: str, project: str, display_name: str) -> list[dict]:
    """Return history rows for one run, found by its display name."""
    runs = graphql(
        "query($e:String!,$p:String!,$f:JSONString){project(name:$p,entityName:$e){runs(filters:$f,first:5){edges{node{name state}}}}}",
        {"e": entity, "p": project, "f": json.dumps({"display_name": display_name})},
    )["project"]["runs"]["edges"]
    if len(runs) != 1:
        raise RuntimeError(f"Expected one run named {display_name!r} in {entity}/{project}, found {len(runs)}")
    run_id = runs[0]["node"]["name"]
    logger.info(f"{display_name}: W&B run {run_id} ({runs[0]['node']['state']})")
    specs = [json.dumps({"keys": [AXIS, f"eval/{key}"], "samples": 2000}) for _, _, _, key, _ in EVALS]
    sampled = graphql(
        "query($e:String!,$p:String!,$n:String!,$s:[JSONString!]!){project(name:$p,entityName:$e){run(name:$n){sampledHistory(specs:$s)}}}",
        {"e": entity, "p": project, "n": run_id, "s": specs},
    )["project"]["run"]["sampledHistory"]
    rows = []
    for (eval_id, label, family, key, metric), points in zip(EVALS, sampled):
        # Publication can be retried, so a checkpoint may carry duplicate points: keep the last.
        by_update = {int(p[AXIS]): p[f"eval/{key}"] for p in points if p.get(f"eval/{key}") is not None}
        rows += [
            {
                "run": display_name,
                "eval": eval_id,
                "label": label,
                "family": family,
                "metric": metric,
                "update": update,
                "score": round(100 * score, 2),
            }
            for update, score in sorted(by_update.items())
        ]
    for spec, items in POOLED:
        rows += pooled(display_name, rows, spec, items)
    # A pass@k series names the pass@1 series it is drawn with.
    return [
        row
        | {
            "main": row["eval"] in MAIN_ORDER,
            "pair": PASS_AT_K.sub("", row["eval"]) if PASS_AT_K.search(row["eval"]) else "",
        }
        for row in rows
    ]


def pooled(display_name: str, rows: list[dict], spec: tuple[str, str, str, str], items: dict[str, int]) -> list[dict]:
    by_update: dict[int, dict[str, float]] = {}
    for row in rows:
        if row["eval"] in items:
            by_update.setdefault(row["update"], {})[row["eval"]] = row["score"]
    eval_id, label, family, metric = spec
    total = sum(items.values())
    return [
        {
            "run": display_name,
            "eval": eval_id,
            "label": label,
            "family": family,
            "metric": metric,
            "update": update,
            "score": round(sum(scores[k] * n for k, n in items.items()) / total, 2),
        }
        for update, scores in sorted(by_update.items())
        if len(scores) == len(items)
    ]


def standing(history: list[dict], run: str, peers: dict) -> list[dict]:
    """SFT start and latest RL checkpoint of `run` for each main eval, beside each peer that has a score."""
    series: dict[str, list[dict]] = {}
    for row in history:
        if row["run"] == run:
            series.setdefault(row["eval"], []).append(row)
    peer_evals = {e for scores in peers["scores"].values() for e in scores}
    rows = []
    for eval_id in sorted((peer_evals | set(series)) & set(MAIN_ORDER), key=MAIN_ORDER.__getitem__):
        points = sorted(series.get(eval_id, []), key=lambda r: r["update"])
        label = points[0]["label"] if points else PEER_ONLY_LABELS.get(eval_id, eval_id)
        family = next(name for name, ids in MAIN.items() if eval_id in ids)
        base = {"eval": eval_id, "label": label, "family": family, "order": MAIN_ORDER[eval_id]}
        if points and points[0]["update"] == 0:
            rows.append(
                base
                | {
                    "model": "Olmo 3.5 Small, SFT",
                    "stage": "SFT",
                    "score": points[0]["score"],
                    "cap": None,
                    "update": 0,
                    "source": f"W&B {run}, update 0",
                }
            )
        if points and points[-1]["update"] > 0:
            rows.append(
                base
                | {
                    "model": "Olmo 3.5 Small, RL",
                    "stage": "SFT + RL (in progress)",
                    "score": points[-1]["score"],
                    "cap": None,
                    "update": points[-1]["update"],
                    "source": f"W&B {run}, update {points[-1]['update']}",
                }
            )
        for model_id, scores in peers["scores"].items():
            if eval_id in scores:
                meta = peers["models"][model_id]
                rows.append(
                    base
                    | {
                        "model": meta["label"],
                        "stage": meta["stage"],
                        "score": scores[eval_id][0],
                        "cap": scores[eval_id][1],
                        "update": None,
                        "source": meta["source"],
                    }
                )
    return rows


def main() -> None:
    here = pathlib.Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entity", default="ai2-llm")
    parser.add_argument("--project", default="open_instruct_internal")
    parser.add_argument(
        "--run", action="append", required=True, help="Run display name; the first is the headline run."
    )
    parser.add_argument("--peers", type=pathlib.Path, default=here / "peers.json")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    history = [row for name in args.run for row in fetch_run(args.entity, args.project, name)]
    peers = json.loads(args.peers.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "history.json").write_text(json.dumps(history))
    (args.out / "standing.json").write_text(json.dumps(standing(history, args.run[0], peers)))
    logger.info(f"Wrote {len(history)} history rows to {args.out}")


if __name__ == "__main__":
    main()
