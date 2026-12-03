# H269 C18 Stage-1 RL run: test-suite and budget evals

Session tooling and results for the eval comparison of `h269-c18-v12-8n-stage1-lr7e6-s420`
(Olmo 3.5 Small, RL ended at update 373) against Qwen3.6-35B-A3B, Nemotron 3.5 Lightning
30B-A3B, Olmo 3 7B Think and Olmo 3.1 32B Think. Everything ran in the `ai2/olmo-rl` Beaker
workspace on `ai2/holmes` at urgent priority. These scripts were written during one working
session and are kept for reproducibility; they are not a maintained tool.

## Files

- `results.json`: one entry per Beaker experiment (name, id, exit code, metrics, and the
  count of generations that hit the output budget). `experiment_ids.txt` lists the ids.
- `wandb_evals.json`: the run's own background-eval values at updates 0, 350 and 373.
- `collect_results.py IDS OUT.json`: rebuilds `results.json` from the Beaker result datasets.
- `cell_status.py ID...`: prints the latest job state per experiment.
- `build_sections.py`: turns `results.json` into the dashboard tables. `--md` prints the
  full table, `--gain-md` the test-suite gain table, `--cap-md` the cut-off shares and
  `--b-md` the 32K against 64K table. Without a flag it rewrites a local copy of the
  dashboard page, which is specific to the session that built it.
- `launch_small_grid.py DIR PREFIX "update|receipt task|task|max_tokens" ...`: launches
  Small checkpoints through the RL evaluator image. `DIR` must hold `evaluate_remote.py`
  (the standalone evaluation worker embedded in the run's `miles-eval-*` Beaker
  experiments; it is not in this branch) and `rc0/`, the eval receipts of the run's
  update-0 evaluation, taken from the same experiments.
- `launch_peer_grid.py DIR VERSION model=task ...`: the same path for the other models,
  with generic SGLang provider settings.
- `getpred.py OUTDIR NAME...`: downloads a cell's predictions file.
- `agentic/`: six ready-to-submit specs for SWE-bench Verified (4 draws) and TB Lite
  (2 cells) on update 373, cloned from the ledger's H269 C18 final-export cells with only
  the model path changed. They need `kevinfarhat_MODAL_TOKEN_ID` and
  `kevinfarhat_MODAL_TOKEN_SECRET` secrets in `ai2/olmo-rl`, which did not exist when
  these were written, so none has been launched.

## Settings

- Output budget 60,000 tokens (65,536 for Qwen3.6 and Nemotron on the maths, code and GPQA
  cells), or 32,768 for cells with `t32` in the name, Arena-Hard and Humanity's Last Exam.
- Small and the Olmo 3 Think models are served with a 65,536-token window; Qwen3.6 and
  Nemotron with 262,144.
- Temperature 1.0, top-p 0.95. MMLU-Pro reads a seeded sample of 72 questions per subject (the `limit` override applies per subject task, so `limit=1000` ran about 11,000 questions and those cells were stopped). The 1,008 question IDs were checked to be identical across the Small and peer cells; the score is the mean over the 14 subjects. AA-Omniscience has 600 questions and runs in full.

## Known problems

- WMDP is not reported: most of its score movement is answers the grader could not parse.
- Nemotron's SciCode run is invalid: 48 of 50 saved sub-step texts are the prompt, with no
  model code.
- OMEGA strict match penalises answers that are correct but not in the expected format;
  use `exact_match_flex`.
