# New image data for Small multimodal SFT on the v8 base

Scripts that turn public datasets into image sources, check them against the evals, and add them to the v5 image
mixture as a bundle. They back hypotheses H322 to H326 of the post-training ledger
(`experiments/v8-new-data/DESIGN.md` there has the design and the source table).

Everything here ran on Weka under `/weka/oe-training-default/jasonr/v8-new-data/` (`raw/`, `sources/`, `mixtures/`,
`leak/`, `runs/`). TPU pods read the same paths through a GCS FUSE mount of
`gs://midtraining-data/weka/oe-training-default/jasonr/v8-new-data`.

## Flow for one bundle

1. **Download** at a pinned revision, anonymously: `fetch_hf.py <repo> raw/<name> <glob> ...`. It writes
   `REVISION.json`. Downloaded files are data, so every script that reads them runs with `python -I`.
2. **Convert** to a prepared source (`prep_common.py` has the format): `images/`, `prepared.jsonl` in the chat-row
   format of OLMo-core's `NemotronVlDataset`, and `manifest.json` with what was dropped and why.
   - `prep_h322.py formulas|pubtabnet`, `prep_pubtables.py`, `prep_synthmix.py` (olmOCR-mix layout for
     `OlmOcrMixDataset`).
   - `prep_h323.py reachqa|sujet|cosyn|chartnet`, `prep_h323_zip.py vwi|spiqa|spiqa_captions` (`peek_parquet.py`
     prints a file's schema and first rows; `link_images.py` gives a source hard links to images another
     conversion extracted).
3. **Probe** with the training commit of OLMo-core: `probe_source.py` loads rows exactly as the mixture configures
   them and reports failed rows, mean tokens and mean loss weight per example.
4. **Quality filters**:
   - `ink_stats.py` and `drop_low_ink.py` remove blank and near-blank images whose label still has text (tables,
     formulas).
   - `flatten_alpha.py` composites transparent images onto white, in place. `NemotronVlDataset` opens an image with
     `convert("RGB")`, which drops the alpha channel, so a black diagram on a transparent background would reach
     the model black on black. Run the leak scan after it: the hashes change.
   - `drop_rows.py contrast` and `drop_rows.py blank` remove rows with a blank image or a sliver. Look at the
     borderline images before choosing the cut-off; it differs by source.
   - Look at 10 to 15 rows with their image before a source with machine-written labels gets a share.
5. **Test-leak check** against every eval image and question the ledger reads: `scan_new_sources.py`,
   `summarize_new_sources.py`, and `scan_pdf_pages.py` for PDF pages. They wrap the v5 scanner in `leakcheck/`
   (the reference index is `/weka/oe-training-default/jasonr/leakcheck/eval_ref_v2.npz`). Rows that match are
   removed from the source and counted in its manifest: `drop_rows.py leak <source> <scan dir> <name>`. For a
   source crawled from the web add `--unverified --same-question` (see the leak-check rule below).
6. **Mixture**: `make_bundle_mixture.py <spec.json> <out.json>` scales every existing source to `keep` of its
   examples and gives each new source `token_share x dose / mean_tokens` examples. The image dose, image rows and
   updates do not change.
7. **Upload** the sources and the mixture to the bucket and run `verify_bucket.py`: every file a row uses is there
   with the local size, and `prepared.jsonl` has the local checksum (md5, or crc32c for a file gsutil uploaded in
   parts: such objects have no md5). A source in the olmOCR-mix layout (no `prepared.jsonl`) is compared as a tree.
8. **Gate**: 20 updates on the 4x4x8 with the bundle's mixture (`k8s/olmo35-small-mm-sft-4x4x8-v8-h322-gate`), then
   `check_bundle_gate.py <control gate logs> <gate logs> <mixture.json> <spec.json>`. It requires the control's text
   rows and image slots, identical text-only batches, every new source built with the spec's row count on every
   loading host, no skipped rows, no new warnings, and a supervised weight that moves in the direction the two
   mixtures predict (up for a bundle of long answers, down for one of click targets). `compare_gates.py` is the
   checker of the data-order option
   (H321) and supplies the log readers.

## H322: formulas, tables and synthetic pages at 10% of image tokens

- **Mixture:** `mixtures/olmo35_small_mmsft_images_s2v5_3p0b_h322_parse10.json`, built from
  `mixtures/h322_parse10.spec.json`. sha256 `65589f31fc6cfc3b2b2adca6b53c7cd77401c78e9f9ea6b3edcbf96d1c08e0f8`.
- **Sources and rows after filters:** SynthFormulaNet 332,315; PubTabNet 125,192; PubTables-1M 122,959;
  olmOCR-synthmix 1,852 English pages of 2,179.
- **Shares of image tokens:** 4.5%, 2.5%, 2.5% and 0.5%. Existing sources keep 90%.
- **Gate:** passed on 2026-12-29 (run `jasonr-small-v8-h322-parse10-gate-4x4x8`).

## H323: coursework, charts and science figures at 10% of image tokens

- **Mixture:** `mixtures/olmo35_small_mmsft_images_s2v5_3p0b_h323_sci10.json`, built by `build_h323_spec.py` (rows
  from the manifests, means from the probes) and `make_bundle_mixture.py`. sha256
  `dc401068bba76f95fc624497f2a255a46bd423d5417532fb69137936db798704`.
- **Sources, rows after filters, share of image tokens:** VisualWebInstruct rows v5 lacks 108,847 (3.5%); ChartNet
  `core_permissive` 39,998 (1.8%); SPIQA figures with the authors' captions 234,204 (1.8%); CoSyn `graphic` 26,968
  (1.2%), `circuit` 10,470 (0.5%), `nutrition` 6,925 (0.4%); Sujet-Finance 9,212 (0.5%); ReachQA 3,249 (0.3%).
  Existing sources keep 90%. The eight take 20.2% of the image loss.
- **Not used:** MMSci (its download no longer exists), SynthChartNet (charts without readable values), and SPIQA's
  machine-written questions and answers (6 of 14 checked answers contradict their figure).
- **Transparent images:** 31,554 VisualWebInstruct images and 200 ChartNet images were composited onto white.
- **Gate:** passed on 2026-12-30 (run `jasonr-small-v8-h323-sci10-gate-4x4x8`,
  `k8s/olmo35-small-mm-sft-4x4x8-v8-h323-gate`).

## H324: screens, multi-page documents and captions at 10% of image tokens (no-harm read)

- **Mixture:** `mixtures/olmo35_small_mmsft_images_s2v5_3p0b_h324_extras10.json`, built by `build_h324_spec.py` and
  `make_bundle_mixture.py`. sha256 `ea2b37b92484283cd86de1aea0f13e3b6a6642fa829e180f0db9b6964b0b47cf`.
- **Sources, rows after filters, share of image tokens** (`prep_h324.py`; `fetch_list.sh` for the files that are
  not on Hugging Face): Docmatix documents of two to four pages 43,093 (4.4%); GroundCUA click targets 50,339
  screenshots (2.5%); MolmoWebMix2-VQA screenshot questions 70,563 (1.8%); MolmoWebMix2-Grounding click targets
  40,383 (0.8%); DOCCI descriptions 9,647 (0.5%). Existing sources keep 90%. The five take 5.4% of the image loss.
- **Click targets** are answered in the trainer's point form, `<points coords="1 1 XXX YYY">label</points>`, are cut
  into up to 24 crops every time and weight their answers at 0.2, the settings of v5's `gui_syn_points`
  (`probe_source.py` takes the weight as a fourth field).
- **Not used:** Leopard-Instruct (`tat_dqa` rows are one page as an overview and four crops, not multi-page documents;
  `dude`'s model-written reasoning argues against the dataset's answer in 1 of 2 rows read), M4-Instruct (licence check not done), MolmoWeb-SyntheticGround
  (MolmoWebMix2-Grounding is its judged sample).
- **Test-leak check:** 2 MolmoWebMix2-VQA screenshots are ScreenSpot-v2 test screenshots and 11 Docmatix documents
  share a page with olmOCR-Bench; all removed. Docmatix pages come from crawled PDFs, so its 4,939 rows with an
  unverifiable match are removed too; screenshots and DOCCI's photographs were made by the datasets' builders, so
  theirs are kept.
- **Transparent images:** 1 GroundCUA and 31 MolmoWebMix2-VQA screenshots were composited onto white.
- **Gate:** passed on 2026-12-30 (run `jasonr-small-v8-h324-extras10-gate-4x4x8`,
  `k8s/olmo35-small-mm-sft-4x4x8-v8-h324-gate`). This bundle lowers the supervised weight per image row (5,457
  against the control's 5,738), which is what made the checker's last check follow the predicted sign.

## H325: real-scene counting and pointing at 7.1% of image tokens

- **Mixture:** `mixtures/olmo35_small_mmsft_images_s2v5_3p0b_h325_count7.json`, built by `build_h325_spec.py` and
  `make_bundle_mixture.py`. sha256 `f2cbd0b866845f2f51b18cd880059d47bbac93a5a039e0562e14aad525eb0c55`.
- **Sources, rows, share of image tokens:** counting questions generated from Open Images V7 training boxes, 63,598
  images with 69,159 questions (6.05%, two passes); `allenai/pixmo-point-explanations`, 16,546 rows (1.05%, one
  pass; `prep_h325.py`). Existing sources keep 92.9%. The two take 2.8% of the image loss. The shares follow from
  passes (`build_h325_spec.py`): at 10% every counting image would come up three times.
- **The counting set is written in PixMo-Count v2's on-disk form** and read by v5's own `pixmo_count_v2` source
  config with only `dataset_path` changed: same prompts, both styles (count with points, pointing only), answers
  weighted 0.2. Nothing in the trainer changes.
- **Open Images' boxes are often not exhaustive,** so every question is checked against a detector. In a first draw,
  an Objects365 detector found an unboxed object of the class in 34% of the questions at a score of 0.5 or more
  (people, cars and chairs about 45%), and most of the flags viewed were real. Only classes the detector
  demonstrably sees are used (168), and only questions where it finds no extra object.
- **Build,** in order. The rule files (`rules.json`, class lists, detector class map) and their checksums are in the
  ledger, `experiments/h325/build/`; the scripts expect them in `<build>/rules` beside `<build>/work`.
  1. `oi_count_pairs.py`, `oi_mask_points.py`, `oi_count_labels.py`: one row per (image, class) with its boxes'
     attributes; the innermost pixel of every Open Images instance mask; the plural label of every class.
  2. `oi_count_select.py candidates`: eligible questions in a fixed hash order, with class caps.
  3. `oi_count_fetch_images.sh`: the candidate images from the CVDF mirror.
  4. `oi_count_detect.py` (GPU): D-FINE detections on every candidate image. `oi_count_completeness.py`: matches
     them to the annotated boxes; a detection that matches no box flags the question.
  5. `oi_count_select.py final`: drops flagged questions, applies the per-count targets and class caps, and adds
     zero-count questions for classes a person verified absent and the detector does not see.
  6. `oi_sam2_points.py` (GPU): one on-object point for each box without an Open Images mask (SAM 2.1 hiera-large
     prompted with the box; the point is the mask pixel farthest from the mask's edge).
  7. `oi_count_write.py`: checks every image (RGB JPEG, no EXIF rotation) and writes the dataset, `manifest.json`
     and `attribution.csv`. Run it first with `--placeholder` to give the leak scan a set to read, then with
     `--drop <leak list>`.
  - Looking at rows: `oi_count_view.py` (written rows with their points), `oi_count_view_extras.py` (annotated
    boxes and the detector's extra objects). The measurements the rules were chosen from: `oi_count_explore.py`,
    `oi_point_candidates.py`, `oi_point_in_mask.py`.
- **Test-leak check:** 589 counting images are left out: 244 share an image with a benchmark (182 with TextVQA's
  validation set, which was built from Open Images), 1 probably does, 344 have a match that cannot be verified. Of
  the point explanations, 1,252 rows are left out (24 share a benchmark image, 4 probably do, 428 unverifiable, 796
  repeat a benchmark question on another image).
- **Bucket:** `verify_bucket.py` compares a saved dataset beside its `images/` tree as a whole tree.
- **Gate:** passed on 2027-01-01 (run `jasonr-small-v8-h325-count7-gate-4x4x8`,
  `k8s/olmo35-small-mm-sft-4x4x8-v8-h325-gate`). `check_bundle_gate.py` knows a generated set read by the
  PixMo-Count loader: it expects the loader's own line with the set's path and image count. The bundle lowers the
  supervised weight per image row (5,486 against the control's 5,738).

## Launching a bundle run

`render_bundle_run.py <slice manifest> <recipe manifest> <out.yaml> <hypothesis> <arm> <mixture path>` writes the
production manifest of a bundle from the control's two manifests in the ledger (`experiments/h319/renders/`): the
recipe arguments of the control arm, the slice of the chosen manifest, the bundle's mixture and the `v8-new-data`
mount. It prints the diff against the slice manifest; nothing else may differ.

## Leak-check rule

- **Same image:** the md5 of the 256x256 RGB resize is equal.
- **Near-duplicate:** dHash distance of 4 bits or less, and the 32x32 thumbnails differ by a mean of 1.5 grey levels
  or less and by no more than 0.2 of the eval image's contrast.
- **Document pages:** matched by aspect ratio and thumbnail difference.
- **Probable:** thumbnail difference above 1.5 and up to 6 (2.5 for pages). These are looked at by eye.
- **Blank eval images** (contrast under 0.5) are never counted.
- **Same question:** the normalized question text is equal on a matched image.
- **Benchmark images without a thumbnail.** The older part of the reference list (MMMU's other splits, MathVision,
  PathVQA, VQA-RAD, BLINK) holds only md5 and dHash, so a dHash match against it can be neither confirmed nor ruled
  out. For a source crawled from the web such rows are dropped (`drop_rows.py leak --unverified`), and so are rows
  that ask a question a benchmark asks on an image that did not match (`--same-question`). For synthetic and arXiv
  sources they are false alarms and stay, and so they are for images a dataset's builders made themselves
  (screenshots they recorded, photographs they took).

## Benchmarks reported beside the 18-benchmark suite

H322 to H325 also report CharXiv, MathVista, OmniDocBench and the screen suite (ScreenSpot-v2, ScreenSpot-Pro,
OSWorld-G). `launch_vision_extras_24c.sh <model tag> <olmo-core-export dir> <jobs file> [--dry-run]` submits them as
four Beaker jobs with the provider settings of the 24-crop suite (24 crops, `prompt_format=olmo35`,
`thinking=generate`, the same OLMo-core commit).

- **olmo-eval:** branch `jasonr/v8-sft-eval-screens`, which is the 24-crop suite's commit (`8b69140e`) plus the two
  commits that add the screen tasks and one that fixes CharXiv's reasoning grader (below). The provider code is
  unchanged.
- **Priority:** `urgent` by default since 2027-01-01. The eval cluster's queue is all `urgent` work, and the jobs
  sent at `high` on 2026-12-31 had not started 26 hours later. A run's own suite is submitted before these, so it
  still queues ahead of them.
- **Judges:** CharXiv is graded by `gpt-4o-2024-08-06` and needs the OpenAI secret (`OPENAI_SECRET`, a Beaker secret
  name). MathVista runs as `math_vista:offline` (letter matching and number parsing, no API): the default task
  extracts answers with `gpt-4-0613`, which OpenAI has retired, and v5's first baseline job therefore scored 611 of
  1,000 answers as errors (reported 21.6, not a score). `rescore_mathvista_offline.py LABEL PREDICTIONS.jsonl` applies
  the offline scorer to answers a job already saved (v5: 56.7). `pair_margins.py` flags any read with scoring errors
  on more than 1% of its answers as not a score.
- **CharXiv's token budget:** CharXiv runs at the suite's reasoning settings (16,384 new tokens, T 0.6,
  top-p 0.95, as `cot_mmmu`). At the default of 1,024 tokens the model's reasoning is cut off before an answer: on
  v5's first baseline job 574 of 1,000 reasoning answers and 821 of 4,000 descriptive ones were cut (reported 23.6 and
  77.8). A low score on a benchmark whose prompt makes the model reason is a reason to look at answer lengths first.
- **CharXiv: the reasoning split only.** The `charxiv` tag runs `charxiv_reasoning` (1,000 questions, about 3 h on 8
  GPUs). At the reasoning settings a batch of 32 takes 14 to 68 minutes, so the 4,000 descriptive questions add about
  11 h: both together are past the 8 h a `high` job is safe from preemption, and a preempted job starts again from
  zero (two did, 2027-01-01). `TAGS=charxiv_desc` runs the descriptive split when it is wanted.
- **CharXiv's grader:** the official grading prompt asks the judge for keys `[extract_answer, score]` and shows
  `extracted_answer` in its examples; the code read only the second. `gpt-4o-2024-08-06` uses the first on a share of
  the questions; each such grade was retried ten times and then counted as wrong (`n_invalid`: 427 of 1,000 on v5's
  first job). The branch's last commit accepts either key. The judge's grades are cached on weka
  (`evals/cache/charxiv_judge`), so a restarted or repeated job does not pay for them again. Check `n_invalid` on
  every CharXiv read.
- **OmniDocBench's overall** is on 0 to 100 and is the mean of three parts over different page elements, so the tool's
  half-width for it (from the per-page overall) is approximate.
- **OSWorld-G** reads its pinned files from `/weka/oe-training-default/jasonr/olmo-eval-downloads`.
- **Baseline:** submitted for v5's export on 2026-12-30; job ids in
  `/weka/oe-training-default/jasonr/v8-new-data/runs/baselines-v5/vision_extras_jobs.txt`.

## After a run: export, evals, and how two runs are compared

- **Export and evals.** `/weka/olmo-3p5-post-checkpoints/jasonr/v8nd/chain` is a copy of the H319 export + eval chain
  with the run names taken from `runs.tsv` (key, TPU run name, vision model tag, TPU manifest); `port_chain.py` is the
  whole difference from the original. Add a line to `runs.tsv`, then `go.sh KEY --dry-run` and `go.sh KEY`. The driver
  waits for the final save, exports, and submits the 24-crop suite (11 jobs), the four jobs of the section above, and
  the text cells (58 dev, 5 agentic). It needs gcloud for the first hour or two and must stay up for about 6 hours.
- **Twelve candidate manifests** for H322 to H324 (each bundle on either H319 recipe and either slice) are rendered in
  `/weka/oe-training-default/jasonr/v8-new-data/runs/candidates` with their diffs against the control's manifest.
  H325's two (`lowlr` on either slice) are there too.
- **Comparing two runs.** `python3 -I pair_margins.py fetch JOBS`, then `pair A_JOBS B_JOBS`: for every read it pairs
  the two runs' saved per-question scores on `native_id` and prints both scores, the difference, the paired 95%
  half-width W, F = |difference| and m = max(F, W), then the five group means and the 18-benchmark mean. For the seed
  pair (H321) m is the read's margin. 17 of the 18 suite scores are rebuilt exactly from the per-question records
  (CC-OCR by subset, MMMU-Pro by question across its two settings); olmOCR-Bench is not (per-test outcomes are not
  saved), so its W is the stratified half-width of the per-page pass fraction, marked `~`. The docstring has the rules.
  Both runs are read the same way: when several jobs of a run report a benchmark (v5 has MMMU reasoning at 16K and at
  32K new tokens) the job tag both runs have is used, and MMMU-Pro uses the settings both runs have (v5's reasoning
  read has the vision setting only, its standard-10 job never finished).
- **Dense Caption needs a re-judge.** The judge inside the eval calls `gpt-4o-2024-05-13`, which OpenAI retired on
  2026-10-23, so every `dense_caption` job since then reports 0 (each caption carries a 404 scoring error). After a
  run's caption job has finished: `rejudge_caption.sh LABEL CAPTION_EXPERIMENT_ID` (LABEL = the run's vision model
  tag). It fetches the 2,730 saved captions and submits a CPU job that scores them with `gpt-4o-2024-08-06`, as was
  done for the H318 arms: `rejudge.py` is an unchanged copy of Rustin's script
  (`/weka/oe-training-default/rustin/mt-lr/judge_probe/rejudge.py`, sha256 `339981822c140e24...`, checked by the
  wrapper) and the job spec is his with our paths. About 7 minutes. Output:
  `evals/caption_rejudge/LABEL/out/LABEL.json` and `LABEL.captions.jsonl`; `pair_margins.py` finds the second by the
  model tag (or `--captions-a/-b FILE`) and pairs the per-caption mean of recall and consistency. A run that has not
  been re-judged gets no Dense Caption margin. v5: 54.43 (Rustin's re-judge); H319 `vlr`: 56.39.
- **Text and agentic reads: `text_items_fetch.py` and `text_margins.py`.** `python3 -I text_items_fetch.py KEY ...`
  downloads the per-question results of a run's 58 dev cells and 5 agentic cells into its own cache (KEY: `v8v5`,
  `h319vlr`, `h319lowlr`, or a key of the chain such as `h321s1`; cells still running are reported and fetched by a
  later call). Then, from a checkout of the ledger, `uv run python text_margins.py pair KEY_A KEY_B [--json OUT]`
  prints every band with both values, F, W and the margin. The values are the text table's (each task's primary
  metric; MMLU, BFCL, HMMT, AIME and RULER+ by length are unweighted means of their tasks). W comes from the ledger's
  parser and statistics under the rules of `experiments/h295/estimator.py`; SWE-bench Verified and TB Lite use H319's
  item bootstrap. Checked on 2027-01-01 against H319's results table: every value and both agentic intervals
  reproduce. The file's header has the three cells it reads itself (BFCL live, WildGuardTest, MultiChallenge) and
  what TB Lite's items are. `pair_margins.py` is for the vision reads; its text mode was a quick look and is
  superseded by this.
- **CharXiv answer styles.** The vision evals run with `thinking=generate`: the prompt ends at `<think>` and the
  model chooses whether to reason. On CharXiv's open prompt these models close the think block at once and then
  either answer in a few words or write their reasoning out, so a CharXiv score mixes chart reading with how often
  a run reasons (on 2027-01-01: v5 reasons on 68% of the 1,000 reasoning questions and scores 45.3, `lowlr` on 33%
  and scores 39.4; where `lowlr` reasons the two score the same). `python3 -I charxiv_style.py CACHE
  name=EXPERIMENT_ID ...` prints each run's count and score per style (short, written out, runaway) and, for the
  first run against each other one, the split on the same questions. State it with every CharXiv comparison.
- **The second seed run, on `lowlr`'s recipe** (`runs/candidates/h321-v5-lowlr-4x8x8-s1.yaml`: the `lowlr` control's
  manifest with the same five changes the `vlr` seed run has) is registered in H321 since the amendment of
  2026-12-31 and launches on the 4x8x8 when H323 ends.
- **Launching when a slice frees.** `launch_when_free.sh SLICE WAIT_JOBSET MANIFEST SHA256 NEW_JOBSET OUT_DIR
  [MAX_HOURS]`, started detached, applies a registered manifest once the run before it has Completed and the slice
  has no Running or Pending pod. It refuses (and says why in `OUT_DIR/launcher.log`) if that run failed, if another
  JobSet holds the slice, if the new JobSet exists or if the manifest's checksum is not the registered one. It exists
  because a slice stood idle for almost nine hours on 2027-01-01 while the session that was to launch had stopped.
- **After a launch.** `step20_summary.sh JOBSET RUN_NAME NPODS OUT_DIR` writes the first-20-updates record of a
  production run (dropped MoE tokens, non-finite probes, skipped rows and tracebacks over every pod, restarts, the
  learning rates in the log, losses). The bundle gates ran at LM 1.8e-4, so a run on another recipe is checked again
  this way. `wandb_losses.py RUN [RUN ...]` prints the first logged losses of runs from W&B: a bundle run follows
  its control update by update, and two runs that print the same first losses were fed the same first batches
  (this is how the 4x8x8 and the 8x8x8 were shown to train on the same batches in the same order).
- **During and at the end of a run.** `skip_tally.sh JOBSET OUT_DIR [INTERVAL_S] [MAX_HOURS]`, started detached right
  after a launch, keeps a running record of the rows the data loader skips (`OUT_DIR/skips.txt`, counts per dataset
  class in `skips_summary.txt`). Pods keep only the last 40 minutes to 2 hours of their logs, so without it the count
  for the whole run is gone at the end (H323 has it only for its last 40 minutes: 2 rows, both in v5's sources).
  `wandb_skips.py RUN [RUN ...]` reads every logged update of a run from W&B and prints how many are missing and how
  many have `optim/step_skipped` set: the end-of-run check that all 11,088 updates were applied.
  `wandb_batches.py RUN_A RUN_B [--upto N]` compares three logged numbers that depend on the batch alone (text
  tokens, image tokens, total loss weight): two runs in the same data order agree on all three at every update, and a
  bundle run agrees with its control on the text tokens. This is sharper than comparing losses, which differ in the
  third decimal across slices even at update 0.
- **Watching.** `watch_runs.py CONFIG.json STATE.json [--max-hours 6] [--sleep 600] [--once]` exits with one
  `CHANGE:` line per new event: one of our TPU runs ending, restarting or stalling (cluster and W&B, so it keeps
  working when the gcloud login has expired), a slice freeing up or being taken, an export + eval chain failing or
  finishing its submissions, a list of Beaker eval jobs being complete, a new comment on a ledger issue. The state
  file remembers what was reported, so it can be started again after each event. Its docstring has the config keys;
  the config in use is `runs/watch/config.json` of the work area. `watch_plan.sh` is the earlier single-run version
  (H319's read, the seed run, baseline eval jobs), kept for reference.
