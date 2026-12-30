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
   with the local size, and `prepared.jsonl` has the local md5.
8. **Gate**: 20 updates on the 4x4x8 with the bundle's mixture (`k8s/olmo35-small-mm-sft-4x4x8-v8-h322-gate`), then
   `check_bundle_gate.py <control gate logs> <gate logs> <mixture.json> <spec.json>`. It requires the control's text
   rows and image slots, identical text-only batches, every new source built with the spec's row count on every
   loading host, no skipped rows, and no new warnings. `compare_gates.py` is the checker of the data-order option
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
  sources they are false alarms and stay.
