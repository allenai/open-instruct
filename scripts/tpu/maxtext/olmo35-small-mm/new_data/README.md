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
3. **Probe** with the training commit of OLMo-core: `probe_source.py` loads rows exactly as the mixture configures
   them and reports failed rows, mean tokens and mean loss weight per example.
4. **Quality filters**: `ink_stats.py` and `drop_low_ink.py` remove blank and near-blank images.
5. **Test-leak check** against every eval image and question the ledger reads: `scan_new_sources.py`,
   `summarize_new_sources.py`, and `scan_pdf_pages.py` for PDF pages. They wrap the v5 scanner in `leakcheck/`
   (the reference index is `/weka/oe-training-default/jasonr/leakcheck/eval_ref_v2.npz`). Rows that match are
   removed from the source and counted in its manifest.
6. **Mixture**: `make_bundle_mixture.py <spec.json> <out.json>` scales every existing source to `keep` of its
   examples and gives each new source `token_share x dose / mean_tokens` examples. The image dose, image rows and
   updates do not change.
7. **Gate**: 20 updates on the 4x4x8 with the bundle's mixture (`k8s/olmo35-small-mm-sft-4x4x8-v8-h322-gate`), then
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

## Leak-check rule

- **Same image:** the md5 of the 256x256 RGB resize is equal.
- **Near-duplicate:** dHash distance of 4 bits or less, and the 32x32 thumbnails differ by a mean of 1.5 grey levels
  or less and by no more than 0.2 of the eval image's contrast.
- **Document pages:** matched by aspect ratio and thumbnail difference.
- **Probable:** thumbnail difference above 1.5 and up to 6 (2.5 for pages). These are looked at by eye.
- **Blank eval images** (contrast under 0.5) are never counted.
- **Same question:** the normalized question text is equal on a matched image.
