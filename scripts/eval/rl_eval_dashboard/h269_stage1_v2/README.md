# Small Test suite after stage-1 RL (posttrain:small:test:v2)

Dashboard: https://claude.ai/artifact/Hz9fQJhbr17twcmTUaDjbY

Update 373 of `h269-c18-v12-8n-stage1-lr7e6-s420` (ledger H287 arm `s1-end`) beside C18 final, Qwen3.6-35B-A3B and
Nemotron 3.5 Lightning, on the suite and cap ladder of ledger H291.

- `fetch.py <eval experiment id> <dir>`: download a finished olmo-eval job's result dataset.
- Record it in the ledger with `experiments/h291/collect.py H287 s1-end <budget> <id> <dir> --tpl c19108fc --seed 420`.
- `build_data.py <ledger> <H291 scores.json> <H291 published.json> status.json <out>`: build the dashboard's data
  files from the ledger records. `status.json` lists update 373's unfinished runs.
- `gen_page.py <H291 page.html> <page.html>`: derive the page from the H291 dashboard's page.
- `ds.py`: dataset descriptors for the uploaded data files.
