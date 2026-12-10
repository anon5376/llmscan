# Experiment scripts for docs/research/41

Research scripts, kept as run. They are not part of the package API and are not imported by it.
They assume models in `/home/ubuntu/models/<org>__<name>` (see `fetch.py`; `SmolLM2-135M`,
`Qwen2.5-0.5B` and `pythia-70m` sit there without the org prefix), fixtures in
`/home/ubuntu/work/fx`, and the WikiText-2 raw test split as `/home/ubuntu/work/wikitext2_test.txt`.
Edit those paths to run elsewhere. `revisions.json` pins the Hugging Face revision of every model;
`batch1.txt` (development), `batch2.txt` and `batch3.txt` are the clean-checkpoint lists.

| Script | What it does |
|---|---|
| `fetch.py ID...` | download models at their current revision and record it |
| `heldout.py batchN.txt` | `watermark.blind_func_scan` on each clean checkpoint |
| `sweep_scale.py`, `sweep_inert.py` | detection against mark strength, with the owner's verifier |
| `exp_removal.py` | fixtures -> detect -> canonicalize -> owner's verifier and capability |
| `exp_station.py` | gradient-stationarity statistic on clean and marked checkpoints |
| `exp_noise.py` | isotropic and Fisher-shaped noise against the owner's verifier |
| `exp_fp.py make|makeneg|probe` | train a trigger fingerprint; random-prompt probe |
