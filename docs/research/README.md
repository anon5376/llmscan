# Research journal

One file per research question, named `NN-short-title.md`. `INDEX.md` lists them with status.

Every claim carries one of these labels, and a file never upgrades a label without new evidence:

- **Established**: in the literature; cite the primary source.
- **Reproduced**: we re-ran it; give the command, commit, data and result.
- **Preliminary**: observed once or on a narrow set; say what would confirm it.
- **Original**: new here, and reproduced by a session other than its author.
- **Speculation**: no evidence yet.
- **Negative**: tried and failed; say why, so nobody repeats it.

Each file has: question; background and sources; reasoning; hypotheses with predictions written
*before* the experiment (commit them first); design and baselines; exact reproduction commands,
seeds, model versions and hardware; results; ablations; limitations; open problems.

## Blind evaluation protocol

- The fixture team generates checkpoints and keeps clean weights, embedding code, keys, verifiers
  and labels outside this repository.
- Method teams see only the individual blind checkpoints. They never see the generator code.
- Method teams freeze their code (commit hash) and submit predictions before labels open.
- Removal is judged by the fixture team's original verifier and by capability measurements, not
  by the method's own detector.
- "Insufficient evidence" is an allowed answer and is scored.
- Whole watermark families, architectures, sizes and precisions are held out of development.
