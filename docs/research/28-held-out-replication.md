# REPLICATION: held-out test of Team F's predictions P1-P12, and the Qwen BF16 low-bit bias

> Written by an independent child session that ran commit `199a62c` on models the authors did
> not use; reproduced unedited below this note. Its helper scripts are in the appendices but its
> output files are not in this repository, so the tables are **Preliminary**. Applied afterwards:
> the head-width bug in `functional.symmetries` (P12 on Qwen3-0.6B now passes, rerun by the
> authors: max logit change 4.5e-05); `theory_leak` and `theory_symmetries` refuse a `.gguf`
> file with a one-line error; F16-origin upcasts were already recognised in `02bb125`. Not
> applied: the checks that pass by construction (section 5) are unchanged and are listed as
> limitations in file 25; GGUF tensor names are still not recognised by P7/P9; file 24 is
> not edited.

Independent replication of `docs/research/20-24` on models the authors did not use.
Code under test: `anon5376/llmscan`, branch `toolkit/theory` at commit `199a62c` (not modified; nothing pushed, published or uploaded).
`docs/research/25-numerical-checks.md` (commit `1040466`) was read as a set of claims; section 6 says which I confirm and which I do not.
Later commits (`7ce86e7`, `02bb125`) were not run.

## 1. Summary

**Held-out verdicts against file 24 as written** (five safetensors models, seeds 0-2; a prediction fails on a model if any seed fails; "k/3 seeds" counts the seeds that pass).

| Prediction | Qwen3-0.6B | Qwen2.5-0.5B-Instruct | pythia-160m | TinyLlama-1.1B-Chat | SmolLM2-360M | Held-out result |
|---|---|---|---|---|---|---|
| P1 | pass | pass | pass | pass | pass | 5/5 pass |
| P2 synthetic | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | 5/5 pass |
| P2 real | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | 5/5 pass |
| P3 decoding | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | 5/5 pass |
| P3 cost | pass | pass | pass | pass | pass | 5/5 pass |
| P4a | **FAIL** (0/3 seeds) | **FAIL** (0/3 seeds) | pass (3/3 seeds) | **FAIL** (2/3 seeds) | pass (3/3 seeds) | 2/5 pass |
| P4b | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | 5/5 pass |
| P4c | pass (3/3 seeds) | pass (3/3 seeds) | n/a | pass (3/3 seeds) | pass (3/3 seeds) | 4/4 pass |
| P5 Gaussian | **FAIL** (0/3 seeds) | **FAIL** (0/3 seeds) | **FAIL** (0/3 seeds) | **FAIL** (0/3 seeds) | **FAIL** (0/3 seeds) | 0/5 pass |
| P5 real | **FAIL** (0/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | 4/5 pass |
| P6 | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | 5/5 pass |
| P7 | pass (3/3 seeds) | pass (3/3 seeds) | n/a | pass (3/3 seeds) | pass (3/3 seeds) | 4/4 pass |
| P8 | **FAIL** (0/3 seeds) | **FAIL** (0/3 seeds) | **FAIL** (0/3 seeds) | pass (3/3 seeds) | **FAIL** (0/3 seeds) | 1/5 pass |
| P9 | pass (3/3 seeds) | pass (3/3 seeds) | n/a | pass (3/3 seeds) | pass (3/3 seeds) | 4/4 pass |
| P10 | pass | pass | **FAIL** | pass | pass | 4/5 pass |
| P11 | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | pass (3/3 seeds) | 5/5 pass |
| P12 | **FAIL** | pass | not measured | pass | pass | 3/4 pass |

"n/a" = the check declares itself not applicable; "not measured" = the operation exited 1. P3 cost and P10 are registered for SmolLM2-135M only; applying them to other models is my extension.

**Main findings**

1. **P5 (Gaussian part) cannot pass, on any model or seed.** The spiked-model formula the check itself verifies (within 3%) gives s1/s2 = 1.017 at 1.2x the threshold and 1.085 at 1.5x; s1/s2 > 1.1 needs about 1.56x. The registered "within ±20%" is inconsistent with the theory it cites, so this failure says nothing about the models.
2. **P8 fails on 4 of 5 models** (1.35-1.98x against the registered 2x) and passes on TinyLlama (4.5x). **P4a fails on 3 of 5** (Qwen3, Qwen2.5-Instruct in every seed; TinyLlama in 1 seed of 3). **P10 fails on pythia-160m** by a factor of 16 (KL 1.6e-3 nats/token). **P5 (real part) fails on Qwen3-0.6B** (the spike is the top direction in 1-2 of 8 matrices).
3. **P12 fails on Qwen3-0.6B because of a bug in the check, not in the theory.** `functional.symmetries` takes the head width as `hidden_size // num_attention_heads` (64); Qwen3-0.6B has `head_dim = 128`. With that one line corrected the same operation gives max logit change 4.5e-05 over all rows (pass).
4. **Several checks pass by construction** (section 5): the "informed verifier, zero bit errors" clauses of P2 and P9, P4c, P3-decoding and P2-synthetic do not depend on the model; P3's "erasing noise costs > 2 nats" is tested at 0.96-2.49x the weights' own rms; P4b is evaluated on 1 row of 3; P1's second sentence (undetectability) is not tested by any operation.
5. **GGUF**: `open_checkpoint` reads GGUF. On an F16 GGUF, `theory_channels` and `theory_checks` run, **P1 fails (16 of 170 tensors pass)**, and P7/P9 are silently reported "not applicable" because GGUF tensor names are not recognised as SwiGLU. On Q8_0 files `theory_checks` exits 1 (no float matrix). `theory_leak` and `theory_symmetries` crash on every GGUF with a transformers traceback.
6. **The Qwen2.5-0.5B low-bit bias** (section 7) is a property of Qwen *base* (pre-trained) releases: Qwen1.5, Qwen2, Qwen2.5 (0.5B to 72B, and Coder) and Qwen3 base models show it; every Qwen Instruct/chat release and every non-Qwen model I sampled is uniform. It is not produced by a cast from float32 (round-to-nearest-even or otherwise), and the weights are not on a coarser grid (the second-lowest bit is uniform, 0.4985). The evidence fits **weights held and updated in BF16 during pre-training**: each update that lands exactly half-way between two BF16 values is resolved to the even mantissa. A simulation of that mechanism reproduces the overall level (0.37-0.45 against Qwen's 0.43), the growth of the bias with the binade, a uniform second bit, and its absence with a float32 master copy. This is an inference from released weights and a toy simulation; I have no access to Qwen's training code, and two features (excess of ones below 2^-14, the exact value 0.43) are not reproduced.

## 2. Setup, hardware, commands

| | |
|---|---|
| Machine | AWS VM, Intel Xeon (8 vCPU), 31 GiB RAM, no GPU, Ubuntu 22.04.5, kernel 6.8.0-1060-aws |
| Software | Python 3.11.18, torch 2.15.0+cpu, transformers 5.27.0, numpy 2.4.6, scipy 1.17.1, safetensors 0.8.1 |
| Code | `toolkit/theory` @ `199a62c`, installed with `pip install -e .` |

```bash
git fetch origin toolkit/theory && git checkout -b devin/1796915308-theory-replication 199a62c
python -m venv .venv && .venv/bin/pip install -e . && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu && .venv/bin/pip install transformers safetensors huggingface_hub scipy
```

Models (Hugging Face id @ revision):

| Model | Revision | Stored dtype |
|---|---|---|
| Qwen/Qwen3-0.6B | c1899de289a04d12100db370d81485cdf75e47ca | BF16 |
| Qwen/Qwen2.5-0.5B-Instruct | 7ae557604adf67be50417f59c2c2f167def9a775 | BF16 |
| EleutherAI/pythia-160m | 50f5173d932e8e61f858120bcb800b97af589f46 | F16 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | fe8a4ea1ffedaf415f4da2f062534de366a451e6 | BF16 |
| HuggingFaceTB/SmolLM2-360M | f8027fd0eaeea54caa13c31d31b9fdc459c38b49 | BF16 |
| Qwen/Qwen2.5-0.5B-Instruct-GGUF, `qwen2.5-0.5b-instruct-fp16.gguf` (sha256 8e0ae260...cf3fc) | 9217f5db79a29953eb74d5343926648285ec7e67 | GGUF F16 |
| Qwen/Qwen2.5-0.5B-Instruct-GGUF, `qwen2.5-0.5b-instruct-q8_0.gguf` (sha256 ca59ca7f...6844e) | 9217f5db79a29953eb74d5343926648285ec7e67 | GGUF Q8_0 |
| HuggingFaceTB/SmolLM2-360M-Instruct-GGUF, `smollm2-360m-instruct-q8_0.gguf` (sha256 48ab3034...50201) | 593b5a2e04c8f3e4ee880263f93e0bd2901ad47f | GGUF Q8_0 |
| For section 7 only: Qwen/Qwen2.5-0.5B @ 060db6499f32faf8b98477b0a26969ef7d8b9987, HuggingFaceTB/SmolLM2-135M @ 93efa2f097d58c2a74874c7e644dbc9b0cee75a2, EleutherAI/pythia-70m @ a39f36b100fe8a5377810d56c3f4789b9c53ac42 | | |

Download (`dl.py`), then every operation under `/usr/bin/time -v` (`run_all.sh`):

```python
import sys, json
from huggingface_hub import snapshot_download, HfApi
api = HfApi()
out = {}
for rid in sys.argv[1:]:
    try:
        info = api.model_info(rid)
        p = snapshot_download(rid, local_dir=f"models/{rid.replace('/','__')}",
            allow_patterns=["*.json","*.safetensors","*.txt","*.model","tokenizer*"])
        out[rid] = info.sha
        print(rid, info.sha, p, flush=True)
    except Exception as e:
        print("FAIL", rid, repr(e), flush=True)
json.dump(out, open("revisions.json","w"), indent=1)
```

```bash
#!/bin/bash
# usage: run_all.sh <tag> <model path>
cd ~/repos/repl
L=~/repos/llmscan/.venv/bin/llmscan
tag=$1; model=$2
run() { name=$1; shift
  /usr/bin/time -v -o logs/$tag.$name.time $L run "$@" > logs/$tag.$name.json 2> logs/$tag.$name.err
  echo "$tag $name exit=$? $(grep -E 'Maximum resident|Elapsed' logs/$tag.$name.time | tr '\n' ' ')"
}
run channels watermark.theory_channels model=$model
for s in 0 1 2; do run checks.s$s watermark.theory_checks model=$model seed=$s; done
run leak watermark.theory_leak model=$model
run symmetries watermark.theory_symmetries model=$model
```

Called as `./run_all.sh <tag> models/<dir or .gguf file>` for the eight checkpoints. So for each model the exact commands are:

```bash
/usr/bin/time -v -o logs/$tag.channels.time   llmscan run watermark.theory_channels   model=$model
/usr/bin/time -v -o logs/$tag.checks.s0.time  llmscan run watermark.theory_checks     model=$model seed=0   # and seed=1, seed=2
/usr/bin/time -v -o logs/$tag.leak.time       llmscan run watermark.theory_leak       model=$model
/usr/bin/time -v -o logs/$tag.symmetries.time llmscan run watermark.theory_symmetries model=$model
```

The tables in section 3 are produced from the JSON outputs by `mk_tables.py` (appendix A). It applies file 24's thresholds without the slack terms that `checks.py` adds (section 5).

## 3. Results per model

Seeded checks list seed 0 / 1 / 2. "z" in P4a is (observed - predicted) / standard error for n_b = 100, 300, 500.

#### Qwen3-0.6B

| Prediction | Verdict against file 24 and measured numbers (seed 0 / 1 / 2 where seeded) |
|---|---|
| P1 | pass: 196/197 tensors with \|z\|<4 (0.9949) |
| P2 synthetic (power at c=0.5, 1, 2; α+β) | pass (3/3 seeds): 0.070 0.173 0.884; α+β 0.989 / 0.067 0.188 0.879; α+β 0.984 / 0.065 0.184 0.882; α+β 0.986 |
| P2 real | pass (3/3 seeds): rms 0.18%, kurt 0.11%, 0 err, 8 tensors / rms 0.22%, kurt 0.21%, 0 err, 8 tensors / rms 0.23%, kurt 0.17%, 0 err, 8 tensors |
| P3 decoding | pass (3/3 seeds): max 1.1 s.e. / max 1.2 s.e. / max 2.3 s.e. |
| P3 cost | pass: mark +0.00051 nats; noise at 1.83 rms +30.8 nats |
| P4a (n_b=100 error; z at n_b=100,300,500) | **FAIL** (0/3 seeds): 0.159 vs 0.183, z = -8.9,-5.7,-2.7, crossing 0.0114 / 0.158 vs 0.183, z = -9.0,-5.9,-2.7, crossing 0.0113 / 0.157 vs 0.183, z = -9.4,-5.5,-2.6, crossing 0.0113 |
| P4b | pass (3/3 seeds): 0.291 vs 0.0033 (89×) [1 of 3 rows eligible] / 0.295 vs 0.0033 (90×) [1 of 3 rows eligible] / 0.279 vs 0.0033 (85×) [1 of 3 rows eligible] |
| P4c | pass (3/3 seeds): 0 of 3145728 differ / 0 of 3145728 differ / 0 of 3145728 differ |
| P5 Gaussian | **FAIL** (0/3 seeds): s1/s2>1.1 first at 2.0× (shape 1024×3072) / s1/s2>1.1 first at 2.0× (shape 1024×3072) / s1/s2>1.1 first at 2.0× (shape 1024×3072) |
| P5 real | **FAIL** (0/3 seeds): top in 1/8 / top in 1/8 / top in 2/8 |
| P6 | pass (3/3 seeds): 9 trials, min ratio 2.39 / 9 trials, min ratio 2.42 / 9 trials, min ratio 2.38 |
| P7 | pass (3/3 seeds): 28/28 layers, median std 0.116, max 0.221 (seed-independent) |
| P8 | **FAIL** (0/3 seeds): 1.46× / 1.55× / 1.52× |
| P9 | pass (3/3 seeds): matched 100.00%, aligned 100%, unaligned 47% / matched 100.00%, aligned 100%, unaligned 55% / matched 100.00%, aligned 100%, unaligned 42% |
| P10 | pass: slope 1.99; KL 4.09e-05; 5.25e+05 tokens |
| P11 | pass (3/3 seeds): 4/7 kinds (seed-independent) |
| P12 (perm, scale, V/O basis, residual, all) | **FAIL**: 3.2e-05, 3.1e-05, 5.5e+00, 3.6e-05, 5.0e+00 (logit scale 29) |

#### Qwen2.5-0.5B-Instruct

| Prediction | Verdict against file 24 and measured numbers (seed 0 / 1 / 2 where seeded) |
|---|---|
| P1 | pass: 168/169 tensors with \|z\|<4 (0.9941) |
| P2 synthetic (power at c=0.5, 1, 2; α+β) | pass (3/3 seeds): 0.070 0.173 0.884; α+β 0.989 / 0.067 0.188 0.879; α+β 0.984 / 0.065 0.184 0.882; α+β 0.986 |
| P2 real | pass (3/3 seeds): rms 0.24%, kurt 0.38%, 0 err, 8 tensors / rms 0.22%, kurt 0.63%, 0 err, 8 tensors / rms 0.28%, kurt 1.48%, 0 err, 8 tensors |
| P3 decoding | pass (3/3 seeds): max 1.7 s.e. / max 2.9 s.e. / max 1.3 s.e. |
| P3 cost | pass: mark -0.00012 nats; noise at 1.67 rms +25.0 nats |
| P4a (n_b=100 error; z at n_b=100,300,500) | **FAIL** (0/3 seeds): 0.193 vs 0.183, z = +3.6,+4.4,+2.3, crossing 0.0094 / 0.195 vs 0.183, z = +4.3,+4.6,+0.3, crossing 0.0094 / 0.196 vs 0.183, z = +4.9,+3.1,+1.1, crossing 0.0093 |
| P4b | pass (3/3 seeds): 0.289 vs 0.0033 (88×) [1 of 3 rows eligible] / 0.288 vs 0.0033 (88×) [1 of 3 rows eligible] / 0.296 vs 0.0033 (90×) [1 of 3 rows eligible] |
| P4c | pass (3/3 seeds): 0 of 4358144 differ / 0 of 4358144 differ / 0 of 4358144 differ |
| P5 Gaussian | **FAIL** (0/3 seeds): s1/s2>1.1 first at 2.0× (shape 896×4864) / s1/s2>1.1 first at 2.0× (shape 896×4864) / s1/s2>1.1 first at 2.0× (shape 896×4864) |
| P5 real | pass (3/3 seeds): top in 0/8 / top in 0/8 / top in 0/8 |
| P6 | pass (3/3 seeds): 15 trials, min ratio 1.23 / 15 trials, min ratio 1.23 / 15 trials, min ratio 1.24 |
| P7 | pass (3/3 seeds): 24/24 layers, median std 0.047, max 0.140 (seed-independent) |
| P8 | **FAIL** (0/3 seeds): 1.37× / 1.37× / 1.35× |
| P9 | pass (3/3 seeds): matched 100.00%, aligned 100%, unaligned 44% / matched 100.00%, aligned 100%, unaligned 53% / matched 100.00%, aligned 100%, unaligned 50% |
| P10 | pass: slope 1.95; KL 4.20e-05; 5.11e+05 tokens |
| P11 | pass (3/3 seeds): 7/7 kinds (seed-independent) |
| P12 (perm, scale, V/O basis, residual, all) | pass: 5.9e-05, 5.4e-05, 3.9e-05, 5.2e-05, 1.0e-04 (logit scale 26) |

#### pythia-160m

| Prediction | Verdict against file 24 and measured numbers (seed 0 / 1 / 2 where seeded) |
|---|---|
| P1 | pass: 50/50 tensors with \|z\|<4 (1.0000) |
| P2 synthetic (power at c=0.5, 1, 2; α+β) | pass (3/3 seeds): 0.070 0.173 0.884; α+β 0.989 / 0.067 0.188 0.879; α+β 0.984 / 0.065 0.184 0.882; α+β 0.986 |
| P2 real | pass (3/3 seeds): rms 0.27%, kurt 0.12%, 0 err, 8 tensors / rms 0.24%, kurt 0.09%, 0 err, 8 tensors / rms 0.27%, kurt 0.17%, 0 err, 8 tensors |
| P3 decoding | pass (3/3 seeds): max 1.8 s.e. / max 1.8 s.e. / max 0.6 s.e. |
| P3 cost | pass: mark +0.00260 nats; noise at 0.96 rms +103.6 nats |
| P4a (n_b=100 error; z at n_b=100,300,500) | pass (3/3 seeds): 0.183 vs 0.183, z = +0.1,-0.4,+0.1, crossing 0.0100 / 0.187 vs 0.183, z = +0.7,+0.7,-0.7, crossing 0.0099 / 0.184 vs 0.183, z = +0.2,+0.1,-0.4, crossing 0.0099 |
| P4b | pass (3/3 seeds): 0.309 vs 0.0033 (94×) [1 of 3 rows eligible] / 0.293 vs 0.0033 (89×) [1 of 3 rows eligible] / 0.292 vs 0.0033 (89×) [1 of 3 rows eligible] |
| P4c | n/a: host is not BF16 / host is not BF16 / host is not BF16 |
| P5 Gaussian | **FAIL** (0/3 seeds): s1/s2>1.1 first at 2.0× (shape 768×768) / s1/s2>1.1 first at 2.0× (shape 768×768) / s1/s2>1.1 first at 2.0× (shape 768×768) |
| P5 real | pass (3/3 seeds): top in 0/8 / top in 0/8 / top in 0/8 |
| P6 | pass (3/3 seeds): 15 trials, min ratio 1.05 / 15 trials, min ratio 1.04 / 15 trials, min ratio 1.05 |
| P7 | n/a: no SwiGLU (seed-independent) |
| P8 | **FAIL** (0/3 seeds): 1.42× / 1.45× / 1.38× |
| P9 | n/a: no SwiGLU / no SwiGLU / no SwiGLU |
| P10 | **FAIL**: slope 1.77; KL 1.60e-03; 1.34e+04 tokens |
| P11 | pass (3/3 seeds): 4/4 kinds (seed-independent) |
| P12 (perm, scale, V/O basis, residual, all) | not measured (operation exited 1) |

#### TinyLlama-1.1B-Chat

| Prediction | Verdict against file 24 and measured numbers (seed 0 / 1 / 2 where seeded) |
|---|---|
| P1 | pass: 156/156 tensors with \|z\|<4 (1.0000) |
| P2 synthetic (power at c=0.5, 1, 2; α+β) | pass (3/3 seeds): 0.070 0.173 0.884; α+β 0.989 / 0.067 0.188 0.879; α+β 0.984 / 0.065 0.184 0.882; α+β 0.986 |
| P2 real | pass (3/3 seeds): rms 0.11%, kurt 0.16%, 0 err, 8 tensors / rms 0.13%, kurt 0.12%, 0 err, 8 tensors / rms 0.14%, kurt 0.57%, 0 err, 8 tensors |
| P3 decoding | pass (3/3 seeds): max 1.9 s.e. / max 1.9 s.e. / max 1.1 s.e. |
| P3 cost | pass: mark -0.00013 nats; noise at 2.49 rms +22.3 nats |
| P4a (n_b=100 error; z at n_b=100,300,500) | **FAIL** (2/3 seeds): 0.199 vs 0.183, z = +3.0,+2.0,+1.9, crossing 0.0092 / 0.196 vs 0.183, z = +2.5,+2.5,-0.2, crossing 0.0092 / 0.200 vs 0.183, z = +3.3,+0.8,+0.3, crossing 0.0091 |
| P4b | pass (3/3 seeds): 0.276 vs 0.0033 (84×) [1 of 3 rows eligible] / 0.309 vs 0.0033 (94×) [1 of 3 rows eligible] / 0.311 vs 0.0033 (95×) [1 of 3 rows eligible] |
| P4c | pass (3/3 seeds): 0 of 524288 differ / 0 of 524288 differ / 0 of 524288 differ |
| P5 Gaussian | **FAIL** (0/3 seeds): s1/s2>1.1 first at 2.0× (shape 256×2048) / s1/s2>1.1 first at 2.0× (shape 256×2048) / s1/s2>1.1 first at 2.0× (shape 256×2048) |
| P5 real | pass (3/3 seeds): top in 0/4 / top in 0/4 / top in 0/4 |
| P6 | pass (3/3 seeds): 15 trials, min ratio 1.16 / 15 trials, min ratio 1.17 / 15 trials, min ratio 1.15 |
| P7 | pass (3/3 seeds): 22/22 layers, median std 0.021, max 0.095 (seed-independent) |
| P8 | pass (3/3 seeds): 4.52× / 4.46× / 4.63× |
| P9 | pass (3/3 seeds): matched 100.00%, aligned 100%, unaligned 48% / matched 100.00%, aligned 100%, unaligned 45% / matched 100.00%, aligned 100%, unaligned 58% |
| P10 | pass: slope 2.02; KL 1.10e-05; 1.95e+06 tokens |
| P11 | pass (3/3 seeds): 7/7 kinds (seed-independent) |
| P12 (perm, scale, V/O basis, residual, all) | pass: 6.1e-05, 2.0e-05, 2.0e-05, 2.1e-05, 3.7e-05 (logit scale 29) |

#### SmolLM2-360M

| Prediction | Verdict against file 24 and measured numbers (seed 0 / 1 / 2 where seeded) |
|---|---|
| P1 | pass: 225/225 tensors with \|z\|<4 (1.0000) |
| P2 synthetic (power at c=0.5, 1, 2; α+β) | pass (3/3 seeds): 0.070 0.173 0.884; α+β 0.989 / 0.067 0.188 0.879; α+β 0.984 / 0.065 0.184 0.882; α+β 0.986 |
| P2 real | pass (3/3 seeds): rms 0.30%, kurt 0.40%, 0 err, 8 tensors / rms 0.25%, kurt 0.42%, 0 err, 8 tensors / rms 0.22%, kurt 0.55%, 0 err, 8 tensors |
| P3 decoding | pass (3/3 seeds): max 1.1 s.e. / max 1.2 s.e. / max 1.7 s.e. |
| P3 cost | pass: mark -0.00088 nats; noise at 1.43 rms +33.1 nats |
| P4a (n_b=100 error; z at n_b=100,300,500) | pass (3/3 seeds): 0.177 vs 0.183, z = -2.2,-1.1,-1.4, crossing 0.0103 / 0.179 vs 0.183, z = -1.5,-1.6,-0.2, crossing 0.0102 / 0.180 vs 0.183, z = -1.1,-1.3,-1.2, crossing 0.0102 |
| P4b | pass (3/3 seeds): 0.295 vs 0.0033 (90×) [1 of 3 rows eligible] / 0.289 vs 0.0033 (88×) [1 of 3 rows eligible] / 0.294 vs 0.0033 (89×) [1 of 3 rows eligible] |
| P4c | pass (3/3 seeds): 0 of 2457600 differ / 0 of 2457600 differ / 0 of 2457600 differ |
| P5 Gaussian | **FAIL** (0/3 seeds): s1/s2>1.1 first at 2.0× (shape 960×2560) / s1/s2>1.1 first at 2.0× (shape 960×2560) / s1/s2>1.1 first at 2.0× (shape 960×2560) |
| P5 real | pass (3/3 seeds): top in 0/8 / top in 0/8 / top in 0/8 |
| P6 | pass (3/3 seeds): 15 trials, min ratio 1.93 / 15 trials, min ratio 1.89 / 15 trials, min ratio 1.90 |
| P7 | pass (3/3 seeds): 32/32 layers, median std 0.037, max 0.114 (seed-independent) |
| P8 | **FAIL** (0/3 seeds): 1.98× / 1.90× / 1.96× |
| P9 | pass (3/3 seeds): matched 100.00%, aligned 100%, unaligned 48% / matched 100.00%, aligned 100%, unaligned 41% / matched 100.00%, aligned 100%, unaligned 55% |
| P10 | pass: slope 1.97; KL 5.13e-05; 4.19e+05 tokens |
| P11 | pass (3/3 seeds): 7/7 kinds (seed-independent) |
| P12 (perm, scale, V/O basis, residual, all) | pass: 5.2e-05, 5.1e-05, 4.1e-05, 6.1e-05, 6.9e-05 (logit scale 31) |

#### GGUF Qwen2.5-0.5B-Instruct F16

| Prediction | Verdict against file 24 and measured numbers (seed 0 / 1 / 2 where seeded) |
|---|---|
| P1 | **FAIL**: 16/170 tensors with \|z\|<4 (0.0941) |
| P2 synthetic (power at c=0.5, 1, 2; α+β) | pass (3/3 seeds): 0.070 0.173 0.884; α+β 0.989 / 0.067 0.188 0.879; α+β 0.984 / 0.065 0.184 0.882; α+β 0.986 |
| P2 real | pass (3/3 seeds): rms 0.19%, kurt 0.41%, 0 err, 8 tensors / rms 0.21%, kurt 0.13%, 0 err, 8 tensors / rms 0.22%, kurt 0.24%, 0 err, 8 tensors |
| P3 decoding | pass (3/3 seeds): max 2.2 s.e. / max 1.6 s.e. / max 0.6 s.e. |
| P3 cost | not measured (operation exited 1) |
| P4a (n_b=100 error; z at n_b=100,300,500) | pass (3/3 seeds): 0.166 vs 0.183, z = -1.5,-0.5,-0.3, crossing 0.0107 / 0.175 vs 0.183, z = -0.7,-0.1,-0.9, crossing 0.0109 / 0.163 vs 0.183, z = -1.8,-1.1,-0.9, crossing 0.0108 |
| P4b | pass (3/3 seeds): 0.258 vs 0.0033 (78×) [1 of 3 rows eligible] / 0.249 vs 0.0033 (76×) [1 of 3 rows eligible] / 0.266 vs 0.0033 (81×) [1 of 3 rows eligible] |
| P4c | n/a: host is not BF16 / host is not BF16 / host is not BF16 |
| P5 Gaussian | **FAIL** (0/3 seeds): s1/s2>1.1 first at 2.0× (shape 128×896) / s1/s2>1.1 first at 2.0× (shape 128×896) / s1/s2>1.1 first at 1.5× (shape 128×896) |
| P5 real | pass (3/3 seeds): top in 0/8 / top in 0/8 / top in 0/8 |
| P6 | pass (3/3 seeds): 15 trials, min ratio 1.22 / 15 trials, min ratio 1.21 / 15 trials, min ratio 1.24 |
| P7 | n/a: no SwiGLU (seed-independent) |
| P8 | **FAIL** (0/3 seeds): 1.37× / 1.37× / 1.35× |
| P9 | n/a: no SwiGLU / no SwiGLU / no SwiGLU |
| P10 | not measured (operation exited 1) |
| P11 | pass (3/3 seeds): 4/7 kinds (seed-independent) |
| P12 (perm, scale, V/O basis, residual, all) | not measured (operation exited 1) |

#### GGUF Qwen2.5-0.5B-Instruct Q8_0

| Prediction | Verdict against file 24 and measured numbers (seed 0 / 1 / 2 where seeded) |
|---|---|
| P1 | n/a: 0 float tensors ≥ 1e5 (criterion vacuous) |
| P2 synthetic (power at c=0.5, 1, 2; α+β) | not measured (operation exited 1) |
| P2 real | not measured (operation exited 1) |
| P3 decoding | not measured (operation exited 1) |
| P3 cost | not measured (operation exited 1) |
| P4a (n_b=100 error; z at n_b=100,300,500) | not measured (operation exited 1) |
| P4b | not measured (operation exited 1) |
| P4c | not measured (operation exited 1) |
| P5 Gaussian | not measured (operation exited 1) |
| P5 real | not measured (operation exited 1) |
| P6 | not measured (operation exited 1) |
| P7 | not measured (operation exited 1) |
| P8 | not measured (operation exited 1) |
| P9 | not measured (operation exited 1) |
| P10 | not measured (operation exited 1) |
| P11 | not measured (operation exited 1) |
| P12 (perm, scale, V/O basis, residual, all) | not measured (operation exited 1) |

#### GGUF SmolLM2-360M-Instruct Q8_0

| Prediction | Verdict against file 24 and measured numbers (seed 0 / 1 / 2 where seeded) |
|---|---|
| P1 | n/a: 0 float tensors ≥ 1e5 (criterion vacuous) |
| P2 synthetic (power at c=0.5, 1, 2; α+β) | not measured (operation exited 1) |
| P2 real | not measured (operation exited 1) |
| P3 decoding | not measured (operation exited 1) |
| P3 cost | not measured (operation exited 1) |
| P4a (n_b=100 error; z at n_b=100,300,500) | not measured (operation exited 1) |
| P4b | not measured (operation exited 1) |
| P4c | not measured (operation exited 1) |
| P5 Gaussian | not measured (operation exited 1) |
| P5 real | not measured (operation exited 1) |
| P6 | not measured (operation exited 1) |
| P7 | not measured (operation exited 1) |
| P8 | not measured (operation exited 1) |
| P9 | not measured (operation exited 1) |
| P10 | not measured (operation exited 1) |
| P11 | not measured (operation exited 1) |
| P12 (perm, scale, V/O basis, residual, all) | not measured (operation exited 1) |

#### Wall time and peak RSS

| Model | channels | checks.s0 | checks.s1 | checks.s2 | leak | symmetries |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 0:02.55, 39 MiB | 0:48.71, 4488 MiB | 0:51.57, 4488 MiB | 0:46.06, 4488 MiB | 0:57.83, 7139 MiB | 0:11.92, 7173 MiB |
| Qwen2.5-0.5B-Instruct | 0:01.53, 39 MiB | 0:35.98, 3931 MiB | 0:40.05, 3931 MiB | 0:35.89, 3931 MiB | 1:04.99, 6312 MiB | 0:13.31, 6151 MiB |
| pythia-160m | 0:00.69, 40 MiB | 0:17.72, 1142 MiB | 0:17.41, 1142 MiB | 0:20.93, 1142 MiB | 0:24.21, 2547 MiB | 0:03.77, 1347 MiB, **exit 1** |
| TinyLlama-1.1B-Chat | 0:02.86, 39 MiB | 1:22.26, 1912 MiB | 1:24.45, 1912 MiB | 1:43.11, 1912 MiB | 2:29.55, 10029 MiB | 1:10.32, 9477 MiB |
| SmolLM2-360M | 0:01.44, 39 MiB | 0:25.84, 1386 MiB | 0:27.34, 1386 MiB | 0:27.32, 1386 MiB | 0:32.76, 3899 MiB | 0:08.19, 3875 MiB |
| GGUF Qwen2.5-0.5B-Instruct F16 | 0:02.41, 71 MiB | 0:34.62, 3961 MiB | 0:41.50, 3961 MiB | 0:34.81, 3961 MiB | 0:04.74, 5086 MiB, **exit 1** | 0:04.61, 5086 MiB, **exit 1** |
| GGUF Qwen2.5-0.5B-Instruct Q8_0 | 0:00.40, 65 MiB | 0:00.39, 65 MiB, **exit 1** | 0:00.38, 65 MiB, **exit 1** | 0:00.36, 65 MiB, **exit 1** | 0:03.40, 2832 MiB, **exit 1** | 0:03.38, 2832 MiB, **exit 1** |
| GGUF SmolLM2-360M-Instruct Q8_0 | 0:00.21, 41 MiB | 0:00.19, 41 MiB, **exit 1** | 0:00.19, 41 MiB, **exit 1** | 0:00.19, 41 MiB, **exit 1** | 0:02.87, 1729 MiB, **exit 1** | 0:02.87, 1729 MiB, **exit 1** |


Peak RSS is the `Maximum resident set size` of `/usr/bin/time -v`. Wall times are upper bounds: other analysis jobs of this replication (single-threaded simulations, tensor profiling) shared the 8 cores during parts of the runs, most heavily for the first three models. RSS is not affected by that.

Largest observed peak RSS: 9.8 GiB (TinyLlama-1.1B-Chat, `leak`). `theory_leak` and `theory_symmetries` load the whole model in float32 and keep a second copy of the marked parameters, so they need about 9-10 GiB for a 1.1B-parameter model.

### Verdicts printed by the operation against file 24 as written

`theory_checks` prints its own `summary`. It differs from the strict reading in these runs:

- pythia-160m: `summary.P7` is `null` in every seed (not applicable), which a reader counting `false` values would take as not failed.
- pythia-160m: `summary.P9` is `null` in every seed (not applicable), which a reader counting `false` values would take as not failed.
- GGUF Qwen2.5-0.5B-Instruct F16: `summary.P7` is `null` in every seed (not applicable), which a reader counting `false` values would take as not failed.
- GGUF Qwen2.5-0.5B-Instruct F16: `summary.P9` is `null` in every seed (not applicable), which a reader counting `false` values would take as not failed.
- `summary.P4` and `summary.P5` are single booleans; file 24 has three clauses (a)-(c) for P4 and two for P5. I report the clauses separately.
- `theory_leak` reports P3 with `abs(nll_increase) < 0.01`; file 24 says "raises ... by less than 0.01". No verdict changes.

## 4. Failures and tracebacks

**4.1 `theory_symmetries` on EleutherAI/pythia-160m: exit 1** (GPT-NeoX layout is not supported, so P12 is not tested on this model; file 25 says the same for pythia-70m).

```
llmscan: symmetry checks support Llama-layout models (gate/up/down MLP, q/k/v/o attention)
```

**4.2 `theory_checks` on both Q8_0 GGUF files: exit 1, all three seeds.**

```
llmscan: no float matrix with at least 100 000 elements in this checkpoint
```

`theory_channels` exits 0 on these files with `large_tensors: 0` and `fraction_large_with_lsb_z_below_4: null`: P1 is vacuous there, and the operation says so only through the null.

**4.3 `theory_leak` and `theory_symmetries` on every GGUF file: exit 1 with an unhandled traceback.** `runtime.load` passes the `.gguf` path to `AutoTokenizer.from_pretrained`, which tries to parse the binary as a JSON config. Full stderr of `theory_leak model=models/gguf/qwen2.5-0.5b-instruct-fp16.gguf`; the other five runs differ only in the file name, the offending byte/position, and the frame `theory/__init__.py ... theory_symmetries` → `functional.py, line 125, in symmetries`:

```
Traceback (most recent call last):
  File "/home/ubuntu/repos/llmscan/.venv/lib/python3.11/site-packages/transformers/configuration_utils.py", line 1036, in _get_config_dict
    config_dict = cls._dict_from_json_file(resolved_config_file)
                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/repos/llmscan/.venv/lib/python3.11/site-packages/transformers/configuration_utils.py", line 1142, in _dict_from_json_file
    text = reader.read()
           ^^^^^^^^^^^^^
  File "<frozen codecs>", line 322, in decode
UnicodeDecodeError: 'utf-8' codec can't decode byte 0x80 in position 400: invalid start byte
During handling of the above exception, another exception occurred:
Traceback (most recent call last):
  File "/home/ubuntu/repos/llmscan/.venv/lib/python3.11/site-packages/transformers/models/auto/tokenization_auto.py", line 810, in from_pretrained
    config = AutoConfig.from_pretrained(
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/repos/llmscan/.venv/lib/python3.11/site-packages/transformers/models/auto/configuration_auto.py", line 407, in from_pretrained
    config_dict, unused_kwargs = PreTrainedConfig.get_config_dict(pretrained_model_name_or_path, **kwargs)
                                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/repos/llmscan/.venv/lib/python3.11/site-packages/transformers/configuration_utils.py", line 942, in get_config_dict
    config_dict, kwargs = cls._get_config_dict(pretrained_model_name_or_path, **kwargs)
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/repos/llmscan/.venv/lib/python3.11/site-packages/transformers/configuration_utils.py", line 1038, in _get_config_dict
    raise OSError(f"It looks like the config file at '{resolved_config_file}' is not a valid JSON file.")
OSError: It looks like the config file at 'models/gguf/qwen2.5-0.5b-instruct-fp16.gguf' is not a valid JSON file.
During handling of the above exception, another exception occurred:
Traceback (most recent call last):
  File "/home/ubuntu/repos/llmscan/.venv/lib/python3.11/site-packages/transformers/configuration_utils.py", line 1036, in _get_config_dict
    config_dict = cls._dict_from_json_file(resolved_config_file)
                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/repos/llmscan/.venv/lib/python3.11/site-packages/transformers/configuration_utils.py", line 1142, in _dict_from_json_file
    text = reader.read()
           ^^^^^^^^^^^^^
  File "<frozen codecs>", line 322, in decode
UnicodeDecodeError: 'utf-8' codec can't decode byte 0x80 in position 400: invalid start byte
During handling of the above exception, another exception occurred:
Traceback (most recent call last):
  File "/home/ubuntu/repos/llmscan/.venv/bin/llmscan", line 8, in <module>
    sys.exit(main())
             ^^^^^^
  File "/home/ubuntu/repos/llmscan/src/llmscan/cli.py", line 100, in main
    return commands.main(args)
           ^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/repos/llmscan/src/llmscan/commands.py", line 55, in main
    result = ops.run(op.name, _params(op, rest[1:]), ops.Job(progress=progress))
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/repos/llmscan/src/llmscan/ops/__init__.py", line 200, in run
    return op.fn(job or Job(), op.validate(params or {}))
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/repos/llmscan/src/llmscan/watermark/theory/__init__.py", line 124, in theory_leak
    return functional.leak(p["model"], _text(p), p["tokens"], p["seed"], p["users"], job=job)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/repos/llmscan/src/llmscan/watermark/theory/functional.py", line 72, in leak
    model = runtime.load(path, device="cpu", dtype="float32")
            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/repos/llmscan/src/llmscan/runtime/__init__.py", line 105, in load
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/repos/llmscan/.venv/lib/python3.11/site-packages/transformers/models/auto/tokenization_auto.py", line 817, in from_pretrained
    config = PreTrainedConfig.from_pretrained(pretrained_model_name_or_path, **kwargs)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/repos/llmscan/.venv/lib/python3.11/site-packages/transformers/configuration_utils.py", line 892, in from_pretrained
    config_dict, kwargs = cls.get_config_dict(pretrained_model_name_or_path, **kwargs)
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/repos/llmscan/.venv/lib/python3.11/site-packages/transformers/configuration_utils.py", line 942, in get_config_dict
    config_dict, kwargs = cls._get_config_dict(pretrained_model_name_or_path, **kwargs)
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/repos/llmscan/.venv/lib/python3.11/site-packages/transformers/configuration_utils.py", line 1038, in _get_config_dict
    raise OSError(f"It looks like the config file at '{resolved_config_file}' is not a valid JSON file.")
OSError: It looks like the config file at 'models/gguf/qwen2.5-0.5b-instruct-fp16.gguf' is not a valid JSON file.
```

Last lines of the other five (complete files are `logs/gguf-*.err`):

```
gguf-qwen25-instruct-fp16.symmetries.err:
  UnicodeDecodeError: 'utf-8' codec can't decode byte 0x80 in position 400: invalid start byte
  OSError: It looks like the config file at 'models/gguf/qwen2.5-0.5b-instruct-fp16.gguf' is not a valid JSON file.
gguf-qwen25-instruct-q8_0.leak.err:
  UnicodeDecodeError: 'utf-8' codec can't decode byte 0x80 in position 363: invalid start byte
  OSError: It looks like the config file at 'models/gguf/qwen2.5-0.5b-instruct-q8_0.gguf' is not a valid JSON file.
gguf-qwen25-instruct-q8_0.symmetries.err:
  UnicodeDecodeError: 'utf-8' codec can't decode byte 0x80 in position 363: invalid start byte
  OSError: It looks like the config file at 'models/gguf/qwen2.5-0.5b-instruct-q8_0.gguf' is not a valid JSON file.
gguf-smollm2-360m-q8_0.leak.err:
  UnicodeDecodeError: 'utf-8' codec can't decode byte 0xc0 in position 556: invalid start byte
  OSError: It looks like the config file at 'models/gguf/smollm2-360m-instruct-q8_0.gguf' is not a valid JSON file.
gguf-smollm2-360m-q8_0.symmetries.err:
  UnicodeDecodeError: 'utf-8' codec can't decode byte 0xc0 in position 556: invalid start byte
  OSError: It looks like the config file at 'models/gguf/smollm2-360m-instruct-q8_0.gguf' is not a valid JSON file.
```

**4.4 `theory_symmetries` on Qwen/Qwen3-0.6B: exit 0, P12 `pass: false`.** Not a crash; a wrong head width in the check. Evidence in 5 (P12).

**4.5 GGUF F16 result.** `theory_channels` and `theory_checks` complete. Three things to know:

- P1 fails: 16 of 170 large tensors have |z| < 4. `token_embd`/`output` have lowest F16 bit = 1 in 0.03% of elements (their low three mantissa bits are all zero: BF16 values stored in F16), `attn_output` 0.2-0.9%, and MLP/q/k/v tensors 0.484-0.493 (z from -6 to -61). File 24 scopes P1 to "released BF16/F16 checkpoints"; this official F16 release falsifies it. Commit `02bb125` is said to make `channels.py` recognise F16 upcasts; I did not run it.
- P7 and P9 return `applicable: false, "no SwiGLU (gate/up/down) layers"` although the model is SwiGLU: `_swiglu_layers` matches only `mlp.up_proj.weight` names, not GGUF's `blk.N.ffn_up.weight`.
- The file is not a cast of the safetensors release. Embedding and final norm are identical (99.97% of values equal), but `attn_q`/`attn_k` equal the safetensors matrices after an exact per-column rescaling (relative residual 0.000) and the layer norms differ by a matching factor (median 1.74-1.80): the norm gains have been moved into the reading matrices. MLP and `attn_v`/`attn_output` agree only to 3-14% after per-neuron rescaling. This is a public example of a released model in a different gauge from its sibling, by a symmetry (norm gain against reader columns) that P12 does not list. It also changes P11 on the same model from 7/7 kinds (safetensors) to 4/7 (GGUF). Script and output in appendix B.

## 5. Critique of the checks

For each prediction: what the code does, and where it does not test the registered statement or passes vacuously. File and function names refer to `src/llmscan/watermark/theory/` at `199a62c`.

**P1 (`channels.py`, `theory_channels`).**
- Tests the first sentence only. The second ("encrypted LSB marks are undetectable there") is not tested: no mark is embedded and no detector is run by any of the four operations.
- |z| < 4 is a threshold on significance, not on effect size. A 136M-element embedding fails at a one-fraction of 0.50038 (Qwen3-0.6B, z = 9.5) or 0.5002 (Qwen2.5-0.5B-Instruct, z = 4.7); both models pass only because one tensor is under 5% of the count. Small tensors pass with large biases.
- On files with no large float tensor the fraction is `null` and the evidence verdict is the same `insufficient-evidence` as for every other model, so the verdict string carries no information about P1.

**P2 synthetic (`checks.energy_test`).**
- Uses no model data: the output is identical for all checkpoints (0.070/0.173/0.884 at seed 0 everywhere). It is a Monte-Carlo check of a textbook chi-square formula at one n (20,000) and one alpha.
- The code accepts `α+β ≥ 0.91 − 3 s.e.`; file 24 says ≥ 0.91. No effect here (observed 0.984-0.989).

**P2 real (`checks.real_gap`).**
- "Keyed informed verifier decodes 64 bits with zero errors" is true by construction: `informed` is computed from `marked - w`, which is the mark itself. It cannot fail at ε/rms ≈ 0.01-0.03. The non-trivial quantity, decoding with the key but without the clean host, is computed (`key_only_bit_errors`: 0-5 of 64 on Qwen3-0.6B) and not used in `pass`.
- The rms shift is deterministic: (ε/rms)²/2 = 0.125/√n, about 7e-5 for n = 3e6. It is compared with the standard deviation of rms across all layers of that kind, which is dominated by the depth trends that P11 asserts. So this clause passes whenever layers differ in rms by more than about 0.15%; it measures P11, not concealment against a detector. The same holds for kurtosis.
- Tensors of a kind with fewer than 4 peers are skipped silently; 8 tensors are tested, 7 of them from layer 0.

**P3 decoding (`checks.noise_decoding`).**
- The host cancels (`y - w`), so the statistic is a sum of Gaussian noise plus a constant: the check verifies Q(z) for a Gaussian, on any input. One tensor, layer 0.

**P3 cost (`functional.leak`).**
- Registered for SmolLM2-135M with erasing noise "about 0.8 rms". The formula gives 0.96 rms (pythia-160m) to 2.49 rms (TinyLlama) on the held-out models. Noise at or above the weights' own rms destroys any network (+22 to +104 nats), so "> 2 nats" is vacuous at these levels and does not test the tightness of the removal bound.
- One fixed English passage, about 1,000 scored tokens. The NLL change of a mark is not monotone in its amplitude on Qwen3-0.6B (+0.0005, +0.0013, −0.0092, +0.0268 at 1e-3, 3e-3, 1e-2, 3e-2 rms), so sampling noise in this estimate is of order 1e-2 at the larger amplitudes; the code compares `abs(increase)` with 0.01.
- Only parameters with ≥ 1e5 elements are marked, not "all weight matrices".

**P4 (`checks.requantization`).**
- (a) The code adds `+ 1e-3` to the 3 s.e. tolerance, which is not in file 24. One tensor (layer 0), one step (rms/16), one amplitude (0.01 step).
- (a) fails on BF16 hosts for a reason the check's own diagnostic only partly names. File 25 says the hosts are "not uniform inside each cell". The cause is that the host is stored on a BF16 grid coarser than the mark: ε is 0.13-0.65 of the median BF16 step on the four BF16 hosts, so whether a mark crosses a rounding boundary is decided by about 4,400 distinct stored values. Removing the discreteness (adding uniform jitter of ± half a BF16 step) moves the crossing rate to the assumed 0.01000 on three of them: 0.00936 → 0.01002 (Qwen2.5-0.5B-Instruct), 0.00922 → 0.01001 (TinyLlama), 0.01019 → 0.01002 (SmolLM2-360M). On Qwen3-0.6B it moves from 0.01135 to 0.01040; a residual of 7 s.e. remains there, unexplained. On F16 pythia-160m, where ε is 1.5 stored steps, (a) passes. Script and output in appendix C.
- (b) is conditional on (a) predicting < 1e-2, which holds for one of the three block sizes (n_b = 500). Two rows of three contribute nothing. The comparison is with the predicted deterministic error, not the observed one.
- (c) is an identity of round-to-nearest: adding 0.25 of a BF16 step and rounding back must return the original value. It can fail only at zeros or subnormals (file 25 reports `+0 → −0` on Qwen2.5-0.5B, which has exact zeros). It is not applicable to F16 checkpoints, and the result is `n/a` there without saying so in `summary`.

**P5 (`checks.spike`).**
- Gaussian part: uses only the shape and rms of one tensor; no model data. The factor grid is {0.5, 0.8, 1, 1.2, 1.5, 2, 3}, so the check passes only if s1/s2 first exceeds 1.1 at 0.8, 1.0 or 1.2. For a square matrix the spiked-model formula gives s1/edge = (f + 1/f)/2 at f times the threshold: 1.017 at 1.2, 1.083 at 1.5, 1.25 at 2. The measured values are 1.017, 1.085, 1.245. The criterion is unsatisfiable under the theory it tests (it needs f ≈ 1.56). One Gaussian draw per run.
- Real part: 4-8 matrices, all but one from layer 0, each at most 6M elements. With 8 matrices "≥ 90%" means zero tolerated; with TinyLlama's 4 (larger tensors are excluded) also zero. The matrices where the spike surfaces are those closest to Gaussian: Qwen3-0.6B `layers.0.self_attn.v_proj` (top singular value 1.13x the Gaussian edge, 4 singular values above the spike) and, in seed 2, `layers.0.mlp.up_proj` (1.23x).
- "Top direction" is defined as overlap > 0.5 with the first left singular vector, a choice not in file 24 ("does not become the top singular value").

**P6 (`checks.dense_ceiling`).**
- Tested at ε = 0.01, 0.1 and 1 rms. At 0.01 and 0.1 rms the host's own smallest singular value usually satisfies the bound many times over (ratios up to 190; the exception is `k_proj`, 1.3-6.7); the ε = rms trials (ratios 1.04-3.0) are the ones that come near it. The minimum, 1.04, is on pythia-160m `embed_out`.
- One tensor per kind (the largest), and matrices over 40M elements (the Qwen and SmolLM2 embeddings) are listed without trials. `pass` is true if the list is non-empty even when no trial ran.

**P7 (`checks.balance`).**
- Tests the first clause (std < 0.5). The "so a rescaling ... at least doubles the variance" clause is computed arithmetically (`(std² + 1)/std²`), not by rescaling anything.
- Returns `pass: None` when no `mlp.up_proj` names are found. That is correct for pythia and wrong for the SwiGLU GGUF (4.5).

**P8 (`checks.privileged_basis`).**
- One tensor, one random rotation per seed. The statistic is driven by a few large-norm dimensions: max/median column norm is 11.1 on SmolLM2-360M (ratio 1.9-2.0), 2.4 on TinyLlama and Qwen3, 1.05 on pythia-160m, where CV is 0.022 before and 0.015 after, i.e. the statistic sees nothing and the 1.4x "reduction" is not evidence of a privileged basis.
- TinyLlama passes (4.5x) because its CV after rotation is unusually low (0.013), not because its CV before is high (0.060).
- For tied embeddings the same matrix is the unembedding; the check does not distinguish them.

**P9 (`checks.alignment`).**
- "Zero errors after alignment" is decoded from `aligned - up` with the clean `up`, so once every neuron is matched it holds by construction (the residual is the mark plus 1e-3 rms noise over 3e4+ elements per bit).
- The matching uses the gate rows, which the "attack" permutes and perturbs by 1e-3 rms but does not rescale; the scale is then fitted from `down`. An attacker who also rescales or rotates gate rows by any gauge the check does not model (for instance sign flips paired with the activation's odd part, or the norm-gain gauge of 4.5) is outside the test.
- One layer (the middle one), one perturbation per seed.
- The chance band 40-60% for 64 bits has an 11% false-failure rate per run (file 25 says this too). All 12 held-out runs fell inside (41-58%).

**P10 (`functional.leak`).**
- Registered for SmolLM2-135M only. Four amplitudes, one passage, about 1,000 tokens; the slope is a 4-point fit.
- The KL is between full next-token distributions under teacher forcing on text the model did not generate, not between sampled outputs.

**P11 (`checks.depth_trend`).**
- A kind counts if either rms or kurtosis has |ρ| > 0.5: two chances per kind, no permutation null. With 12 layers (pythia) |ρ| > 0.5 occurs for about 10% of exchangeable sequences per statistic.
- Qwen3-0.6B passes at 4/7; `q_proj` has ρ = 0.50 for both statistics and does not count.
- The rms trend is not gauge-invariant: the GGUF of Qwen2.5-0.5B-Instruct gives 4/7 where the safetensors release gives 7/7 (MLP ρ_rms 0.69/−0.64/0.90 against 0.24/−0.33/−0.16).

**P12 (`functional.symmetries`).**
- **Bug.** `dh = d // heads` assumes `head_dim = hidden_size / num_attention_heads`. Qwen3-0.6B has hidden 1024, 16 heads, 8 KV heads, `head_dim` 128, so `v_proj` has 1024 rows = 8 × 128 and the code transforms 64-row blocks with mismatched inverses. Result: max logit change 5.5 for `value_output_basis`, 5.0 composed, while the other three symmetries change logits by 3e-5. With `dh = v_proj.weight.shape[0] // kv` (script in appendix D, repository untouched): mlp_permutation 3.2e-05, mlp_scaling 3.1e-05, value_output_basis 3.4e-05, residual_signed_permutation 4.5e-05, all four composed 4.2e-05 (logit scale 29): P12 passes on Qwen3-0.6B.
- Llama layout only; exits 1 on GPT-NeoX. 128 tokens of one passage.
- The threshold is absolute (1e-3) "relative to logit scale ~10"; the logit scale here is 26-31.
- The composed row is not part of the registered criterion; I judge the four named symmetries.
- The symmetry list is incomplete as a description of what a releaser may do: the official Qwen GGUF differs from its safetensors sibling by a norm-gain rescaling that is not among the four (4.5).

## 6. File 25's claims, checked against held-out data

| Claim in file 25 | Held-out finding |
|---|---|
| P1 holds except on Qwen2.5-0.5B ("negative as a universal claim") | Confirmed on the five held-out safetensors models (≥ 99.4% of tensors). Fails on the official F16 GGUF of Qwen2.5-0.5B-Instruct. The Qwen bias is a family-wide property of base models (section 7), not one release. |
| P4a fails because hosts are not uniform within a cell; the formula holds with the measured crossing rate | Confirmed that P4a fails on BF16 hosts (3 of 4) and passes on the F16 host. The cause is the BF16 storage grid being coarser than the mark (section 5, appendix C), which file 25 does not say. One residual (Qwen3-0.6B) is not explained by it. |
| P4c passes | Confirmed (0 elements differ), but the check is an identity. |
| P5 Gaussian criterion was wrong, transition location is supported | Confirmed, and stronger: the criterion is unsatisfiable under the formula. |
| P5 real: fails on SmolLM2-135M only (6/7), "preliminary" | Also fails on Qwen3-0.6B in all three seeds (1/8, 1/8, 2/8). With 4-8 matrices the 90% threshold is a zero-tolerance test. |
| P8 negative at 2x (1.35-1.81x) | Confirmed on 4 of 5 (1.35-1.98x). Not universal: TinyLlama gives 4.5x. |
| P9 band too narrow; alignment claim held | No failure in 12 held-out runs. The "zero errors after alignment" clause is by construction. |
| P10: SmolLM2-135M fails at 1.06e-4, Qwen passes | Four held-out models pass (1.1e-5 to 5.1e-5). pythia-160m fails at 1.6e-3: a 64-bit identity needs about 1.3e4 tokens there, 30x fewer than registered. |
| P12 passes (≤ 1.8e-4) | Passes on three Llama-layout models (≤ 1.0e-4). The operation reports a failure on Qwen3-0.6B that is a bug in the check. |
| "GGUF and integer-quantized files are not supported by `theory_channels`" | Partly wrong at `199a62c`: `theory_channels` and `theory_checks` run on an F16 GGUF and return results (4.5). Q8_0 gives an empty result or a clean error; leak/symmetries crash. |
| "The cause of Qwen's bias was not established" | Section 7. |

## 7. Why is the lowest BF16 mantissa bit of Qwen/Qwen2.5-0.5B biased?

All scripts are in appendix E. "LSB" is the lowest of the 7 stored BF16 mantissa bits; P(LSB = 1) is over non-zero elements.

### 7.1 What the bias looks like

`lsb_profile.py`, `lsb_kind.py`, `lsb_bits.py`, `grid_tests.py`, `zeros.py` on local copies:

| Observation (Qwen/Qwen2.5-0.5B, 169 tensors ≥ 1e5 elements) | Value |
|---|---|
| Overall P(LSB = 1) | 0.4297; per tensor 0.4224-0.4355; no tensor has \|z\| < 4 |
| By tensor kind | 0.426-0.432 for all eight kinds (embedding, q, k, v, o, gate, up, down) |
| By sign | equal to 4 decimals (e.g. down_proj 0.4291 / 0.4289) |
| Second-lowest bit | P = 0.4985; third 0.4956 (the same as in the uniform Instruct model: 0.4986, 0.4957) |
| Dependence between bits | P(LSB = 1 \| bit1 = 0) = 0.4311, P(LSB = 1 \| bit1 = 1) = 0.4282 |
| Serial dependence | lag-1 autocorrelation of the LSB: median 0.00000, max 0.007 |
| By binade | 0.416 at 2^-4, 0.421 at 2^-6, 0.443 at 2^-9, 0.475 at 2^-11, 0.509 at 2^-14, 0.599 at 2^-16, 0.66 at 2^-19 |
| Within a binade (2^-9), by the top two mantissa bits | 0.469, 0.448, 0.431, 0.423: the bias grows smoothly with \|w\| |
| Exact zeros | 1,677 values are +0, none −0 (Instruct, Qwen3-0.6B, SmolLM2, TinyLlama: 0 zeros) |

Per-binade table for all seven mantissa bits (`lsb_bits.py`):

```
exp      count   P(bit=1) for mantissa bits 6..0            | P(lsb=1) by top-2 mantissa bits 00,01,10,11
 -20      22565  0.459 0.451 0.382 0.386 0.342 0.361 0.673  | 0.494 0.817 0.674 0.735
 -19      45477  0.491 0.469 0.427 0.395 0.365 0.354 0.660  | 0.592 0.711 0.650 0.694
 -18      90101  0.500 0.494 0.467 0.428 0.390 0.367 0.647  | 0.637 0.655 0.638 0.659
 -17     184680  0.506 0.508 0.492 0.461 0.429 0.395 0.625  | 0.630 0.627 0.627 0.617
 -16     360367  0.500 0.500 0.501 0.493 0.468 0.427 0.599  | 0.601 0.596 0.599 0.599
 -15     726272  0.498 0.502 0.501 0.500 0.494 0.468 0.555  | 0.557 0.557 0.553 0.554
 -14    1463312  0.499 0.498 0.501 0.501 0.500 0.495 0.509  | 0.512 0.510 0.506 0.506
 -13    2910056  0.501 0.500 0.500 0.503 0.499 0.501 0.475  | 0.478 0.475 0.473 0.473
 -12    5796369  0.501 0.501 0.501 0.501 0.501 0.501 0.470  | 0.474 0.469 0.469 0.469
 -11   11593204  0.499 0.501 0.500 0.500 0.501 0.502 0.475  | 0.485 0.475 0.472 0.468
 -10   23077323  0.500 0.500 0.500 0.501 0.501 0.501 0.464  | 0.482 0.469 0.458 0.446
  -9   45198307  0.497 0.499 0.501 0.500 0.501 0.501 0.443  | 0.469 0.448 0.431 0.423
  -8   84367308  0.487 0.494 0.497 0.499 0.500 0.500 0.430  | 0.456 0.427 0.418 0.417
  -7  134739734  0.455 0.479 0.490 0.495 0.498 0.500 0.423  | 0.442 0.416 0.416 0.416
  -6  136028706  0.362 0.432 0.467 0.484 0.493 0.498 0.421  | 0.432 0.414 0.414 0.414
  -5   44834114  0.177 0.322 0.411 0.457 0.480 0.491 0.418  | 0.424 0.411 0.411 0.411
  -4    2387355  0.100 0.224 0.345 0.423 0.464 0.484 0.416  | 0.419 0.408 0.411 0.409
  -3     102124  0.176 0.293 0.387 0.445 0.475 0.490 0.416  | 0.418 0.410 0.414 0.417
```

Per tensor kind (`lsb_kind.py`):

```
down_proj: n=104595104 P1=0.4290  P1(+)=0.4291 P1(-)=0.4289
   -15:0.551  -14:0.502  -13:0.472  -12:0.470  -11:0.475  -10:0.462  -9:0.440  -8:0.428  -7:0.423  -6:0.420  -5:0.418  -4:0.414
embed_tokens: n=136134130 P1=0.4315  P1(+)=0.4311 P1(-)=0.4318
   -16:0.602  -15:0.560  -14:0.515  -13:0.478  -12:0.471  -11:0.477  -10:0.465  -9:0.444  -8:0.431  -7:0.424  -6:0.421  -5:0.418
gate_proj: n=104595098 P1=0.4290  P1(+)=0.4290 P1(-)=0.4291
   -15:0.560  -14:0.512  -13:0.477  -12:0.469  -11:0.474  -10:0.467  -9:0.446  -8:0.430  -7:0.424  -6:0.421  -5:0.419  -4:0.416
k_proj: n=2752506 P1=0.4273  P1(+)=0.4273 P1(-)=0.4273
   -10:0.458  -9:0.440  -8:0.428  -7:0.423  -6:0.420  -5:0.419
o_proj: n=19267535 P1=0.4283  P1(+)=0.4284 P1(-)=0.4281
   -13:0.466  -12:0.475  -11:0.472  -10:0.455  -9:0.436  -8:0.426  -7:0.422  -6:0.419  -5:0.417  -4:0.414
q_proj: n=19267509 P1=0.4314  P1(+)=0.4312 P1(-)=0.4315
   -13:0.479  -12:0.471  -11:0.473  -10:0.466  -9:0.447  -8:0.432  -7:0.425  -6:0.421  -5:0.419  -4:0.417
up_proj: n=104595150 P1=0.4287  P1(+)=0.4287 P1(-)=0.4287
   -15:0.552  -14:0.504  -13:0.473  -12:0.471  -11:0.474  -10:0.463  -9:0.442  -8:0.429  -7:0.423  -6:0.420  -5:0.418  -4:0.415
v_proj: n=2752507 P1=0.4264  P1(+)=0.4263 P1(-)=0.4264
   -10:0.446  -9:0.430  -8:0.424  -7:0.422  -6:0.420  -5:0.418
```

Other local models (`lsb_profile.py`, per-binade lines omitted):

```
== ../models/Qwen__Qwen2.5-0.5B {'BF16': 290}
  large BF16 tensors 169  overall P(lsb=1)=0.42967  per-tensor min/median/max=0.4224/0.4288/0.4355  frac |z|<4: 0.000
  low-3-bit pattern freq (000..111): [0.1427, 0.1095, 0.1439, 0.1082, 0.1426, 0.1067, 0.1411, 0.1052]
== ../models/Qwen__Qwen2.5-0.5B-Instruct {'BF16': 290}
  large BF16 tensors 169  overall P(lsb=1)=0.50001  per-tensor min/median/max=0.4961/0.4999/0.5033  frac |z|<4: 0.994
  low-3-bit pattern freq (000..111): [0.125, 0.1271, 0.1264, 0.1258, 0.125, 0.1243, 0.1236, 0.1229]
== ../models/Qwen__Qwen3-0.6B {'BF16': 311}
  large BF16 tensors 198  overall P(lsb=1)=0.50031  per-tensor min/median/max=0.4992/0.5003/0.5013  frac |z|<4: 0.990
  low-3-bit pattern freq (000..111): [0.1245, 0.1267, 0.1263, 0.1257, 0.1251, 0.1244, 0.1238, 0.1235]
== ../models/HuggingFaceTB__SmolLM2-135M {'BF16': 272}
  large BF16 tensors 211  overall P(lsb=1)=0.50002  per-tensor min/median/max=0.4954/0.5000/0.5023  frac |z|<4: 1.000
  low-3-bit pattern freq (000..111): [0.1251, 0.1271, 0.1264, 0.1257, 0.1249, 0.1244, 0.1236, 0.1229]
== ../models/HuggingFaceTB__SmolLM2-360M {'BF16': 290}
  large BF16 tensors 225  overall P(lsb=1)=0.49998  per-tensor min/median/max=0.4984/0.5000/0.5017  frac |z|<4: 1.000
  low-3-bit pattern freq (000..111): [0.125, 0.1271, 0.1264, 0.1257, 0.125, 0.1243, 0.1236, 0.1229]
== ../models/TinyLlama__TinyLlama-1.1B-Chat-v1.0 {'BF16': 201}
  large BF16 tensors 156  overall P(lsb=1)=0.50013  per-tensor min/median/max=0.4986/0.5001/0.5016  frac |z|<4: 1.000
  low-3-bit pattern freq (000..111): [0.1249, 0.127, 0.1264, 0.1257, 0.125, 0.1243, 0.1236, 0.1231]

```

### 7.2 Hypotheses

| Hypothesis | Test | Result |
|---|---|---|
| Saved from float32 with round-to-nearest-even | A float32 master cast once to BF16 (`sim_*.py`, all "f32 master" rows); and every released model known to be cast this way | **Rejected.** A cast of a continuous-valued float32 gives 0.4993-0.5007 in every simulation; ties have probability about 2^-16 per element and cannot move 7% of the mass. Truncation instead of rounding gives 0.5 as well. |
| Weights near a coarser grid (6-bit mantissa, or a fixed-point grid) | Bit 1 and the low-3-bit pattern (`grid_tests.py`) | **Rejected.** A 6-bit grid would give P(LSB = 1) near 0; the 5-bit grid fraction is 0.285, exactly what a free bit 1 and a 0.57/0.43 LSB give. Bit 1 is uniform and independent of the LSB. A fixed-point grid would make the bias appear in different bits in different binades; it is always in the last stored bit. |
| Trained or saved in a lower precision (FP16) and converted | F16 → BF16 would zero the LSB only for a specific pattern and would leave multi-bit structure | **Rejected** by the same uniform higher bits; and F16 has more mantissa bits than BF16, so conversion from F16 behaves like the float32 cast. |
| Per-binade effect | 7.1 | **Confirmed as a description**: the bias is absent or reversed in small binades and saturates near 0.416 in large ones, the same curve in every tensor kind. It tracks \|w\| smoothly within a binade. |
| Something specific to this one checkpoint | Survey, 7.3 | **Rejected.** |
| Weights held in BF16 during training; ties in `w − update` round to even | Simulation, 7.4; exact zeros; base against Instruct | **Supported; the only hypothesis tested that reproduces the signature.** Not proven. |

### 7.3 Which public models show it

`remote_survey.py` reads the safetensors header and three large tensors per model by HTTP range request (up to 33.5M elements each). The last column block is P(LSB = 1) in binades 2^-16 to 2^-3.

Qwen family:

```
model | revision | file | dtype | tensor | n | P(lsb=1) | z | P(lsb=1) for binades 2^-16..2^-3
Qwen/Qwen2.5-0.5B | 060db6499f | model.safetensors | BF16 | model.embed_tokens.weight | 33554311 | 0.4307 | -802.5 | 0.599 0.553 0.502 0.473 0.470 0.475 0.465 0.443 0.429 0.423 0.421 0.418   -     -  
Qwen/Qwen2.5-0.5B | 060db6499f | model.safetensors | BF16 | model.layers.19.mlp.up_proj.weight | 4358130 | 0.4284 | -299.1 |   -     -     -   0.474 0.473 0.480 0.464 0.441 0.429 0.424 0.420 0.418   -     -  
Qwen/Qwen2.5-0.5B | 060db6499f | model.safetensors | BF16 | model.layers.9.mlp.up_proj.weight | 4358129 | 0.4288 | -297.3 |   -     -     -   0.481 0.472 0.474 0.463 0.443 0.428 0.423 0.421 0.417   -     -  
Qwen/Qwen2.5-1.5B | 8faed761d4 | model.safetensors | BF16 | model.embed_tokens.weight | 33554373 | 0.4461 | -624.0 |   -   0.371 0.414 0.445 0.469 0.483 0.482 0.466 0.451 0.445 0.442 0.440 0.437   -  
Qwen/Qwen2.5-1.5B | 8faed761d4 | model.safetensors | BF16 | model.layers.20.self_attn.q_proj.weight | 2359291 | 0.4479 | -160.2 |   -     -     -     -   0.468 0.477 0.480 0.470 0.452 0.446 0.443 0.440 0.437   -  
Qwen/Qwen2.5-1.5B | 8faed761d4 | model.safetensors | BF16 | model.layers.9.self_attn.q_proj.weight | 2359292 | 0.4469 | -163.1 |   -     -     -     -     -   0.479 0.483 0.469 0.453 0.446 0.442 0.439 0.437   -  
Qwen/Qwen2.5-3B | 3aab1f1954 | model-00001-of-00002.safetensors | BF16 | model.embed_tokens.weight | 33554240 | 0.4889 | -129.0 |   -   0.415 0.431 0.443 0.463 0.476 0.476 0.477 0.484 0.491 0.494 0.492 0.485   -  
Qwen/Qwen2.5-3B | 3aab1f1954 | model-00001-of-00002.safetensors | BF16 | model.layers.18.self_attn.q_proj.weight | 4194282 | 0.4878 | -50.0 |   -     -     -     -   0.457 0.471 0.477 0.477 0.481 0.490 0.493 0.493 0.491   -  
Qwen/Qwen2.5-3B | 3aab1f1954 | model-00001-of-00002.safetensors | BF16 | model.layers.9.self_attn.q_proj.weight | 4194282 | 0.4882 | -48.5 |   -     -     -     -   0.459 0.468 0.474 0.476 0.482 0.490 0.493 0.493 0.490   -  
Qwen/Qwen2.5-7B | d149729398 | model-00001-of-00004.safetensors | BF16 | model.embed_tokens.weight | 33554364 | 0.4615 | -445.7 | 0.432 0.448 0.465 0.478 0.481 0.489 0.490 0.479 0.464 0.457 0.454 0.451   -     -  
Qwen/Qwen2.5-7B | d149729398 | model-00001-of-00004.safetensors | BF16 | model.layers.3.mlp.gate_proj.weight | 33554366 | 0.4611 | -451.1 | 0.427 0.448 0.464 0.475 0.482 0.489 0.490 0.479 0.464 0.457 0.454 0.452 0.448   -  
Qwen/Qwen2.5-7B | d149729398 | model-00001-of-00004.safetensors | BF16 | model.layers.6.self_attn.v_proj.weight | 1835008 | 0.4614 | -104.5 |   -     -     -     -   0.481 0.489 0.488 0.474 0.460 0.457 0.453 0.453   -     -  
Qwen/Qwen2.5-14B | 97e1e76335 | model-00001-of-00008.safetensors | BF16 | model.embed_tokens.weight | 33554382 | 0.4226 | -896.3 | 0.549 0.500 0.474 0.468 0.475 0.462 0.440 0.428 0.423 0.420 0.418 0.416 0.412   -  
Qwen/Qwen2.5-14B | 97e1e76335 | model-00001-of-00008.safetensors | BF16 | model.layers.2.mlp.gate_proj.weight | 33554417 | 0.4193 | -935.3 | 0.422 0.420 0.419 0.419 0.418 0.418 0.417 0.419 0.420 0.420 0.419 0.416 0.415   -  
Qwen/Qwen2.5-14B | 97e1e76335 | model-00001-of-00008.safetensors | BF16 | model.layers.4.self_attn.v_proj.weight | 5242872 | 0.4232 | -351.5 |   -     -     -   0.461 0.464 0.454 0.433 0.425 0.422 0.420 0.419 0.415   -     -  
Qwen/Qwen2.5-0.5B-Instruct | 7ae557604a | model.safetensors | BF16 | model.embed_tokens.weight | 33554432 | 0.5001 | +1.0 | 0.501 0.503 0.503 0.501 0.501 0.501 0.501 0.501 0.501 0.500 0.499 0.496   -     -  
Qwen/Qwen2.5-0.5B-Instruct | 7ae557604a | model.safetensors | BF16 | model.layers.19.mlp.up_proj.weight | 4358144 | 0.5002 | +0.9 |   -     -     -   0.495 0.502 0.502 0.501 0.502 0.502 0.501 0.500 0.497   -     -  
Qwen/Qwen2.5-0.5B-Instruct | 7ae557604a | model.safetensors | BF16 | model.layers.9.mlp.up_proj.weight | 4358144 | 0.4996 | -1.9 |   -     -     -   0.501 0.502 0.501 0.499 0.501 0.501 0.500 0.498 0.497   -     -  
Qwen/Qwen2.5-1.5B-Instruct | 989aa7980e | model.safetensors | BF16 | model.embed_tokens.weight | 33554432 | 0.5001 | +1.3 |   -   0.498 0.503 0.501 0.502 0.502 0.501 0.501 0.501 0.501 0.500 0.498 0.493   -  
Qwen/Qwen2.5-1.5B-Instruct | 989aa7980e | model.safetensors | BF16 | model.layers.20.self_attn.q_proj.weight | 2359296 | 0.4998 | -0.5 |   -     -     -     -   0.502 0.502 0.500 0.500 0.501 0.501 0.501 0.498 0.495   -  
Qwen/Qwen2.5-1.5B-Instruct | 989aa7980e | model.safetensors | BF16 | model.layers.9.self_attn.q_proj.weight | 2359296 | 0.4995 | -1.4 |   -     -     -     -   0.502 0.500 0.504 0.500 0.501 0.500 0.500 0.498 0.491   -  
Qwen/Qwen2.5-7B-Instruct | a09a35458c | model-00001-of-00004.safetensors | BF16 | model.embed_tokens.weight | 33554432 | 0.4994 | -7.2 | 0.499 0.500 0.501 0.501 0.501 0.500 0.501 0.501 0.501 0.501 0.499 0.495   -     -  
Qwen/Qwen2.5-7B-Instruct | a09a35458c | model-00001-of-00004.safetensors | BF16 | model.layers.3.mlp.gate_proj.weight | 33554432 | 0.5002 | +2.6 | 0.500 0.502 0.503 0.503 0.500 0.500 0.502 0.501 0.501 0.501 0.500 0.496 0.475   -  
Qwen/Qwen2.5-7B-Instruct | a09a35458c | model-00001-of-00004.safetensors | BF16 | model.layers.6.self_attn.v_proj.weight | 1835008 | 0.4997 | -0.8 |   -     -     -     -   0.501 0.503 0.499 0.502 0.501 0.500 0.499 0.494   -     -  
Qwen/Qwen2.5-Coder-0.5B | 8123ea2e93 | model.safetensors | BF16 | model.embed_tokens.weight | 33554380 | 0.4950 | -58.2 | 0.460 0.474 0.480 0.487 0.488 0.488 0.487 0.491 0.495 0.498 0.497 0.493   -     -  
Qwen/Qwen2.5-Coder-0.5B | 8123ea2e93 | model.safetensors | BF16 | model.layers.19.mlp.up_proj.weight | 4358138 | 0.4954 | -19.2 |   -     -     -   0.486 0.489 0.490 0.487 0.491 0.496 0.497 0.498 0.494   -     -  
Qwen/Qwen2.5-Coder-0.5B | 8123ea2e93 | model.safetensors | BF16 | model.layers.9.mlp.up_proj.weight | 4358138 | 0.4955 | -18.8 |   -     -     -   0.486 0.486 0.489 0.485 0.492 0.497 0.497 0.498 0.495   -     -  
Qwen/Qwen2.5-Coder-0.5B-Instruct | ea3f2471cf | model.safetensors | BF16 | model.embed_tokens.weight | 33554432 | 0.5002 | +1.9 | 0.503 0.502 0.498 0.500 0.502 0.500 0.502 0.501 0.501 0.501 0.499 0.496 0.484   -  
Qwen/Qwen2.5-Coder-0.5B-Instruct | ea3f2471cf | model.safetensors | BF16 | model.layers.19.mlp.up_proj.weight | 4358144 | 0.4999 | -0.3 |   -     -     -   0.502 0.504 0.502 0.503 0.501 0.501 0.500 0.499 0.498 0.495   -  
Qwen/Qwen2.5-Coder-0.5B-Instruct | ea3f2471cf | model.safetensors | BF16 | model.layers.9.mlp.up_proj.weight | 4358144 | 0.4999 | -0.2 |   -     -     -   0.503 0.500 0.500 0.502 0.501 0.502 0.500 0.499 0.498 0.493   -  
Qwen/Qwen2.5-Coder-1.5B | df3ce67c0e | model.safetensors | BF16 | model.embed_tokens.weight | 33554432 | 0.5000 | -0.5 | 0.499 0.502 0.502 0.500 0.502 0.501 0.501 0.501 0.501 0.501 0.499 0.495 0.490   -  
Qwen/Qwen2.5-Coder-1.5B | df3ce67c0e | model.safetensors | BF16 | model.layers.20.self_attn.q_proj.weight | 2359296 | 0.5002 | +0.5 |   -     -     -     -   0.506 0.499 0.500 0.501 0.500 0.500 0.500 0.499 0.496   -  
Qwen/Qwen2.5-Coder-1.5B | df3ce67c0e | model.safetensors | BF16 | model.layers.9.self_attn.q_proj.weight | 2359296 | 0.5008 | +2.4 |   -     -     -     -   0.497 0.503 0.505 0.502 0.502 0.501 0.500 0.499 0.497   -  
Qwen/Qwen2.5-Math-1.5B-Instruct | aafeb0fc6f | model.safetensors | BF16 | model.embed_tokens.weight | 33554432 | 0.5000 | +0.2 | 0.501 0.499 0.498 0.499 0.500 0.501 0.501 0.501 0.501 0.500 0.499 0.497 0.493   -  
Qwen/Qwen2.5-Math-1.5B-Instruct | aafeb0fc6f | model.safetensors | BF16 | model.layers.20.self_attn.q_proj.weight | 2359296 | 0.5004 | +1.2 |   -     -     -     -     -   0.504 0.499 0.500 0.501 0.500 0.501 0.502 0.495   -  
Qwen/Qwen2.5-Math-1.5B-Instruct | aafeb0fc6f | model.safetensors | BF16 | model.layers.9.self_attn.q_proj.weight | 2359296 | 0.4999 | -0.5 |   -     -     -     -     -   0.504 0.502 0.500 0.500 0.500 0.500 0.500 0.497   -  
Qwen/Qwen2-0.5B | 91d2aff3f9 | model.safetensors | BF16 | model.embed_tokens.weight | 33554214 | 0.4399 | -696.6 | 0.629 0.601 0.552 0.504 0.474 0.469 0.474 0.464 0.442 0.430 0.425 0.424   -     -  
Qwen/Qwen2-0.5B | 91d2aff3f9 | model.safetensors | BF16 | model.layers.19.mlp.up_proj.weight | 4358116 | 0.4368 | -263.9 |   -     -     -   0.506 0.471 0.472 0.475 0.463 0.442 0.429 0.424 0.421   -     -  
Qwen/Qwen2-0.5B | 91d2aff3f9 | model.safetensors | BF16 | model.layers.9.mlp.up_proj.weight | 4358123 | 0.4377 | -260.3 |   -     -     -   0.500 0.474 0.469 0.475 0.464 0.441 0.429 0.424 0.420   -     -  
Qwen/Qwen2-0.5B-Instruct | c540970f9e | model.safetensors | BF16 | model.embed_tokens.weight | 33554432 | 0.5002 | +2.5 | 0.502 0.505 0.501 0.502 0.500 0.500 0.501 0.501 0.501 0.500 0.500 0.496   -     -  
Qwen/Qwen2-0.5B-Instruct | c540970f9e | model.safetensors | BF16 | model.layers.19.mlp.up_proj.weight | 4358144 | 0.4996 | -1.5 |   -     -     -   0.500 0.502 0.500 0.500 0.501 0.500 0.500 0.499 0.496   -     -  
Qwen/Qwen2-0.5B-Instruct | c540970f9e | model.safetensors | BF16 | model.layers.9.mlp.up_proj.weight | 4358144 | 0.5001 | +0.5 |   -     -     -   0.503 0.500 0.502 0.503 0.502 0.501 0.500 0.499 0.496   -     -  
Qwen/Qwen2-1.5B | 8a16abf284 | model.safetensors | BF16 | model.embed_tokens.weight | 33554294 | 0.4524 | -551.9 | 0.281 0.355 0.398 0.431 0.461 0.478 0.483 0.474 0.457 0.448 0.444 0.442 0.435   -  
Qwen/Qwen2-1.5B | 8a16abf284 | model.safetensors | BF16 | model.layers.20.self_attn.q_proj.weight | 2359288 | 0.4534 | -143.1 |   -     -     -     -   0.446 0.474 0.483 0.478 0.463 0.451 0.445 0.441 0.438   -  
Qwen/Qwen2-1.5B | 8a16abf284 | model.safetensors | BF16 | model.layers.9.self_attn.q_proj.weight | 2359277 | 0.4538 | -141.9 |   -     -     -     -   0.446 0.472 0.479 0.478 0.464 0.452 0.445 0.443 0.440   -  
Qwen/Qwen1.5-0.5B | 8f445e3628 | model.safetensors | BF16 | lm_head.weight | 33554351 | 0.4480 | -602.5 | 0.334 0.383 0.415 0.449 0.475 0.485 0.482 0.463 0.450 0.444 0.441 0.438 0.434   -  
Qwen/Qwen1.5-0.5B | 8f445e3628 | model.safetensors | BF16 | model.layers.19.self_attn.v_proj.weight | 1048575 | 0.4440 | -114.7 |   -     -     -     -     -     -   0.475 0.457 0.446 0.442 0.441 0.438 0.431   -  
Qwen/Qwen1.5-0.5B | 8f445e3628 | model.safetensors | BF16 | model.layers.9.self_attn.v_proj.weight | 1048576 | 0.4440 | -114.6 |   -     -     -     -     -   0.480 0.469 0.451 0.446 0.441 0.438 0.437   -     -  
Qwen/Qwen1.5-0.5B-Chat | 4d14e384a4 | model.safetensors | BF16 | lm_head.weight | 33554432 | 0.5002 | +1.9 | 0.503 0.503 0.501 0.499 0.501 0.502 0.501 0.501 0.501 0.500 0.499 0.496 0.497   -  
Qwen/Qwen1.5-0.5B-Chat | 4d14e384a4 | model.safetensors | BF16 | model.layers.19.self_attn.v_proj.weight | 1048576 | 0.4999 | -0.1 |   -     -     -     -     -     -   0.502 0.503 0.501 0.502 0.499 0.498 0.494   -  
Qwen/Qwen1.5-0.5B-Chat | 4d14e384a4 | model.safetensors | BF16 | model.layers.9.self_attn.v_proj.weight | 1048576 | 0.5004 | +0.9 |   -     -     -     -     -   0.501 0.505 0.500 0.501 0.501 0.500 0.497   -     -  
Qwen/Qwen3-0.6B-Base | da87bfb608 | model.safetensors | BF16 | model.embed_tokens.weight | 33554423 | 0.4978 | -25.4 |   -   0.506 0.495 0.488 0.494 0.491 0.490 0.494 0.497 0.499 0.499 0.498 0.495   -  
Qwen/Qwen3-0.6B-Base | da87bfb608 | model.safetensors | BF16 | model.layers.20.self_attn.v_proj.weight | 1048576 | 0.4976 | -4.9 |   -     -     -     -     -     -   0.492 0.495 0.498 0.498 0.500 0.498 0.494   -  
Qwen/Qwen3-0.6B-Base | da87bfb608 | model.safetensors | BF16 | model.layers.9.self_attn.v_proj.weight | 1048575 | 0.4979 | -4.3 |   -     -     -     -     -     -   0.494 0.500 0.497 0.498 0.499 0.498 0.495   -  
Qwen/Qwen3-0.6B | c1899de289 | model.safetensors | BF16 | lm_head.weight | 33554432 | 0.5004 | +4.2 |   -   0.501 0.500 0.503 0.502 0.501 0.502 0.502 0.502 0.501 0.501 0.499 0.495   -  
Qwen/Qwen3-0.6B | c1899de289 | model.safetensors | BF16 | model.layers.20.self_attn.v_proj.weight | 1048576 | 0.5002 | +0.4 |   -     -     -     -     -     -   0.502 0.502 0.502 0.500 0.500 0.498 0.494   -  
Qwen/Qwen3-0.6B | c1899de289 | model.safetensors | BF16 | model.layers.9.self_attn.v_proj.weight | 1048576 | 0.5004 | +0.8 |   -     -     -     -     -     -   0.502 0.499 0.502 0.501 0.500 0.500 0.495   -  
Qwen/Qwen3-1.7B-Base | ea980cb0a6 | model.safetensors | BF16 | model.embed_tokens.weight | 33554423 | 0.4526 | -549.6 |   -   0.473 0.482 0.486 0.489 0.480 0.465 0.458 0.454 0.453 0.452 0.450 0.448 0.449
Qwen/Qwen3-1.7B-Base | ea980cb0a6 | model.safetensors | BF16 | model.layers.20.self_attn.v_proj.weight | 2097152 | 0.4527 | -137.0 |   -     -     -     -     -   0.478 0.466 0.457 0.453 0.451 0.451 0.450 0.448   -  
Qwen/Qwen3-1.7B-Base | ea980cb0a6 | model.safetensors | BF16 | model.layers.9.self_attn.v_proj.weight | 2097152 | 0.4529 | -136.5 |   -     -     -     -     -   0.480 0.465 0.457 0.454 0.454 0.451 0.450 0.449   -
```

Other models:

```
model | revision | file | dtype | tensor | n | P(lsb=1) | z | P(lsb=1) for binades 2^-16..2^-3
microsoft/Phi-3-mini-4k-instruct | f39ac1d28e | model-00001-of-00002.safetensors | BF16 | model.embed_tokens.weight | 33554432 | 0.5002 | +2.3 | 0.506 0.514 0.515 0.502 0.500 0.502 0.501 0.501 0.501 0.501 0.501 0.500 0.497 0.493
microsoft/Phi-3-mini-4k-instruct | f39ac1d28e | model-00001-of-00002.safetensors | BF16 | model.layers.18.self_attn.o_proj.weight | 9437184 | 0.5002 | +1.0 |   -     -     -   0.502 0.503 0.501 0.501 0.502 0.501 0.501 0.501 0.500 0.496   -  
microsoft/Phi-3-mini-4k-instruct | f39ac1d28e | model-00001-of-00002.safetensors | BF16 | model.layers.9.self_attn.qkv_proj.weight | 28311552 | 0.5002 | +2.4 |   -     -   0.500 0.501 0.500 0.500 0.501 0.501 0.501 0.501 0.501 0.500 0.498 0.496
microsoft/phi-2 | 810d367871 | model-00001-of-00002.safetensors | F16 | model.embed_tokens.weight | 33546710 | 0.5001 | +0.6 |   -     -     -     -     -     -     -     -     -     -     -     -     -     -  
microsoft/phi-2 | 810d367871 | model-00001-of-00002.safetensors | F16 | model.layers.22.mlp.fc1.weight | 26214382 | 0.4999 | -0.8 |   -     -     -     -     -     -     -     -     -     -     -     -     -     -  
microsoft/phi-2 | 810d367871 | model-00001-of-00002.safetensors | F16 | model.layers.9.self_attn.v_proj.weight | 6553596 | 0.4999 | -0.5 |   -     -     -     -     -     -     -     -     -     -     -     -     -     -  
HuggingFaceTB/SmolLM2-1.7B | effd688a12 | model.safetensors | BF16 | model.embed_tokens.weight | 33554432 | 0.5000 | +0.1 |   -     -   0.503 0.505 0.500 0.501 0.501 0.501 0.501 0.501 0.501 0.501 0.499 0.497
HuggingFaceTB/SmolLM2-1.7B | effd688a12 | model.safetensors | BF16 | model.layers.19.self_attn.v_proj.weight | 4194304 | 0.4997 | -1.3 |   -     -     -     -     -     -   0.497 0.496 0.500 0.501 0.501 0.500 0.500 0.499
HuggingFaceTB/SmolLM2-1.7B | effd688a12 | model.safetensors | BF16 | model.layers.9.self_attn.v_proj.weight | 4194304 | 0.5001 | +0.4 |   -     -     -     -     -     -   0.501 0.503 0.500 0.503 0.501 0.501 0.500 0.498
HuggingFaceTB/SmolLM-135M | 1d461723ee | model.safetensors | F32 | model.embed_tokens.weight | 16777216 | low-16-bits-zero fraction 1.0000 | P(bit16=1)=0.5000
HuggingFaceTB/SmolLM-135M | 1d461723ee | model.safetensors | F32 | model.embed_tokens.weight | 16777216 | low-16-bits-zero fraction 1.0000 | P(bit16=1)=0.5000
HuggingFaceTB/SmolLM-135M | 1d461723ee | model.safetensors | F32 | model.embed_tokens.weight | 16777216 | low-16-bits-zero fraction 1.0000 | P(bit16=1)=0.5000
deepseek-ai/deepseek-coder-1.3b-base | FAILED IndexError list index out of range
01-ai/Yi-6B | 80080be87e | model-00001-of-00002.safetensors | BF16 | model.embed_tokens.weight | 33554432 | 0.5003 | +3.0 | 0.494 0.501 0.500 0.501 0.503 0.501 0.500 0.501 0.501 0.500 0.499 0.495   -     -  
01-ai/Yi-6B | 80080be87e | model-00001-of-00002.safetensors | BF16 | model.layers.20.self_attn.q_proj.weight | 16777216 | 0.4999 | -1.0 |   -   0.503 0.502 0.502 0.501 0.501 0.500 0.500 0.501 0.500 0.499 0.496   -     -  
01-ai/Yi-6B | 80080be87e | model-00001-of-00002.safetensors | BF16 | model.layers.9.self_attn.v_proj.weight | 2097152 | 0.5003 | +0.7 |   -     -     -     -   0.502 0.502 0.500 0.499 0.502 0.501 0.496   -     -     -  
internlm/internlm2-1_8b | FAILED IndexError list index out of range
stabilityai/stablelm-2-1_6b | f499ead74c | model.safetensors | BF16 | lm_head.weight | 33554432 | 0.5001 | +1.4 | 0.498 0.508 0.498 0.504 0.504 0.504 0.502 0.502 0.500 0.500 0.499 0.497 0.509   -  
stabilityai/stablelm-2-1_6b | f499ead74c | model.safetensors | BF16 | model.layers.19.self_attn.v_proj.weight | 4194304 | 0.5003 | +1.4 |   -     -     -     -   0.499 0.498 0.502 0.502 0.502 0.502 0.501 0.499 0.495   -  
stabilityai/stablelm-2-1_6b | f499ead74c | model.safetensors | BF16 | model.layers.9.self_attn.v_proj.weight | 4194304 | 0.4996 | -1.5 |   -     -     -     -   0.502 0.499 0.499 0.499 0.501 0.501 0.499 0.497 0.494   -  
bigcode/starcoder2-3b | 733247c55e | model.safetensors | F32 | model.embed_tokens.weight | 16777216 | low-16-bits-zero fraction 0.0000 | P(bit16=1)=0.4988
bigcode/starcoder2-3b | 733247c55e | model.safetensors | F32 | model.layers.21.self_attn.q_proj.weight | 9437184 | low-16-bits-zero fraction 0.0000 | P(bit16=1)=0.4985
bigcode/starcoder2-3b | 733247c55e | model.safetensors | F32 | model.layers.9.self_attn.q_proj.weight | 9437184 | low-16-bits-zero fraction 0.0000 | P(bit16=1)=0.4984
unsloth/Llama-3.2-1B | 9535bd9b1d | model.safetensors | BF16 | model.embed_tokens.weight | 33554432 | 0.4999 | -0.8 |   -   0.503 0.501 0.503 0.501 0.502 0.501 0.501 0.501 0.501 0.500 0.497 0.492   -  
unsloth/Llama-3.2-1B | 9535bd9b1d | model.safetensors | BF16 | model.layers.15.self_attn.v_proj.weight | 1048576 | 0.4999 | -0.3 |   -     -     -     -     -   0.504 0.495 0.505 0.498 0.501 0.500 0.496   -     -  
unsloth/Llama-3.2-1B | 9535bd9b1d | model.safetensors | BF16 | model.layers.9.self_attn.v_proj.weight | 1048576 | 0.4995 | -0.9 |   -     -     -     -     -   0.503 0.501 0.501 0.498 0.501 0.499 0.496   -     -  
unsloth/gemma-2-2b | 25319945f7 | model.safetensors | BF16 | model.embed_tokens.weight | 33554432 | 0.5000 | +0.5 |   -   0.502 0.504 0.503 0.502 0.502 0.501 0.501 0.501 0.501 0.500 0.499 0.496 0.496
unsloth/gemma-2-2b | 25319945f7 | model.safetensors | BF16 | model.layers.2.self_attn.v_proj.weight | 2359296 | 0.4995 | -1.7 |   -     -     -   0.502 0.503 0.499 0.500 0.500 0.501 0.499 0.497   -     -     -  
unsloth/gemma-2-2b | 25319945f7 | model.safetensors | BF16 | model.layers.9.self_attn.v_proj.weight | 2359296 | 0.4998 | -0.5 |   -     -     -   0.494 0.500 0.499 0.501 0.500 0.500 0.500 0.499 0.490   -     -  
unsloth/mistral-7b-v0.3 | 9ea1b83f5c | model-00001-of-00003.safetensors | BF16 | model.embed_tokens.weight | 33554432 | 0.5014 | +16.3 | 0.501 0.501 0.501 0.501 0.501 0.501 0.501 0.500 0.497 0.488   -     -     -     -  
unsloth/mistral-7b-v0.3 | 9ea1b83f5c | model-00001-of-00003.safetensors | BF16 | model.layers.4.self_attn.k_proj.weight | 4194304 | 0.5000 | +0.1 |   -   0.505 0.500 0.498 0.501 0.500 0.501 0.500 0.500 0.498 0.492   -     -     -  
unsloth/mistral-7b-v0.3 | 9ea1b83f5c | model-00001-of-00003.safetensors | BF16 | model.layers.9.self_attn.v_proj.weight | 4194304 | 0.4999 | -0.3 | 0.504 0.502 0.503 0.501 0.501 0.500 0.500 0.500 0.498   -     -     -     -     -  
HuggingFaceH4/zephyr-7b-beta | 892b3d7a7b | model-00001-of-00008.safetensors | BF16 | model.embed_tokens.weight | 33554432 | 0.5000 | -0.1 | 0.502 0.500 0.501 0.500 0.501 0.501 0.500 0.500 0.497 0.492   -     -     -     -  
HuggingFaceH4/zephyr-7b-beta | 892b3d7a7b | model-00001-of-00008.safetensors | BF16 | model.layers.1.self_attn.v_proj.weight | 4194304 | 0.4995 | -1.9 | 0.501 0.500 0.501 0.500 0.500 0.499 0.500 0.500 0.498 0.495   -     -     -     -  
HuggingFaceH4/zephyr-7b-beta | 892b3d7a7b | model-00001-of-00008.safetensors | BF16 | model.layers.3.self_attn.v_proj.weight | 4194304 | 0.4999 | -0.5 | 0.506 0.499 0.501 0.501 0.500 0.500 0.500 0.500 0.497   -     -     -     -     -  
NousResearch/Llama-2-7b-hf | 8efe6c9b93 | model-00001-of-00002.safetensors | F16 | model.embed_tokens.weight | 33552416 | 0.0054 | -5729.4 |   -     -     -     -     -     -     -     -     -     -     -     -     -     -  
NousResearch/Llama-2-7b-hf | 8efe6c9b93 | model-00001-of-00002.safetensors | F16 | model.layers.19.self_attn.v_proj.weight | 16777188 | 0.0003 | -4093.6 |   -     -     -     -     -     -     -     -     -     -     -     -     -     -  
NousResearch/Llama-2-7b-hf | 8efe6c9b93 | model-00001-of-00002.safetensors | F16 | model.layers.9.self_attn.v_proj.weight | 16777181 | 0.0004 | -4093.0 |   -     -     -     -     -     -     -     -     -     -     -     -     -     -  
deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B | ad9f0ae086 | model.safetensors | BF16 | model.embed_tokens.weight | 33554431 | 0.5000 | +0.5 |   -   0.500 0.500 0.501 0.500 0.501 0.501 0.501 0.501 0.501 0.500 0.499 0.496 0.494
deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B | ad9f0ae086 | model.safetensors | BF16 | model.layers.14.self_attn.q_proj.weight | 2359296 | 0.5006 | +2.0 |   -     -     -     -     -   0.504 0.501 0.503 0.499 0.501 0.501 0.500 0.499   -  
deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B | ad9f0ae086 | model.safetensors | BF16 | lm_head.weight | 33554432 | 0.4998 | -2.0 |   -   0.496 0.502 0.500 0.500 0.501 0.500 0.501 0.501 0.501 0.500 0.499 0.496 0.490
Qwen/Qwen2-7B | 453ed1575b | model-00001-of-00004.safetensors | BF16 | model.embed_tokens.weight | 33554246 | 0.4871 | -149.7 | 0.562 0.552 0.537 0.518 0.497 0.488 0.486 0.483 0.484 0.489 0.489 0.483   -     -  
Qwen/Qwen2-7B | 453ed1575b | model-00001-of-00004.safetensors | BF16 | model.layers.3.mlp.gate_proj.weight | 33554265 | 0.4885 | -133.5 | 0.566 0.550 0.537 0.517 0.499 0.490 0.488 0.483 0.484 0.489 0.491 0.486   -     -  
Qwen/Qwen2-7B | 453ed1575b | model-00001-of-00004.safetensors | BF16 | model.layers.6.self_attn.v_proj.weight | 1834997 | 0.4890 | -29.7 |   -     -     -     -   0.492 0.488 0.484 0.484 0.489 0.490 0.490 0.488   -     -  
Qwen/Qwen1.5-1.8B | 7846de7ed4 | model.safetensors | BF16 | lm_head.weight | 33554312 | 0.4519 | -557.1 | 0.310 0.375 0.406 0.441 0.471 0.482 0.483 0.468 0.453 0.446 0.442 0.440   -     -  
Qwen/Qwen1.5-1.8B | 7846de7ed4 | model.safetensors | BF16 | model.layers.19.self_attn.v_proj.weight | 4194299 | 0.4471 | -216.9 |   -     -     -     -   0.473 0.483 0.481 0.466 0.451 0.445 0.441 0.438   -     -  
Qwen/Qwen1.5-1.8B | 7846de7ed4 | model.safetensors | BF16 | model.layers.9.self_attn.v_proj.weight | 4194292 | 0.4494 | -207.2 |   -     -     -   0.455 0.476 0.483 0.480 0.465 0.450 0.444 0.440 0.439   -     -  
Qwen/Qwen3-4B-Base | 906bfd4b4d | model-00001-of-00003.safetensors | BF16 | model.embed_tokens.weight | 33554419 | 0.4977 | -26.8 |   -   0.505 0.492 0.493 0.491 0.489 0.492 0.495 0.498 0.499 0.499 0.497 0.490   -  
Qwen/Qwen3-4B-Base | 906bfd4b4d | model-00001-of-00003.safetensors | BF16 | model.layers.2.mlp.down_proj.weight | 24903672 | 0.4976 | -23.9 | 0.493 0.491 0.491 0.492 0.495 0.497 0.498 0.498 0.498 0.498 0.498 0.497 0.493   -  
Qwen/Qwen3-4B-Base | 906bfd4b4d | model-00001-of-00003.safetensors | BF16 | model.layers.9.self_attn.v_proj.weight | 2621439 | 0.4977 | -7.6 |   -     -     -     -   0.495 0.488 0.486 0.491 0.497 0.500 0.500 0.498 0.496   -  
Qwen/Qwen3-8B-Base | 49e3418fbb | model-00001-of-00005.safetensors | BF16 | model.embed_tokens.weight | 33554121 | 0.4536 | -537.2 |   -   0.472 0.478 0.485 0.491 0.486 0.469 0.460 0.455 0.453 0.451 0.449 0.446   -  
Qwen/Qwen3-8B-Base | 49e3418fbb | model-00001-of-00005.safetensors | BF16 | model.layers.3.self_attn.o_proj.weight | 16777211 | 0.4534 | -381.4 |   -     -   0.476 0.488 0.491 0.483 0.468 0.459 0.455 0.453 0.451 0.449 0.445   -  
Qwen/Qwen3-8B-Base | 49e3418fbb | model-00001-of-00005.safetensors | BF16 | model.layers.7.self_attn.v_proj.weight | 4194302 | 0.4534 | -190.9 |   -     -     -     -   0.488 0.482 0.469 0.463 0.454 0.453 0.451 0.450 0.446   -  
Qwen/Qwen3-4B | 1cfa9a7208 | model-00001-of-00003.safetensors | BF16 | model.embed_tokens.weight | 33554432 | 0.5002 | +2.0 |   -   0.504 0.501 0.503 0.501 0.502 0.501 0.501 0.501 0.501 0.500 0.498 0.491   -  
Qwen/Qwen3-4B | 1cfa9a7208 | model-00001-of-00003.safetensors | BF16 | model.layers.2.mlp.down_proj.weight | 24903680 | 0.5002 | +2.2 | 0.500 0.501 0.502 0.502 0.501 0.500 0.501 0.501 0.500 0.501 0.500 0.497 0.493   -  
Qwen/Qwen3-4B | 1cfa9a7208 | model-00001-of-00003.safetensors | BF16 | model.layers.9.self_attn.v_proj.weight | 2621440 | 0.5001 | +0.3 |   -     -     -     -   0.498 0.500 0.501 0.502 0.502 0.502 0.500 0.498 0.497   -  
Qwen/Qwen3-Embedding-0.6B | 97b0c614be | model.safetensors | BF16 | embed_tokens.weight | 33554423 | 0.4978 | -25.4 |   -   0.506 0.495 0.488 0.494 0.491 0.490 0.494 0.497 0.499 0.499 0.498 0.495   -  
Qwen/Qwen3-Embedding-0.6B | 97b0c614be | model.safetensors | BF16 | layers.20.self_attn.v_proj.weight | 1048576 | 0.5011 | +2.2 |   -     -     -     -     -     -   0.502 0.502 0.502 0.503 0.501 0.498 0.500   -  
Qwen/Qwen3-Embedding-0.6B | 97b0c614be | model.safetensors | BF16 | layers.9.self_attn.v_proj.weight | 1048576 | 0.5004 | +0.9 |   -     -     -     -     -     -   0.503 0.503 0.502 0.501 0.500 0.499 0.498   -  
Qwen/Qwen2.5-Coder-7B | 0396a76181 | model-00001-of-00004.safetensors | BF16 | model.embed_tokens.weight | 33554185 | 0.4860 | -162.2 | 0.410 0.412 0.432 0.449 0.464 0.475 0.477 0.476 0.483 0.491 0.493 0.488 0.478   -  
Qwen/Qwen2.5-Coder-7B | 0396a76181 | model-00001-of-00004.safetensors | BF16 | model.layers.4.mlp.gate_proj.weight | 33554218 | 0.4882 | -136.7 |   -   0.421 0.430 0.448 0.465 0.476 0.476 0.476 0.484 0.491 0.493 0.492 0.484   -  
Qwen/Qwen2.5-Coder-7B | 0396a76181 | model-00001-of-00004.safetensors | BF16 | model.layers.8.self_attn.v_proj.weight | 1834999 | 0.4866 | -36.3 |   -     -     -     -   0.467 0.477 0.474 0.477 0.484 0.490 0.492 0.493   -     -  
Qwen/Qwen2.5-32B | 1818d35814 | model-00001-of-00017.safetensors | BF16 | model.embed_tokens.weight | 33554371 | 0.4261 | -856.2 |   -   0.544 0.500 0.469 0.470 0.475 0.461 0.438 0.427 0.423 0.420 0.418 0.413   -  
Qwen/Qwen2.5-32B | 1818d35814 | model-00001-of-00017.safetensors | BF16 | model.layers.1.mlp.up_proj.weight | 33554309 | 0.4296 | -815.2 | 0.432 0.431 0.436 0.436 0.429 0.425 0.423 0.421 0.421 0.420 0.417 0.416   -     -  
Qwen/Qwen2.5-32B | 1818d35814 | model-00001-of-00017.safetensors | BF16 | model.layers.2.self_attn.v_proj.weight | 5242867 | 0.4268 | -335.0 |   -     -   0.479 0.469 0.455 0.443 0.434 0.425 0.423 0.421 0.419 0.417   -     -  
Qwen/Qwen2.5-72B | efba10c8e5 | model-00001-of-00037.safetensors | BF16 | model.embed_tokens.weight | 33554354 | 0.4258 | -859.9 | 0.548 0.502 0.471 0.469 0.474 0.462 0.440 0.427 0.423 0.420 0.417 0.415   -     -  
Qwen/Qwen2.5-72B | efba10c8e5 | model-00001-of-00037.safetensors | BF16 | model.layers.0.self_attn.k_proj.weight | 8388593 | 0.4220 | -452.1 |   -   0.474 0.470 0.462 0.449 0.435 0.425 0.421 0.420 0.418 0.416 0.414 0.415   -  
Qwen/Qwen2.5-72B | efba10c8e5 | model-00001-of-00037.safetensors | BF16 | model.layers.0.self_attn.v_proj.weight | 8388583 | 0.4267 | -424.3 |   -     -   0.473 0.472 0.476 0.463 0.442 0.429 0.423 0.420 0.417 0.416   -     -  
EleutherAI/pythia-1b | f73d7dcc54 | model.safetensors | F16 | embed_out.weight | 33554397 | 0.0002 | -5789.9 |   -     -     -     -     -     -     -     -     -     -     -     -     -     -  
EleutherAI/pythia-1b | f73d7dcc54 | model.safetensors | F16 | gpt_neox.layers.15.mlp.dense_h_to_4h.weight | 16777197 | 0.0002 | -4094.2 |   -     -     -     -     -     -     -     -     -     -     -     -     -     -  
EleutherAI/pythia-1b | f73d7dcc54 | model.safetensors | F16 | gpt_neox.layers.9.mlp.dense_h_to_4h.weight | 16777200 | 0.0002 | -4094.1 |   -     -     -     -     -     -     -     -     -     -     -     -     -     -  
tiiuae/falcon-rw-1b | FAILED IndexError list index out of range
allenai/OLMo-2-0425-1B | a1847dff35 | model-00001-of-00002.safetensors | F32 | model.embed_tokens.weight | 16777216 | low-16-bits-zero fraction 0.0000 | P(bit16=1)=0.4986
allenai/OLMo-2-0425-1B | a1847dff35 | model-00001-of-00002.safetensors | F32 | model.layers.2.mlp.down_proj.weight | 16777216 | low-16-bits-zero fraction 0.0000 | P(bit16=1)=0.4984
allenai/OLMo-2-0425-1B | a1847dff35 | model-00001-of-00002.safetensors | F32 | model.layers.9.self_attn.v_proj.weight | 4194304 | low-16-bits-zero fraction 0.0000 | P(bit16=1)=0.4982
openbmb/MiniCPM-2B-sft-bf16 | FAILED IndexError list index out of range
THUDM/glm-4-9b-chat-hf | 8599336fc6 | model-00001-of-00004.safetensors | BF16 | model.embed_tokens.weight | 33554432 | 0.5001 | +1.2 | 0.501 0.501 0.501 0.501 0.501 0.501 0.500 0.499 0.493   -     -     -     -     -  
THUDM/glm-4-9b-chat-hf | 8599336fc6 | model-00001-of-00004.safetensors | BF16 | model.layers.4.self_attn.q_proj.weight | 16777216 | 0.5002 | +1.3 |   -   0.499 0.500 0.501 0.501 0.502 0.501 0.501 0.501 0.500 0.499 0.497 0.490   -  
THUDM/glm-4-9b-chat-hf | 8599336fc6 | model-00001-of-00004.safetensors | BF16 | model.layers.9.self_attn.v_proj.weight | 1048576 | 0.5003 | +0.6 |   -     -     -     -     -   0.504 0.501 0.501 0.502 0.499 0.497   -     -     -  
apple/OpenELM-270M | e2b9003235 | model.safetensors | F32 | transformer.layers.0.attn.qkv_proj.weight | 1474560 | low-16-bits-zero fraction 0.0000 | P(bit16=1)=0.4981
apple/OpenELM-270M | e2b9003235 | model.safetensors | F32 | transformer.layers.2.attn.qkv_proj.weight | 1474560 | low-16-bits-zero fraction 0.0000 | P(bit16=1)=0.4982
apple/OpenELM-270M | e2b9003235 | model.safetensors | F32 | transformer.token_embeddings.weight | 16777216 | low-16-bits-zero fraction 0.0000 | P(bit16=1)=0.4982
ibm-granite/granite-3.0-2b-base | a8462c21f5 | model-00001-of-00003.safetensors | F32 | model.embed_tokens.weight | 16777216 | low-16-bits-zero fraction 1.0000 | P(bit16=1)=0.4999
ibm-granite/granite-3.0-2b-base | a8462c21f5 | model-00001-of-00003.safetensors | F32 | model.layers.17.mlp.gate_proj.weight | 16777216 | low-16-bits-zero fraction 1.0000 | P(bit16=1)=0.4999
ibm-granite/granite-3.0-2b-base | a8462c21f5 | model-00001-of-00003.safetensors | F32 | model.layers.9.self_attn.v_proj.weight | 1048576 | low-16-bits-zero fraction 1.0000 | P(bit16=1)=0.4999
LiquidAI/LFM2-350M | f37d3f5c8c | model.safetensors | BF16 | model.embed_tokens.weight | 33554432 | 0.4999 | -1.4 |   -   0.501 0.502 0.501 0.502 0.501 0.501 0.501 0.500 0.501 0.500 0.498 0.494 0.477
LiquidAI/LFM2-350M | f37d3f5c8c | model.safetensors | BF16 | model.layers.15.feed_forward.w3.weight | 4718592 | 0.5001 | +0.3 |   -     -     -   0.496 0.502 0.499 0.501 0.502 0.500 0.500 0.500 0.499 0.491   -  
LiquidAI/LFM2-350M | f37d3f5c8c | model.safetensors | BF16 | model.layers.9.feed_forward.w3.weight | 4718592 | 0.5000 | -0.1 |   -     -     -   0.503 0.499 0.503 0.500 0.500 0.501 0.501 0.500 0.498 0.490   -
```

Reading of the survey:

- **Biased (P(LSB = 1) from 0.42 to 0.496, all sampled tensors)**: Qwen1.5-1.8B (0.45), Qwen2-7B (0.488), Qwen2.5-0.5B / 1.5B / 3B / 7B / 14B / 32B / 72B (0.42-0.49), Qwen2.5-Coder-0.5B / 7B (0.486-0.495), Qwen3-4B-Base (0.498), Qwen3-8B-Base (0.453), Qwen3-Embedding-0.6B embedding (0.498). All are pre-trained base (or directly derived) releases. In each of them some values are exact zeros (the element counts fall short of the sample size).
- **Uniform**: every Qwen Instruct / chat release sampled (Qwen2.5-0.5B/1.5B/7B-Instruct, Qwen3-0.6B, Qwen3-4B), DeepSeek-R1-Distill-Qwen-1.5B, and every non-Qwen BF16 model sampled (SmolLM2, TinyLlama, Llama-3.2-1B, gemma-2-2b, Mistral-7B-v0.3, zephyr-7b-beta, glm-4-9b-chat, LFM2-350M, and the others listed above).
- F16 releases that are upcasts (Llama-2-7b-hf, pythia-1b: LSB = 1 in under 1% of elements) and F32 files whose low 16 bits are zero (granite-3.0-2b-base) are a different, deterministic kind of non-uniform low bit: P1 fails on those too, for the trivial reason that the stored format is wider than the precision.
- The strength varies between releases (0.42 to 0.498) with no simple relation to size.

### 7.4 Mechanism: ties in BF16 weight updates

If the parameter itself is a BF16 tensor, each optimizer step computes `w − u` and rounds it to BF16, to nearest, ties to even. Write the update in units of the weight's BF16 step: δ = u / ulp(w).

- |δ| < 0.5: the update is lost.
- |δ| = 0.5 exactly: a tie. An even mantissa stays; an odd mantissa moves to an even neighbour. Ties are frequent, not rare, because the update is itself a BF16 number: δ is a small integer times a power of two.
- 0.5 < |δ| < 1.5: the weight moves one step and its LSB flips either way.

Ties move mass from odd to even and nothing moves it back, so the stationary P(LSB = 1) is below one half by an amount set by the share of ties among effective updates. That share is largest where updates are barely large enough to register, i.e. for large |w| (large ulp) and late in training (small learning rate). When the learning rate decays, each binade freezes in that state. `w − w = +0` also explains exact positive zeros, which a cast from float32 cannot produce at a rate of 3e-6.

Simulation (`sim_adamlike.py`: 400,000 weights, 20,000 steps, cosine decay to zero, bounded update `lr × r` as an imitation of Adam's step ratio; `sim_variants.py` and `sim_bf16_update.py`: Gaussian updates):

```
# sim_adamlike_sign_3e-4.txt
r=sign T=20000 lr0=0.0003
bf16 weights, bf16 updates: P(lsb=1)=0.4487 zeros=0 | binades -12..-3: 0.452 0.462 0.463 0.458 0.453 0.449 0.450 0.442 0.435 0.492 | bit1: 0.498
f32 master, cast once     : P(lsb=1)=0.4999 zeros=0 | binades -12..-3: 0.506 0.503 0.502 0.512 0.499 0.499 0.498 0.500 0.500 0.497 | bit1: 0.499
# sim_adamlike_uniform_3e-3.txt
r=uniform T=20000 lr0=0.003
bf16 weights, bf16 updates: P(lsb=1)=0.3883 zeros=0 | binades -12..-3:   -     -   0.465 0.469 0.442 0.436 0.422 0.409 0.392 0.365 | bit1: 0.500
f32 master, cast once     : P(lsb=1)=0.4993 zeros=0 | binades -12..-3:   -     -   0.494 0.506 0.495 0.496 0.499 0.502 0.502 0.498 | bit1: 0.498
# sim_adamlike_uniform_3e-4.txt
r=uniform T=20000 lr0=0.0003
bf16 weights, bf16 updates: P(lsb=1)=0.3680 zeros=0 | binades -12..-3: 0.460 0.439 0.436 0.417 0.403 0.387 0.355 0.318 0.233 0.492 | bit1: 0.501
f32 master, cast once     : P(lsb=1)=0.4996 zeros=0 | binades -12..-3: 0.508 0.488 0.497 0.495 0.503 0.502 0.499 0.499 0.498 0.497 | bit1: 0.499
# sim_variants.txt
A bf16 w, bf16 u       P(lsb=1)=0.4864 z=  -27.1 zeros=0 | binades -9..-4: 0.492 0.488 0.486 0.485 0.481 0.485
B bf16 w, f32 u        P(lsb=1)=0.4997 z=   -0.5 zeros=0 | binades -9..-4: 0.503 0.499 0.502 0.498 0.496 0.497
C bf16 w, bf16 sign u  P(lsb=1)=0.0728 z= -854.5 zeros=3 | binades -9..-4: 0.828 0.000 0.000 0.000 0.000 0.000
D f32 w, cast once     P(lsb=1)=0.4997 z=   -0.5 zeros=0 | binades -9..-4: 0.499 0.502 0.501 0.499 0.497 0.481
# sim_20000_1e-3_1e-5_0.1.txt
T=20000 lr 0.001->1e-05 rho std 0.1
bf16 weights+updates: P(lsb=1)=0.4842 exact zeros=1/3000000
   by binade: -17:0.469 -16:0.458 -15:0.494 -14:0.493 -13:0.499 -12:0.497 -11:0.487 -10:0.487 -9:0.486 -8:0.486 -7:0.485 -6:0.484 -5:0.478 -4:0.452
   binade 2^-17: P(bit=1), mantissa bits 6..0: 0.486 0.501 0.515 0.498 0.487 0.499 0.469
f32 master, one cast: P(lsb=1)=0.4999 exact zeros=0/3000000
   by binade: -17:0.532 -16:0.509 -15:0.506 -14:0.492 -13:0.507 -12:0.502 -11:0.499 -10:0.499 -9:0.501 -8:0.501 -7:0.500 -6:0.500 -5:0.498 -4:0.492
   binade 2^-17: P(bit=1), mantissa bits 6..0: 0.448 0.490 0.520 0.504 0.509 0.499 0.532
# sim_20000_3e-4_0_0.3.txt
T=20000 lr 0.0003->0.0 rho std 0.3
bf16 weights+updates: P(lsb=1)=0.4841 exact zeros=0/3000000
   by binade: -17:0.475 -16:0.483 -15:0.494 -14:0.495 -13:0.486 -12:0.489 -11:0.488 -10:0.489 -9:0.485 -8:0.485 -7:0.486 -6:0.483 -5:0.478 -4:0.462
   binade 2^-17: P(bit=1), mantissa bits 6..0: 0.492 0.526 0.528 0.504 0.524 0.488 0.475
f32 master, one cast: P(lsb=1)=0.4997 exact zeros=0/3000000
   by binade: -17:0.499 -16:0.522 -15:0.512 -14:0.504 -13:0.499 -12:0.501 -11:0.500 -10:0.501 -9:0.500 -8:0.501 -7:0.500 -6:0.499 -5:0.497 -4:0.489
   binade 2^-17: P(bit=1), mantissa bits 6..0: 0.504 0.506 0.492 0.498 0.538 0.506 0.499
# sim_20000_3e-4_1e-5_0.3.txt
T=20000 lr 0.0003->1e-05 rho std 0.3
bf16 weights+updates: P(lsb=1)=0.4842 exact zeros=1/3000000
   by binade: -17:0.419 -16:0.442 -15:0.473 -14:0.496 -13:0.487 -12:0.499 -11:0.498 -10:0.496 -9:0.487 -8:0.483 -7:0.485 -6:0.483 -5:0.479 -4:0.459
   binade 2^-17: P(bit=1), mantissa bits 6..0: 0.491 0.491 0.505 0.506 0.497 0.494 0.419
f32 master, one cast: P(lsb=1)=0.5007 exact zeros=0/3000000
   by binade: -17:0.519 -16:0.510 -15:0.490 -14:0.507 -13:0.505 -12:0.501 -11:0.495 -10:0.500 -9:0.502 -8:0.502 -7:0.501 -6:0.501 -5:0.498 -4:0.489
   binade 2^-17: P(bit=1), mantissa bits 6..0: 0.493 0.486 0.509 0.502 0.482 0.484 0.519
```

| Feature | Qwen2.5-0.5B | BF16 weights and updates (simulated) | Float32 master, cast once (simulated) |
|---|---|---|---|
| P(LSB = 1) | 0.430 | 0.368-0.388 (uniform r), 0.449 (sign-like r), 0.484-0.486 (Gaussian updates) | 0.4993-0.5007 |
| Second-lowest bit | 0.4985 | 0.498-0.501 | 0.498-0.499 |
| Bias grows with binade | yes: 0.475 → 0.416 | yes: e.g. 0.465 → 0.365 | no |
| BF16 weights but float32 update arithmetic (`sim_variants.py` B) | | 0.4997: no bias | |
| LSB > 0.5 in the smallest binades | yes (0.55-0.67 below 2^-14) | no | no |
| Exact zeros | 3.4e-6 of elements | 0 in these runs | 0 |

Corroboration from the released files (`grid_tests.py`): Qwen2.5-0.5B-Instruct is a fine-tune of this base (1.7-2.7% of stored words are identical, the median weight moved 11-20 BF16 steps). Among the words that did not change, P(LSB = 1) is 0.421-0.425, the base value; among those that changed it is 0.502. So the Instruct stage was run with a wider master copy and cast at the end, which erased the bias everywhere except in the weights it left untouched. The same pattern (base biased, Instruct uniform) holds across the family.

```
base: low-3-bit pattern freq 000..111 = [0.1427, 0.1095, 0.1439, 0.1082, 0.1426, 0.1067, 0.1411, 0.1052]
   P(bit1=1)=0.4985  P(bit2=1)=0.4956  P(lsb=1|bit1=0)=0.4311  P(lsb=1|bit1=1)=0.4282
   coarser grid test: fraction on the 6-bit-mantissa grid (lsb=0) 0.5703; on the 5-bit grid (low 2 bits 00) 0.2853 (0.25 if bit1 is free)
   lag-1 autocorrelation of the lsb along the flattened tensor: median +0.00000, max |.| 0.00681
instruct: low-3-bit pattern freq 000..111 = [0.125, 0.1271, 0.1264, 0.1258, 0.125, 0.1243, 0.1236, 0.1229]
   P(bit1=1)=0.4986  P(bit2=1)=0.4957  P(lsb=1|bit1=0)=0.5013  P(lsb=1|bit1=1)=0.4987
   coarser grid test: fraction on the 6-bit-mantissa grid (lsb=0) 0.5000; on the 5-bit grid (low 2 bits 00) 0.2500 (0.25 if bit1 is free)
   lag-1 autocorrelation of the lsb along the flattened tensor: median -0.00003, max |.| 0.00690
model.layers.0.mlp.down_proj.weight: identical words 0.0274; |instruct-base| in base BF16 steps: median 11.00, P(<0.5)=0.0274, P(=1)=0.0544; P(lsb=1) base 0.4270, instruct 0.4999, instruct where word unchanged 0.4229, where changed 0.5021
model.layers.12.self_attn.q_proj.weight: identical words 0.0196; |instruct-base| in base BF16 steps: median 17.00, P(<0.5)=0.0196, P(=1)=0.0390; P(lsb=1) base 0.4302, instruct 0.5000, instruct where word unchanged 0.4212, where changed 0.5016
model.layers.23.mlp.up_proj.weight: identical words 0.0242; |instruct-base| in base BF16 steps: median 13.00, P(<0.5)=0.0242, P(=1)=0.0483; P(lsb=1) base 0.4274, instruct 0.5000, instruct where word unchanged 0.4251, where changed 0.5019
model.embed_tokens.weight: identical words 0.0167; |instruct-base| in base BF16 steps: median 20.00, P(<0.5)=0.0167, P(=1)=0.0332; P(lsb=1) base 0.4315, instruct 0.5002, instruct where word unchanged 0.4245, where changed 0.5015
```

### 7.5 What is and is not established

- Established by measurement: the properties in 7.1, the survey in 7.3, and that no float32-to-BF16 cast and no coarser grid produces them.
- Inference: pre-training with parameters stored in BF16. It is the only tested mechanism that gives a biased last bit with uniform higher bits, a bias growing with the binade, no bias under a float32 master, and no bias after fine-tuning with a wider copy. I could not check Qwen's training configuration.
- Not reproduced: the level 0.43 specifically (the simulated level depends on the update distribution and schedule, which I do not know), the excess of ones below 2^-14, and the exact zeros.
- Consequence for the theory: P1's premise ("clean weights were cast from wider floats") is a statement about the training pipeline, and it fails for a whole family of base models. For those, an LSB payload is detectable against the pipeline's own bias, and the bias itself is a provenance signal: 2-3% of Qwen2.5-0.5B-Instruct's weights still carry it.

## 8. Not done

- Not rerun on `7ce86e7` / `02bb125` (per instruction).
- `watermark.theory_bounds` was read, not run per model (it was not in the brief's list).
- Wall times are not from an idle machine (section 3).
- The survey in 7.3 samples three tensors per model, not whole checkpoints, except for the local models.
- The cause of the residual P4a discrepancy on Qwen3-0.6B, and of the 0.5002-0.5004 embedding bias in the two held-out Qwen chat models, was not investigated.

## Appendix A. Collation script (`mk_tables.py`)

```python
"""Markdown tables from logs/: every prediction judged against file 24 as written (no slack terms)."""
import json, os, re, sys
L = sys.argv[1] if len(sys.argv) > 1 else "logs"
M = [("Qwen3-0.6B", "Qwen__Qwen3-0.6B"), ("Qwen2.5-0.5B-Instruct", "Qwen__Qwen2.5-0.5B-Instruct"), ("pythia-160m", "EleutherAI__pythia-160m"),
     ("TinyLlama-1.1B-Chat", "TinyLlama__TinyLlama-1.1B-Chat-v1.0"), ("SmolLM2-360M", "HuggingFaceTB__SmolLM2-360M"),
     ("GGUF Qwen2.5-0.5B-Instruct F16", "gguf-qwen25-instruct-fp16"), ("GGUF Qwen2.5-0.5B-Instruct Q8_0", "gguf-qwen25-instruct-q8_0"), ("GGUF SmolLM2-360M-Instruct Q8_0", "gguf-smollm2-360m-q8_0")]
OPS = ["channels", "checks.s0", "checks.s1", "checks.s2", "leak", "symmetries"]
def load(p):
    try: return json.load(open(p))
    except Exception: return None
def tm(p):
    t = open(p).read()
    return (re.search(r"Elapsed.*: (\S+)", t).group(1), int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", t).group(1)) / 1024, int(re.search(r"Exit status: (\d+)", t).group(1)))
V = lambda ok: "n/a" if ok is None else ("pass" if ok else "**FAIL**")
def seeds(tag): return [load(f"{L}/{tag}.checks.s{s}.json") for s in range(3)]
def cell(tag, pid):
    ds = seeds(tag); c = load(f"{L}/{tag}.channels.json"); lk = load(f"{L}/{tag}.leak.json"); sy = load(f"{L}/{tag}.symmetries.json")
    K = [{x["id"]: x for x in d["checks"]} if d else None for d in ds]
    crashed = "not measured (operation exited 1)"
    def per(fn):
        if not any(K): return crashed
        r = [fn(k) for k in K if k]; oks = [a for a, _ in r]
        ok = None if all(a is None for a in oks) else all(a for a in oks if a is not None)
        n = sum(1 for a in oks if a)
        return f"{V(ok)}{'' if ok is None else f' ({n}/{len(oks)} seeds)'}: " + " / ".join(b for _, b in r)
    if pid == "P1":
        if not c or c["fraction_large_with_lsb_z_below_4"] is None: return "n/a: 0 float tensors ≥ 1e5 (criterion vacuous)" if c else crashed
        f = c["fraction_large_with_lsb_z_below_4"]; z = [abs(t["bit_bias_z"][0]) for t in c["tensors"] if t.get("large", True)]
        return f"{V(f >= 0.95)}: {round(f * c['large_tensors'])}/{c['large_tensors']} tensors with \\|z\\|<4 ({f:.4f})"
    if pid == "P2s":
        def f(k):
            r = k["P2-synthetic"]["rows"]; ab = r[1]["observed_alpha_plus_beta"]
            return all(q["within_3se"] for q in r[1:]) and ab >= 0.91, " ".join(f"{q['observed_power']:.3f}" for q in r[1:]) + f"; α+β {ab:.3f}"
        return per(f)
    if pid == "P2r":
        def f(k):
            r = k["P2-real"]["rows"]
            a, b, e = max(q["rms_shift_over_natural_spread"] for q in r), max(q["kurtosis_shift_over_natural_spread"] for q in r), sum(q["informed_bit_errors"] for q in r)
            return bool(r) and a < 0.05 and b < 0.05 and e == 0, f"rms {100*a:.2f}%, kurt {100*b:.2f}%, {e} err, {len(r)} tensors"
        return per(f)
    if pid == "P3d":
        def f(k):
            r = k["P3-decoding"]["rows"]; z = max(abs(q["observed_bit_error"] - q["predicted_bit_error"]) / q["standard_error"] for q in r)
            return z <= 3, f"max {z:.1f} s.e."
        return per(f)
    if pid == "P3c":
        if not lk: return crashed
        p = lk["P3"]; a, b = p["mark_1e-3_nll_increase"], p["erasing_noise_nll_increase"]
        return f"{V(a < 0.01 and b > 2)}: mark {a:+.5f} nats; noise at {lk['erasing_noise_relative']:.2f} rms {b:+.1f} nats"
    if pid == "P4a":
        def f(k):
            r = k["P4"]["rows"]; z = [(q["deterministic_error"] - q["deterministic_predicted"]) / q["deterministic_se"] for q in r]
            return all(abs(x) <= 3 for x in z), f"{r[0]['deterministic_error']:.3f} vs {r[0]['deterministic_predicted']:.3f}, z = " + ",".join(f"{x:+.1f}" for x in z) + f", crossing {r[0]['crossing_rate']:.4f}"
        return per(f)
    if pid == "P4b":
        def f(k):
            r = [q for q in k["P4"]["rows"] if q["deterministic_predicted"] < 1e-2]
            return all(q["dithered_error"] >= 10 * q["deterministic_predicted"] for q in r), "; ".join(f"{q['dithered_error']:.3f} vs {q['deterministic_predicted']:.4f} ({q['dithered_error']/q['deterministic_predicted']:.0f}×)" for q in r) + f" [{len(r)} of 3 rows eligible]"
        return per(f)
    if pid == "P4c":
        def f(k):
            g = k["P4"].get("source_grid_snap")
            return (None, "host is not BF16") if g is None else (g["elements_differing_after_cast_back"] == 0, f"{g['elements_differing_after_cast_back']} of {g['elements']} differ")
        return per(f)
    if pid == "P5g":
        def f(k):
            g = k["P5"]["gaussian"]; return g["registered_criterion_met"], f"s1/s2>1.1 first at {g['first_factor_with_s1_over_s2_above_1.1']}× (shape {g['shape'][0]}×{g['shape'][1]})"
        return per(f)
    if pid == "P5r":
        def f(k):
            r = k["P5"]["real"]; t = sum(q["spike_is_top_direction"] for q in r); return t / len(r) <= 0.1, f"top in {t}/{len(r)}"
        return per(f)
    if pid == "P6":
        def f(k):
            x = k["P6"]; tr = [t for q in x["rows"] for t in q["trials"]]
            if not tr: return None, f"no trial ({len(x['rows'])} eligible tensors)"
            return all(t["holds"] for t in tr), f"{len(tr)} trials, min ratio {min(t['s_min_over_bound'] for t in tr):.2f}"
        return per(f)
    if pid == "P7":
        def f(k):
            x = k["P7"]
            if not x["applicable"]: return None, "no SwiGLU"
            s = [q["std"] for q in x["layers"]]; return x["fraction_of_layers_with_std_below_0.5"] >= 0.9, f"{sum(a < 0.5 for a in s)}/{len(s)} layers, median std {x['median_std']:.3f}, max {max(s):.3f}"
        r = per(f); return r if r == crashed else r.split(" / ")[0] + " (seed-independent)"
    if pid == "P8":
        def f(k):
            x = k["P8"]; return (None, "no embedding found") if not x["applicable"] else (x["ratio"] >= 2, f"{x['ratio']:.2f}×")
        return per(f)
    if pid == "P9":
        def f(k):
            x = k["P9"]
            if not x["applicable"]: return None, "no SwiGLU"
            ok = x["fraction_neurons_matched"] == 1 and x["bit_agreement_after_alignment"] == 1 and 0.4 <= x["bit_agreement_without_alignment"] <= 0.6
            return ok, f"matched {100*x['fraction_neurons_matched']:.2f}%, aligned {100*x['bit_agreement_after_alignment']:.0f}%, unaligned {100*x['bit_agreement_without_alignment']:.0f}%"
        return per(f)
    if pid == "P10":
        if not lk: return crashed
        p = lk["P10"]; return f"{V(p['kl_per_token_at_1e-3'] < 1e-4 and 1.7 <= p['slope'] <= 2.3)}: slope {p['slope']:.2f}; KL {p['kl_per_token_at_1e-3']:.2e}; {p['tokens_needed_for_identification']:.2e} tokens"
    if pid == "P11":
        def f(k):
            x = k["P11"]; r = x["kinds"]; return bool(r) and x["fraction_of_kinds_with_trend"] >= 0.5, f"{sum(q['trend'] for q in r)}/{len(r)} kinds"
        r = per(f); return r if r == crashed else r.split(" / ")[0] + " (seed-independent)"
    if pid == "P12":
        if not sy: return crashed
        r = sy["rows"]; return f"{V(all(q['max_abs_logit_change'] < 1e-3 for q in r[:4]))}: " + ", ".join(f"{q['max_abs_logit_change']:.1e}" for q in r) + f" (logit scale {sy['logit_scale']:.0f})"
ROWS = [("P1", "P1"), ("P2 synthetic (power at c=0.5, 1, 2; α+β)", "P2s"), ("P2 real", "P2r"), ("P3 decoding", "P3d"), ("P3 cost", "P3c"), ("P4a (n_b=100 error; z at n_b=100,300,500)", "P4a"),
        ("P4b", "P4b"), ("P4c", "P4c"), ("P5 Gaussian", "P5g"), ("P5 real", "P5r"), ("P6", "P6"), ("P7", "P7"), ("P8", "P8"), ("P9", "P9"), ("P10", "P10"), ("P11", "P11"),
        ("P12 (perm, scale, V/O basis, residual, all)", "P12")]
for name, tag in M:
    print(f"\n#### {name}\n\n| Prediction | Verdict against file 24 and measured numbers (seed 0 / 1 / 2 where seeded) |\n|---|---|")
    for lab, pid in ROWS: print(f"| {lab} | {cell(tag, pid)} |")
print("\n#### Wall time and peak RSS\n\n| Model | " + " | ".join(OPS) + " |\n|---|" + "---|" * len(OPS))
for name, tag in M:
    out = []
    for op in OPS:
        w, r, e = tm(f"{L}/{tag}.{op}.time"); out.append(f"{w}, {r:.0f} MiB{'' if e == 0 else f', **exit {e}**'}")
    print(f"| {name} | " + " | ".join(out) + " |")
```

## Appendix B. GGUF against safetensors (`gguf_gauge.py`, `gguf_vs_st.py`)

```python
"""Is the official F16 GGUF of Qwen2.5-0.5B-Instruct the safetensors release in another gauge?"""
import numpy as np
from llmscan.checkpoint import open_checkpoint
g = open_checkpoint("models/gguf/qwen2.5-0.5b-instruct-fp16.gguf"); s = open_checkpoint("models/Qwen__Qwen2.5-0.5B-Instruct")
G = lambda n: g.to_float32(n).astype(np.float64); S = lambda n: s.to_float32(n).astype(np.float64)
def fit(a, b, axis):   # least-squares scale per row (axis=1) or per column (axis=0) with a ~ b * c
    c = (a * b).sum(axis) / (b * b).sum(axis); r = a - (b * c[:, None] if axis == 1 else b * c[None, :])
    return c, np.sqrt((r ** 2).mean() / (a ** 2).mean())
for L in (0, 12, 23):
    cu, ru = fit(G(f"blk.{L}.ffn_up.weight"), S(f"model.layers.{L}.mlp.up_proj.weight"), 1)
    cg, rg = fit(G(f"blk.{L}.ffn_gate.weight"), S(f"model.layers.{L}.mlp.gate_proj.weight"), 1)
    cd, rd = fit(G(f"blk.{L}.ffn_down.weight"), S(f"model.layers.{L}.mlp.down_proj.weight"), 0)
    print(f"layer {L}: per-neuron scale up {np.median(cu):.3f} (resid {ru:.3f}), gate {np.median(cg):.3f} (resid {rg:.3f}), down {np.median(cd):.3f} (resid {rd:.3f}); "
          f"median up*down = {np.median(cu * cd):.3f}, corr(log up, log down) = {np.corrcoef(np.log(np.abs(cu)), np.log(np.abs(cd)))[0, 1]:+.3f}")
    for gn, sn in (("attn_q", "self_attn.q_proj"), ("attn_k", "self_attn.k_proj"), ("attn_v", "self_attn.v_proj"), ("attn_output", "self_attn.o_proj")):
        a, b = G(f"blk.{L}.{gn}.weight"), S(f"model.layers.{L}.{sn}.weight")
        print(f"     {gn}: plain rel diff {np.sqrt(((a - b) ** 2).mean() / (b ** 2).mean()):.3f}, after per-row scale {fit(a, b, 1)[1]:.3f}, after per-column scale {fit(a, b, 0)[1]:.3f}")
for gn, sn in (("blk.0.attn_norm.weight", "model.layers.0.input_layernorm.weight"), ("blk.0.ffn_norm.weight", "model.layers.0.post_attention_layernorm.weight"), ("output_norm.weight", "model.norm.weight")):
    a, b = G(gn).ravel(), S(sn).ravel(); print(f"{gn}: median ratio GGUF/safetensors {np.median(a / b):.3f}, corr {np.corrcoef(a, b)[0, 1]:.4f}")
```

```
layer 0: per-neuron scale up 0.829 (resid 0.081), gate 0.566 (resid 0.139), down 0.667 (resid 0.038); median up*down = 0.554, corr(log up, log down) = -0.983
     attn_q: plain rel diff 0.435, after per-row scale 0.417, after per-column scale 0.000
     attn_k: plain rel diff 0.428, after per-row scale 0.405, after per-column scale 0.000
     attn_v: plain rel diff 0.445, after per-row scale 0.340, after per-column scale 0.029
     attn_output: plain rel diff 0.031, after per-row scale 0.030, after per-column scale 0.030
layer 12: per-neuron scale up 1.021 (resid 0.099), gate 0.760 (resid 0.134), down 0.729 (resid 0.033); median up*down = 0.746, corr(log up, log down) = -0.985
     attn_q: plain rel diff 0.309, after per-row scale 0.302, after per-column scale 0.000
     attn_k: plain rel diff 0.334, after per-row scale 0.329, after per-column scale 0.000
     attn_v: plain rel diff 0.235, after per-row scale 0.221, after per-column scale 0.032
     attn_output: plain rel diff 0.057, after per-row scale 0.054, after per-column scale 0.053
layer 23: per-neuron scale up 1.247 (resid 0.081), gate 0.590 (resid 0.093), down 0.464 (resid 0.041); median up*down = 0.580, corr(log up, log down) = -0.999
     attn_q: plain rel diff 0.505, after per-row scale 0.295, after per-column scale 0.000
     attn_k: plain rel diff 0.491, after per-row scale 0.431, after per-column scale 0.000
     attn_v: plain rel diff 0.516, after per-row scale 0.511, after per-column scale 0.036
     attn_output: plain rel diff 0.065, after per-row scale 0.062, after per-column scale 0.058
blk.0.attn_norm.weight: median ratio GGUF/safetensors 1.740, corr 0.8864
blk.0.ffn_norm.weight: median ratio GGUF/safetensors 1.796, corr 0.9034
output_norm.weight: median ratio GGUF/safetensors 1.000, corr 1.0000
```

```python
"""Does the official F16 GGUF of Qwen2.5-0.5B-Instruct carry more mantissa bits than the BF16 safetensors release?"""
import numpy as np, torch
from llmscan.checkpoint import open_checkpoint
g = open_checkpoint("models/gguf/qwen2.5-0.5b-instruct-fp16.gguf"); s = open_checkpoint("models/Qwen__Qwen2.5-0.5B-Instruct")
bf = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(torch.bfloat16).float().numpy()
for gn, sn in [("blk.0.ffn_down.weight", "model.layers.0.mlp.down_proj.weight"), ("blk.12.attn_q.weight", "model.layers.12.self_attn.q_proj.weight"), ("token_embd.weight", "model.embed_tokens.weight")]:
    a, b = g.to_float32(gn).reshape(-1), s.to_float32(sn).reshape(-1)
    raw = a.astype(np.float16).view(np.uint16); e = (raw >> 10) & 31
    print(f"{gn} ({g.tensors[gn].dtype}) vs {sn} ({s.tensors[sn].dtype}): n={a.size}")
    print(f"   GGUF value == safetensors value: {np.mean(a == b):.4f};  bf16(GGUF) == safetensors: {np.mean(bf(a) == b):.4f};  max |diff| / BF16 step: {np.max(np.abs(a - b) / (np.spacing(np.abs(b)) * 65536)):.3f}")
    print(f"   GGUF F16 low 3 mantissa bits all zero (normal values): {np.mean((raw[e > 0] & 7) == 0):.4f}   [1.0 = fits in BF16's 7 bits, 0.125 = full F16 precision]")
```

```
blk.0.ffn_down.weight (F16) vs model.layers.0.mlp.down_proj.weight (BF16): n=4358144
   GGUF value == safetensors value: 0.0002;  bf16(GGUF) == safetensors: 0.0006;  max |diff| / BF16 step: 243.000
   GGUF F16 low 3 mantissa bits all zero (normal values): 0.1289   [1.0 = fits in BF16's 7 bits, 0.125 = full F16 precision]
blk.12.attn_q.weight (F16) vs model.layers.12.self_attn.q_proj.weight (BF16): n=802816
   GGUF value == safetensors value: 0.0000;  bf16(GGUF) == safetensors: 0.0082;  max |diff| / BF16 step: 436.000
   GGUF F16 low 3 mantissa bits all zero (normal values): 0.1260   [1.0 = fits in BF16's 7 bits, 0.125 = full F16 precision]
token_embd.weight (F16) vs model.embed_tokens.weight (BF16): n=136134656
   GGUF value == safetensors value: 0.9997;  bf16(GGUF) == safetensors: 0.9997;  max |diff| / BF16 step: 254.000
   GGUF F16 low 3 mantissa bits all zero (normal values): 1.0000   [1.0 = fits in BF16's 7 bits, 0.125 = full F16 precision]
```

## Appendix C. P4a crossing rate (`p4_crossing.py`)

```python
"""P4a: why does the crossing rate differ from eps/step? Same construction as checks.requantization
(step = rms/16, eps = 0.01 step), on the stored host and on the host with its BF16 discreteness removed
(uniform jitter of +-half a BF16 step added to each value)."""
import sys, numpy as np
from llmscan.checkpoint import open_checkpoint
ck = open_checkpoint(sys.argv[1]); name = sys.argv[2]; t = ck.tensors[name]
w32 = ck.to_float32(name).reshape(-1); rng = np.random.default_rng(0)
ulp = np.spacing(np.abs(w32)).astype(np.float64) * (65536.0 if t.dtype == "BF16" else 8192.0 if t.dtype == "F16" else 1.0)
def rate(x):
    step = np.sqrt(np.mean(x * x)) / 16; eps = 0.01 * step
    s = rng.integers(0, 2, x.size) * 2.0 - 1
    return float(np.mean(np.round((x + eps * s) / step) != np.round(x / step))), eps
w = w32.astype(np.float64)
r0, eps = rate(w); r1, _ = rate(w + rng.uniform(-0.5, 0.5, w.size) * ulp)
print(f"{sys.argv[1]} {name} dtype={t.dtype} n={w.size}")
print(f"  eps / median stored step = {eps / np.median(ulp):.3f}   distinct stored values = {np.unique(w32).size}")
print(f"  crossing rate: stored host {r0:.5f}   de-discretised host {r1:.5f}   assumed eps/step 0.01000   (binomial s.e. {np.sqrt(0.01*0.99/w.size):.5f})")
```

```
models/Qwen__Qwen3-0.6B model.layers.0.mlp.down_proj.weight dtype=BF16 n=3145728
  eps / median stored step = 0.134   distinct stored values = 4254
  crossing rate: stored host 0.01135   de-discretised host 0.01040   assumed eps/step 0.01000   (binomial s.e. 0.00006)
models/Qwen__Qwen2.5-0.5B-Instruct model.layers.0.mlp.down_proj.weight dtype=BF16 n=4358144
  eps / median stored step = 0.186   distinct stored values = 4504
  crossing rate: stored host 0.00936   de-discretised host 0.01002   assumed eps/step 0.01000   (binomial s.e. 0.00005)
models/EleutherAI__pythia-160m gpt_neox.layers.0.attention.dense.weight dtype=F16 n=589824
  eps / median stored step = 1.532   distinct stored values = 20894
  crossing rate: stored host 0.00984   de-discretised host 0.00961   assumed eps/step 0.01000   (binomial s.e. 0.00013)
models/TinyLlama__TinyLlama-1.1B-Chat-v1.0 model.layers.0.self_attn.k_proj.weight dtype=BF16 n=524288
  eps / median stored step = 0.650   distinct stored values = 4460
  crossing rate: stored host 0.00922   de-discretised host 0.01001   assumed eps/step 0.01000   (binomial s.e. 0.00014)
models/HuggingFaceTB__SmolLM2-360M model.layers.0.mlp.down_proj.weight dtype=BF16 n=2457600
  eps / median stored step = 0.227   distinct stored values = 4328
  crossing rate: stored host 0.01019   de-discretised host 0.01002   assumed eps/step 0.01000   (binomial s.e. 0.00006)
```

## Appendix D. P12 with the head width corrected (`sym_fixed.py`)

```python
"""P12 with one line changed: head width taken from v_proj instead of hidden_size // heads.
Nothing in the repository is modified; the patched source is compiled in memory."""
import sys, json, inspect
import llmscan.watermark.theory.functional as F
src = inspect.getsource(F)
old = "    dh = d // heads\n"
assert src.count(old) == 1
ns = dict(F.__dict__)
exec(compile(src.replace(old, "    dh = layers[0].self_attn.v_proj.weight.shape[0] // kv\n"), "functional_patched", "exec"), ns)
print(json.dumps(ns["symmetries"](sys.argv[1]), indent=1, default=str))
```

Command: `/usr/bin/time -v python sym_fixed.py models/Qwen__Qwen3-0.6B`. Output rows:

```
{"symmetry": "mlp_permutation", "parameters_changed": 263940204, "max_abs_logit_change": 3.24249267578125e-05, "pass": true}
{"symmetry": "mlp_scaling", "parameters_changed": 176160768, "max_abs_logit_change": 3.147125244140625e-05, "pass": true}
{"symmetry": "value_output_basis", "parameters_changed": 88080378, "max_abs_logit_change": 3.409385681152344e-05, "pass": true}
{"symmetry": "residual_signed_permutation", "parameters_changed": 750967924, "max_abs_logit_change": 4.482269287109375e-05, "pass": true}
{"symmetry": "all four composed", "parameters_changed": 751195312, "max_abs_logit_change": 4.1961669921875e-05, "pass": true}
Elapsed (wall clock) time (h:mm:ss or m:ss): 0:13.36; Maximum resident set size (kbytes): 7361888
```

## Appendix E. LSB investigation scripts

`st.py`
```python
"""Minimal safetensors reader returning raw little-endian words (no llmscan dependency)."""
import json, struct, numpy as np, glob, os
WORD = {"BF16": "<u2", "F16": "<u2", "F32": "<u4"}
def tensors(path):
    files = sorted(glob.glob(os.path.join(path, "*.safetensors"))) if os.path.isdir(path) else [path]
    for f in files:
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        mm = np.memmap(f, mode="r", offset=8 + n)
        for name, t in hdr.items():
            if name == "__metadata__" or t["dtype"] not in WORD: continue
            a, b = t["data_offsets"]
            yield name, t["dtype"], tuple(t["shape"]), np.frombuffer(mm[a:b], dtype=WORD[t["dtype"]])
```
`lsb_profile.py`
```python
"""Per-model, per-binade profile of the lowest stored mantissa bit of BF16 tensors >= 1e5 elements."""
import sys, numpy as np, collections
from st import tensors
for path in sys.argv[1:]:
    n1 = collections.Counter(); n = collections.Counter(); pat = np.zeros(8, np.int64)
    per = []; dt = collections.Counter()
    for name, dtype, shape, w in tensors(path):
        dt[dtype] += 1
        if dtype != "BF16" or w.size < 100_000: continue
        w = w[(w << 1) != 0]
        e = ((w >> 7) & 0xFF).astype(np.int64) - 127
        c = np.bincount(e + 127, minlength=256); c1 = np.bincount(e + 127, weights=(w & 1), minlength=256)
        for k in np.nonzero(c)[0]: n[k - 127] += int(c[k]); n1[k - 127] += int(c1[k])
        pat += np.bincount(w & 7, minlength=8)
        p = float((w & 1).mean()); per.append((name, w.size, p, (2 * p - 1) * w.size ** 0.5))
    print("==", path, dict(dt))
    if not per: print("  no large BF16 tensors"); continue
    tot = sum(n.values()); tot1 = sum(n1.values())
    z = np.array([x[3] for x in per]); p = np.array([x[2] for x in per])
    print(f"  large BF16 tensors {len(per)}  overall P(lsb=1)={tot1/tot:.5f}  per-tensor min/median/max={p.min():.4f}/{np.median(p):.4f}/{p.max():.4f}  frac |z|<4: {np.mean(abs(z)<4):.3f}")
    print("  low-3-bit pattern freq (000..111):", np.round(pat / pat.sum(), 4).tolist())
    print("  exponent: count, P(lsb=1)")
    for k in sorted(n):
        if n[k] > 2e5: print(f"   2^{k:4d}: {n[k]:11d}  {n1[k]/n[k]:.4f}")
```
`lsb_kind.py`
```python
"""P(lsb=1) by tensor kind x binade x sign, for one model."""
import sys, numpy as np, collections, re
from st import tensors
cnt = collections.defaultdict(lambda: np.zeros((256, 2, 2), np.int64))
for name, dtype, shape, w in tensors(sys.argv[1]):
    if dtype != "BF16" or w.size < 100_000: continue
    kind = name.split(".")[-2] if name.endswith("weight") else name
    w = w[(w << 1) != 0]
    idx = ((w >> 7) & 0xFF).astype(np.int64) * 4 + (w >> 15).astype(np.int64) * 2 + (w & 1)
    cnt[kind] += np.bincount(idx, minlength=1024).reshape(256, 2, 2)
for kind, c in sorted(cnt.items()):
    tot = c.sum(); print(f"{kind}: n={tot} P1={c[:,:,1].sum()/tot:.4f}  P1(+)={c[:,0,1].sum()/c[:,0].sum():.4f} P1(-)={c[:,1,1].sum()/c[:,1].sum():.4f}")
    print("   " + "  ".join(f"{e-127}:{c[e,:,1].sum()/c[e].sum():.3f}" for e in range(256) if c[e].sum() > 1e5))
```
`lsb_bits.py`
```python
"""Per binade: P(each of the 7 mantissa bits = 1), bit6 = top; and P(lsb=1) split by the top two mantissa bits."""
import sys, numpy as np
from st import tensors
cnt = np.zeros((256, 128), np.int64)
for name, dtype, shape, w in tensors(sys.argv[1]):
    if dtype != "BF16" or w.size < 100_000: continue
    w = w[(w << 1) != 0]
    cnt += np.bincount((w & 0x7FFF).astype(np.int64), minlength=32768).reshape(256, 128)
m = np.arange(128)
print("exp      count   P(bit=1) for mantissa bits 6..0            | P(lsb=1) by top-2 mantissa bits 00,01,10,11")
for e in range(256):
    c = cnt[e]; n = c.sum()
    if n < 20000: continue
    bits = [c[(m >> b) & 1 == 1].sum() / n for b in range(6, -1, -1)]
    q = [c[((m >> 5) == k) & (m & 1 == 1)].sum() / max(1, c[(m >> 5) == k].sum()) for k in range(4)]
    print(f"{e-127:4d} {n:10d}  " + " ".join(f"{b:.3f}" for b in bits) + "  | " + " ".join(f"{x:.3f}" for x in q))
```
`grid_tests.py`
```python
"""Qwen/Qwen2.5-0.5B (base) against its Instruct sibling: coarser-grid, bit-dependence, serial-dependence and
base-to-instruct-delta tests on stored BF16 words."""
import numpy as np
from st import tensors
B = dict((n, w) for n, d, s, w in tensors("../models/Qwen__Qwen2.5-0.5B") if d == "BF16" and w.size >= 100_000)
I = dict((n, w) for n, d, s, w in tensors("../models/Qwen__Qwen2.5-0.5B-Instruct") if d == "BF16" and w.size >= 100_000)
def f32(u): return (u.astype(np.uint32) << 16).view(np.float32)
for lab, D in (("base", B), ("instruct", I)):
    pat = np.zeros(8, np.int64); ac = []; even_run = []
    for n, w in D.items():
        w = np.asarray(w); pat += np.bincount(w & 7, minlength=8)
        b = (w & 1).astype(np.float64); b -= b.mean(); ac.append(float((b[1:] * b[:-1]).mean() / (b * b).mean()))
    p = pat / pat.sum()
    print(f"{lab}: low-3-bit pattern freq 000..111 = {np.round(p, 4).tolist()}")
    print(f"   P(bit1=1)={p[[2,3,6,7]].sum():.4f}  P(bit2=1)={p[4:].sum():.4f}  P(lsb=1|bit1=0)={p[[1,5]].sum()/p[[0,1,4,5]].sum():.4f}  P(lsb=1|bit1=1)={p[[3,7]].sum()/p[[2,3,6,7]].sum():.4f}")
    print(f"   coarser grid test: fraction on the 6-bit-mantissa grid (lsb=0) {p[::2].sum():.4f}; on the 5-bit grid (low 2 bits 00) {p[[0,4]].sum():.4f} (0.25 if bit1 is free)")
    print(f"   lag-1 autocorrelation of the lsb along the flattened tensor: median {np.median(ac):+.5f}, max |.| {np.max(np.abs(ac)):.5f}")
# how far did instruction tuning move each weight, in BF16 steps of the base value?
for n in ("model.layers.0.mlp.down_proj.weight", "model.layers.12.self_attn.q_proj.weight", "model.layers.23.mlp.up_proj.weight", "model.embed_tokens.weight"):
    b, i = np.asarray(B[n]), np.asarray(I[n]); fb, fi = f32(b), f32(i)
    step = np.spacing(np.abs(fb)) * 65536; d = np.abs(fi.astype(np.float64) - fb) / step
    same = b == i
    print(f"{n}: identical words {same.mean():.4f}; |instruct-base| in base BF16 steps: median {np.median(d):.2f}, P(<0.5)={np.mean(d<0.5):.4f}, P(=1)={np.mean(d==1):.4f}; "
          f"P(lsb=1) base {np.mean(b&1):.4f}, instruct {np.mean(i&1):.4f}, instruct where word unchanged {np.mean(i[same]&1) if same.any() else float('nan'):.4f}, where changed {np.mean(i[~same]&1):.4f}")
```
`zeros.py` (run as `python zeros.py models/<dir> ...`)
```python
"""Exact zeros (+0 / -0) and subnormals in large 2-D BF16 tensors: a float32 master copy cast once to BF16 essentially never yields exact zeros."""
import sys, numpy as np, glob
from st import tensors
for d in sys.argv[1:]:
    n = z = nz = sub = t = 0
    for f in sorted(glob.glob(d + "/*.safetensors")):
        for name, dtype, shape, w in tensors(f):
            if dtype != "BF16" or len(shape) != 2 or w.size < 100_000: continue
            t += 1; n += w.size; z += int((w == 0).sum()); nz += int((w == 0x8000).sum()); sub += int((((w >> 7) & 0xFF) == 0).sum())
    print(f"{d.split('/')[-1]}: tensors={t} elements={n} +0={z} -0={nz} exponent-field-0={sub}  zero rate={ (z+nz)/max(n,1):.2e}")
```
```
Qwen__Qwen2.5-0.5B: tensors=169 elements=493961216 +0=1677 -0=0 exponent-field-0=1677  zero rate=3.40e-06
Qwen__Qwen2.5-0.5B-Instruct: tensors=169 elements=493961216 +0=0 -0=0 exponent-field-0=0  zero rate=0.00e+00
Qwen__Qwen3-0.6B: tensors=198 elements=751566848 +0=0 -0=0 exponent-field-0=0  zero rate=0.00e+00
HuggingFaceTB__SmolLM2-135M: tensors=211 elements=134479872 +0=0 -0=0 exponent-field-0=0  zero rate=0.00e+00
HuggingFaceTB__SmolLM2-360M: tensors=225 elements=361758720 +0=0 -0=0 exponent-field-0=0  zero rate=0.00e+00
TinyLlama__TinyLlama-1.1B-Chat-v1.0: tensors=156 elements=1099956224 +0=0 -0=0 exponent-field-0=0  zero rate=0.00e+00
```
`remote_survey.py`
```python
"""LSB bias of BF16/F16 checkpoints on the Hub without downloading them: read the safetensors header
with an HTTP range request, then up to 3 large 2-D tensors (first, middle, last by file order; <= 64 MiB each read)."""
import sys, json, struct, numpy as np, requests
from huggingface_hub import HfApi, hf_hub_url
api = HfApi()
def rng(url, a, b):
    r = requests.get(url, headers={"Range": f"bytes={a}-{b-1}"}, timeout=120); r.raise_for_status(); return r.content
def profile(w):
    w = w[(w << 1) != 0]; e = ((w >> 7) & 0xFF).astype(int) - 127
    out = []
    for k in range(-16, -2):
        s = e == k
        out.append(f"{(w[s] & 1).mean():.3f}" if s.sum() > 20000 else "  -  ")
    return float((w & 1).mean()), w.size, out
print("model | revision | file | dtype | tensor | n | P(lsb=1) | z | P(lsb=1) for binades 2^-16..2^-3")
for rid in sys.argv[1:]:
    try:
        info = api.model_info(rid)
        files = sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".safetensors") and "/" not in s.rfilename)
        f = files[0]; url = hf_hub_url(rid, f, revision=info.sha)
        n = struct.unpack("<Q", rng(url, 0, 8))[0]; hdr = json.loads(rng(url, 8, 8 + n))
        big = [(k, v) for k, v in hdr.items() if k != "__metadata__" and v["dtype"] in ("BF16", "F16", "F32") and len(v["shape"]) == 2 and np.prod(v["shape"]) >= 1e6]
        big.sort(key=lambda kv: kv[1]["data_offsets"][0])
        if not big: print(rid, "| no large float matrix in", f); continue
        for k, v in [big[0], big[len(big) // 2], big[-1]]:
            a, b = v["data_offsets"]; width = 4 if v["dtype"] == "F32" else 2
            b = min(b, a + (64 << 20)); b -= (b - a) % width
            raw = np.frombuffer(rng(url, 8 + n + a, 8 + n + b), "<u4" if width == 4 else "<u2")
            if v["dtype"] == "F32":
                low16 = float(((raw & 0xFFFF) == 0).mean())
                print(f"{rid} | {info.sha[:10]} | {f} | F32 | {k} | {raw.size} | low-16-bits-zero fraction {low16:.4f} | P(bit16=1)={((raw >> 16) & 1).mean():.4f}", flush=True); continue
            p, m, prof = profile(raw)
            print(f"{rid} | {info.sha[:10]} | {f} | {v['dtype']} | {k} | {m} | {p:.4f} | {(2*p-1)*m**0.5:+.1f} | {' '.join(prof)}", flush=True)
    except Exception as ex:
        print(rid, "| FAILED", type(ex).__name__, str(ex)[:120], flush=True)
```
`sim_adamlike.py`
```python
"""Tie-to-even accumulation: weights held in bf16, update u = lr_t * r computed and applied in bf16.
r imitates an Adam step ratio m/sqrt(v): bounded and concentrated (here: uniform on [-rmax, rmax], or
+-rmax * |N(1, 0.1)|). lr decays by cosine to zero, so every binade passes through the regime where the
largest possible update is about half a bf16 step of the weight; there, an update either is lost,
or is an exact tie (resolved towards the even mantissa), or moves the weight by one step."""
import sys, torch, numpy as np
torch.set_num_threads(1)
kind, T, lr0 = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
N = 400_000; g = torch.Generator().manual_seed(0)
w0 = torch.randn(N, generator=g) * 0.02 * torch.exp(torch.randn(N, generator=g))
wb, wf = w0.to(torch.bfloat16), w0.clone()
for t in range(T):
    lr = 0.5 * lr0 * (1 + np.cos(np.pi * t / T))
    if kind == "uniform": r = torch.rand(N, generator=g) * 2 - 1
    else: r = torch.sign(torch.randn(N, generator=g)) * (1 + 0.1 * torch.randn(N, generator=g)).abs()
    wb = wb - r.to(torch.bfloat16) * lr      # bf16 parameter, bf16 update
    wf = wf - r * lr                         # float32 master
def prof(w, label):
    u = w.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16); z = int(((u << 1) == 0).sum()); u = u[(u << 1) != 0]
    e = ((u >> 7) & 0xFF).astype(int) - 127
    print(f"{label} P(lsb=1)={(u & 1).mean():.4f} zeros={z} | binades -12..-3:", " ".join(f"{(u[e == k] & 1).mean():.3f}" if (e == k).sum() > 2000 else "  -  " for k in range(-12, -2)),
          "| bit1:", f"{((u >> 1) & 1).mean():.3f}", flush=True)
print(f"r={kind} T={T} lr0={lr0}")
prof(wb, "bf16 weights, bf16 updates:"); prof(wf, "f32 master, cast once     :")
```
`sim_variants.py`
```python
"""Which ingredient makes the even-LSB bias? Same random-walk toy as sim_bf16_update.py, 4 arms:
 A  bf16 weights, bf16 update        w = bf16(w - bf16(lr*rho))
 B  bf16 weights, float32 update     w = bf16(float32(w) - lr*rho)       (no exact ties possible)
 C  A with |rho| = 1 (sign-like Adam update early in training / signSGD)
 D  float32 weights, cast once at the end"""
import torch, numpy as np
torch.set_num_threads(4)
N, T, lr0, lr1 = 1_000_000, 6000, 3e-4, 1e-5
g = torch.Generator().manual_seed(0)
w0 = torch.randn(N, generator=g) * 0.02
A = w0.to(torch.bfloat16); B = A.clone(); C = A.clone(); D = w0.clone()
for t in range(T):
    lr = lr1 + 0.5 * (lr0 - lr1) * (1 + np.cos(np.pi * t / T))
    rho = torch.randn(N, generator=g) * 0.3
    A = A - rho.to(torch.bfloat16) * lr
    B = (B.float() - rho * lr).to(torch.bfloat16)
    C = C - torch.sign(rho).to(torch.bfloat16) * lr
    D = D - rho * lr
for label, w in [("A bf16 w, bf16 u", A), ("B bf16 w, f32 u", B), ("C bf16 w, bf16 sign u", C), ("D f32 w, cast once", D)]:
    u = w.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16); z = int(((u << 1) == 0).sum()); u = u[(u << 1) != 0]
    e = ((u >> 7) & 0xFF).astype(int) - 127; p = (u & 1).mean()
    print(f"{label:22s} P(lsb=1)={p:.4f} z={(2*p-1)*u.size**0.5:+7.1f} zeros={z} | binades -9..-4:", " ".join(f"{(u[e == k] & 1).mean():.3f}" for k in range(-9, -3)))
```
`sim_bf16_update.py`
```python
"""Toy model of training with parameters AND updates held in bfloat16:
    u = bf16(lr_t * rho),  w = bf16(w - u)        (two roundings, ties-to-even)
versus  f32: w32 = w32 - lr_t * rho, cast to bf16 once at the end.
rho ~ N(0, s^2) stands for Adam's m/sqrt(v) (independent per step: a random walk, no loss)."""
import sys, torch, numpy as np
torch.set_num_threads(2)
T = int(sys.argv[1]); lr0 = float(sys.argv[2]); lr1 = float(sys.argv[3]); s = float(sys.argv[4]); N = 3_000_000
g = torch.Generator().manual_seed(0)
w0 = torch.randn(N, generator=g) * 0.02
wb, wf = w0.to(torch.bfloat16), w0.clone()
for t in range(T):
    lr = lr1 + 0.5 * (lr0 - lr1) * (1 + np.cos(np.pi * t / T))
    rho = torch.randn(N, generator=g) * s
    wb = wb - (rho.to(torch.bfloat16) * lr)      # bf16 * python scalar -> bf16, then bf16 - bf16 -> bf16
    wf = wf - rho * lr
def profile(w, label):
    u = w.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16); zeros = int(((u << 1) == 0).sum()); u = u[(u << 1) != 0]
    e = ((u >> 7) & 0xFF).astype(int) - 127
    print(f"{label}: P(lsb=1)={(u & 1).mean():.4f} exact zeros={zeros}/{N}\n   by binade:",
          " ".join(f"{k}:{(u[e == k] & 1).mean():.3f}" for k in range(-20, -3) if (e == k).sum() > 800))
    for k in (-19, -17):
        x = u[e == k]
        if x.size > 800: print(f"   binade 2^{k}: P(bit=1), mantissa bits 6..0:", " ".join(f"{((x >> b) & 1).mean():.3f}" for b in range(6, -1, -1)))
print(f"T={T} lr {lr0}->{lr1} rho std {s}")
profile(wb, "bf16 weights+updates"); profile(wf, "f32 master, one cast")
```
