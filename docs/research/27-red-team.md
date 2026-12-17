# REDTEAM: blind detectors against the theory in `docs/research/20-26`, on real weights

> Written by an independent child session asked to break the impossibility claims of files 21-22
> on real weights; reproduced unedited below this note. Its scripts import a local `lib` that is
> not in this repository, so the numbers here are **Preliminary** and not reproducible from the
> repository alone. Applied afterwards (`channels.py` version 2): every word is checked against
> a codebook, not a sample; non-zero spare bits in an upcast give `watermark-evidence` at any
> count (E4); signed zeros are counted; the capacity finding no longer says "no statistical
> trace". Not applied: detectors D1-D7 are not operations; bit planes 1-3, lags above 1 and the
> gauge statistic are not scored (E1, E2, E6); a codebook widened by off-grid values is still
> labelled `deterministic` (E5).

Repository `anon5376/llmscan`, branch `toolkit/theory`. Read at `1040466`; the evasion attack (section 5) was re-run at `02bb125` with identical output. Nothing was pushed, published or uploaded; marked files were written locally and deleted.

## Models (exact revisions, stored dtypes)

| Short name | Model id | Revision | Stored as | 2-D tensors ≥ 100 000 elements |
|---|---|---|---|---|
| smol | HuggingFaceTB/SmolLM2-135M | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | BF16 | 211 |
| qwen | Qwen/Qwen2.5-0.5B | `060db6499f32faf8b98477b0a26969ef7d8b9987` | BF16 | 169 |
| pythia | EleutherAI/pythia-70m | `a39f36b100fe8a5377810d56c3f4789b9c53ac42` | F16 | 26 |

Environment: torch 2.15.0+cpu, numpy 2.4.6, 8 CPUs. All scripts run from one directory with `models/<name>/model.safetensors` downloaded by `dl.py`, using the llmscan venv.

## Rules I held myself to

- Marked and unmarked tensors are always compared at the released 16-bit precision (the mark is added in float32 and re-stored as BF16/F16 with round-to-nearest-even).
- Thresholds are nominal levels fixed before the full runs (p < 1e-3, robust |z| > 5, `mu >= 6 and Z < mu/2`); none was fitted to the outcome. The one fitted threshold (section 3) is fitted on even-indexed clean tensors and scored on odd-indexed ones.
- The false-positive rate is the fraction of *all* unmarked real tensors flagged. Caveat: detector design looked at a handful of smol and qwen tensors (`explore1.py`, not reproduced here); pythia was not looked at during design, so it is the cleanest hold-out, but it is small (26 tensors).
- "One tensor marked, the rest clean" is the setting for peer-referenced detectors (D7, section 3). That is the most favourable setting for the detector and is stated wherever used.

## Summary

| # | Claim attacked | Result | Status |
|---|---|---|---|
| 1 | 21.3 / P2: dense keyed ±ε mark at ε = 0.5 n^(-1/4)·rms and 0.1 n^(-1/4)·rms is blind-undetectable | Detected with power 100% at FPR ≤ 1% on smol and pythia **if the mark is added to the already-stored 16-bit values** (constant amplitude only). Not detected if the embedder holds a wider master, or uses Gaussian amplitudes. Moments, zero-dip, row/column tests: no power. | Contradicts the **prediction on real stored weights** for one realistic embedder; **does not contradict Theorem 21.3** (Gaussian model, no storage grid). Confirms 21.3 for the other embedders. |
| 2 | Same, on qwen | Qwen's clean LSB is already biased in every tensor. Any dense perturbation of one tensor erases that bias and is detected against its clean peers: 164-168 of 168 at FPR 1/168, including the wider-master and Gaussian embedders. | Contradicts the prediction for a **localized** mark in a file with a pipeline fingerprint. Not a theorem: needs clean peers; a mark on every tensor is not flagged. |
| 3 | 21.5 / P5: rank-one spike with delocalized u, v | No detector beat its false-positive rate at 0.8× and 2× the threshold. At 4× the best AUC is 0.82 but power at a 1% threshold is ≤ 5%. | **Confirms** 21.5 / P5 against my three detectors. |
| 4 | 21.2c / P1: encrypted payload in the lowest mantissa bit | Full-rate LSB replacement detected in 211/211, 169/169, 20/20 decidable tensors with 0/400 false positives. Half-rate: 116/211, 3/169, 11/20. An embedder that skips the power-of-two pair defeats the per-tensor test on smol and pythia; a pooled file-level statistic still separates (Z 52 clean vs −0.8 marked on smol). | The **premise** of 21.2c ("the low bit is uniform in clean files") is false for cast weights; the corollary itself is not contradicted. Contradicts P1 as stated ("uniform") in a stronger sense than file 25 reports: smol and pythia pass file 25's bias test but are measurably non-uniform. |
| 5 | Converse: file-22-identifiable marks vs `watermark.theory_channels` | Seven marks that a file-22 detector flags at |z| ≥ 60 or at size 0 leave the operation's verdict unchanged; five of them leave every per-tensor label unchanged. | The operation implements a small part of file 22. No theorem contradicted. |

---

## 1. Dense spread-spectrum mark (Theorem 21.3, P2, P13)

**Idea.** The theorem treats weights as real numbers. Released weights sit on a 16-bit grid with 7 (BF16) or 10 (F16) mantissa bits, and at ε = c·n^(-1/4)·rms the mark is 0.3 to 50 grid steps depending on the binade. Three embedders, all ending at the released precision:

- **B**: `store(stored_value + ε·s)`, the only option for someone who has just the released file.
- **A**: `store(master + ε·s)`, where `master` is a float32 value drawn uniformly inside the rounding cell of the stored value (asserted to re-store bit-exactly). This models the owner marking before export.
- **G**: as B with amplitudes ε·|N(0,1)| (Corollary 21.2a).

Detectors: **D1** chi-square of the lowest stored bit's bias, one term per binade (null: cast from wider floats); **D2** smallest coefficient of variation of |w| over rows and columns; **D3** kurtosis and sixth moment; **D4** violation of unimodality at zero; **D7** D1's log(chi/df) as a robust z against clean same-kind tensors of the same file (leave-one-out median/MAD).

<details><summary><code>lib.py</code></summary>

```python
"""Shared helpers for the red-team scripts. Real weights are read at their stored 16-bit precision."""
import json, struct, os, numpy as np, torch
ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = {"smol": "SmolLM2-135M", "qwen": "Qwen2.5-0.5B", "pythia": "pythia-70m"}
TDT = {"BF16": torch.bfloat16, "F16": torch.float16}
MANT = {"BF16": 7, "F16": 10}

def header(model):
    f = f"{ROOT}/models/{MODELS[model]}/model.safetensors"
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; h = json.loads(fh.read(n))
    h.pop("__metadata__", None)
    return f, 8 + n, h

def matrices(model, min_elements=100_000, max_elements=10**9):
    """[(name, dtype, shape)] of 2-D float tensors, sorted by name."""
    _, _, h = header(model)
    return sorted((k, v["dtype"], tuple(v["shape"])) for k, v in h.items()
                  if v["dtype"] in TDT and len(v["shape"]) == 2 and min_elements <= np.prod(v["shape"]) <= max_elements)

def words(model, name):
    """Stored 16-bit words (uint16), and dtype."""
    f, off, h = header(model)
    v = h[name]; a, b = v["data_offsets"]
    return np.fromfile(f, dtype="<u2", count=(b - a) // 2, offset=off + a).reshape(v["shape"]), v["dtype"]

def to_f32(w16, dtype):
    return torch.from_numpy(w16.view(np.int16).copy()).view(TDT[dtype]).float().numpy()

def store(x32, dtype):
    """Round float32 -> stored 16-bit words (round-to-nearest-even, as torch/safetensors export does)."""
    return torch.from_numpy(np.ascontiguousarray(x32, dtype=np.float32)).to(TDT[dtype]).view(torch.int16).numpy().view(np.uint16)

def ulp(w16, dtype):
    """Grid spacing at each stored value (float32)."""
    x = np.abs(to_f32(w16, dtype)); m = MANT[dtype]
    _, e = np.frexp(np.maximum(x, np.float32(1e-38)))       # x = f * 2^e, f in [0.5, 1)
    emin = -126 if dtype == "BF16" else -14                  # subnormals share the lowest binade's grid
    return np.exp2(np.maximum(e - 1, emin) - m).astype(np.float32)

def master(w16, dtype, rng):
    """A float32 'master' consistent with the release: uniform inside each value's rounding cell
    (the cell of a power of two is only a quarter ulp wide on the side facing zero)."""
    x = to_f32(w16, dtype); m = MANT[dtype]
    off = rng.random(x.shape, dtype=np.float32) - np.float32(0.5)
    pow2 = ((w16 & ((1 << m) - 1)) == 0) & ((w16 & 0x7FFF) >> m > 1)
    toward_zero = (off < 0) == (x > 0)
    off = np.where(pow2 & toward_zero, off * np.float32(0.5), off) * np.float32(0.999)
    return np.where(x == 0, x, x + off * ulp(w16, dtype)).astype(np.float32)

def signs(rng, shape):
    return (rng.integers(0, 2, size=shape, dtype=np.int8) * 2 - 1).astype(np.float32)

def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))

def spread_mark(x32, c, rng):
    """Keyed dense +-eps mark, eps = c * n^-1/4 * rms (Theorem 21.3 / P2: c=0.5)."""
    eps = np.float32(c * x32.size ** -0.25 * rms(x32))
    return x32 + eps * signs(rng, x32.shape), float(eps)
```

</details>

<details><summary><code>dl.py</code></summary>

```python
from huggingface_hub import snapshot_download, HfApi
import json, glob, os, struct
api = HfApi()
out = {}
for mid in ["HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen2.5-0.5B", "EleutherAI/pythia-70m"]:
    info = api.model_info(mid)
    p = snapshot_download(mid, revision=info.sha, allow_patterns=["*.safetensors", "*.json"], local_dir="models/" + mid.split("/")[1])
    out[mid] = {"revision": info.sha, "path": p}
    for f in glob.glob(p + "/*.safetensors"):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]; h = json.loads(fh.read(n))
        d = {}
        for k, v in h.items():
            if k != "__metadata__": d[v["dtype"]] = d.get(v["dtype"], 0) + 1
        out[mid][os.path.basename(f)] = d
json.dump(out, open("models.json", "w"), indent=1); print(json.dumps(out, indent=1))
```

</details>

<details><summary><code>exp1_spread.py</code></summary>

```python
"""Claim 1 (Theorem 21.3 / P2 / P13-iii): blind detectors against a keyed dense +-eps mark, eps = c n^-1/4 rms.
Two embedders, both ending at the released 16-bit precision:
  B: mark added to the stored BF16/F16 values, result re-stored (round-to-nearest-even)
  A: mark added to a float32 master consistent with the release, then stored
  G: like B but amplitudes N(0, eps^2) (Corollary 21.2a) instead of +-eps
Per tensor we record detector statistics for the clean tensor and each marked version."""
import sys, json, math, zlib, numpy as np
from scipy import stats
from lib import *

def d1_binade_parity(w16, dt, min_count=500):
    """chi-square of the lowest stored bit's bias, one term per binade. Null: cast from wider floats."""
    m = MANT[dt]; w = w16.ravel(); w = w[(w & 0x7FFF) != 0]
    e = ((w & 0x7FFF) >> m).astype(np.int64)
    n = np.bincount(e, minlength=256).astype(np.float64); ones = np.bincount(e, weights=(w & 1), minlength=256)
    ok = n >= min_count
    z = (2 * ones[ok] - n[ok]) / np.sqrt(n[ok])
    chi, df = float(np.sum(z * z)), int(ok.sum())
    return {"chi": chi, "df": df, "log10p": float(stats.chi2.logsf(chi, df) / math.log(10)), "maxabsz": float(np.abs(z).max())}

def d2_dead_unit(x):
    """smallest coefficient of variation of |values| over rows and columns (half-normal: 0.756; +-eps: 0)."""
    a = np.abs(x).astype(np.float64)
    out = []
    for ax in (0, 1):
        mu = a.mean(ax); sd = a.std(ax)
        out.append(float(np.min(sd / np.maximum(mu, 1e-30))))
    return min(out)

def d3_moments(x):
    c = x.astype(np.float64).ravel(); c -= c.mean(); v = np.mean(c * c)
    return {"rms": math.sqrt(v), "kurt": float(np.mean(c ** 4) / v ** 2 - 3), "m6": float(np.mean(c ** 6) / v ** 3)}

def d4_zero_dip(x):
    """unimodality at zero: N(|x|<t) >= N(t<=|x|<2t) for a density peaked at 0. Largest violation z over scales t."""
    a = np.sort(np.abs(x).ravel()); r = rms(x); best = -1e9
    for t in np.geomspace(0.002, 0.2, 25) * r:
        n1 = np.searchsorted(a, t); n2 = np.searchsorted(a, 2 * t) - n1
        if n1 + n2 > 50: best = max(best, (n2 - n1) / math.sqrt(n1 + n2))
    return float(best)

def detect(w16, dt):
    x = to_f32(w16, dt)
    return {"d1": d1_binade_parity(w16, dt), "d2": d2_dead_unit(x), "d3": d3_moments(x), "d4": d4_zero_dip(x)}

def informed_errors(marked16, clean16, dt, key_signs, bits):
    d = (to_f32(marked16, dt) - to_f32(clean16, dt)).ravel() * key_signs.ravel()
    usable = d.size - d.size % 64
    return int(np.sum(np.sign(d[:usable].reshape(64, -1).sum(1)) != bits))

model = sys.argv[1]; cs = [float(c) for c in sys.argv[2].split(",")]
rows = []
for name, dt, shape in matrices(model):
    w16, dt = words(model, name); x = to_f32(w16, dt); n = x.size
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    row = {"model": model, "tensor": name, "dtype": dt, "n": n, "clean": detect(w16, dt)}
    xm = master(w16, dt, rng)
    assert np.array_equal(store(xm, dt), w16), name
    for c in cs:
        eps = np.float32(c * n ** -0.25 * rms(x))
        bits = signs(rng, 64); s = signs(rng, x.shape)
        usable = n - n % 64
        code = np.ones(n, np.float32); code[:usable] = np.repeat(bits, usable // 64)
        delta = (eps * code.reshape(x.shape) * s)
        for scen, base, d in (("B", x, delta), ("A", xm, delta),
                              ("G", x, delta * np.abs(rng.standard_normal(x.shape, dtype=np.float32)))):
            ref16 = w16 if scen != "A" else store(xm, dt)
            m16 = store(base + d, dt)
            r = detect(m16, dt); r["eps_over_rms"] = float(eps / rms(x)); r["informed_bit_errors"] = informed_errors(m16, ref16, dt, s, bits)
            row[f"{scen}_c{c}"] = r
    rows.append(row); print(name, flush=True)
json.dump(rows, open(f"out/exp1_{model}.json", "w"))
```

</details>

<details><summary><code>an1.py</code></summary>

```python
import json, numpy as np
def auc(neg, pos):
    neg, pos = np.asarray(neg), np.asarray(pos); a = np.concatenate([neg, pos]); r = a.argsort().argsort() + 1
    return (r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
R = {m: json.load(open(f"out/exp1_{m}.json")) for m in ("smol", "qwen", "pythia")}
for m, rows in R.items():
    print("==", m, len(rows), "tensors")
    for key in ["clean"] + [k for k in rows[0] if k[:2] in ("A_", "B_", "G_")]:
        d1 = np.array([r[key]["d1"]["log10p"] for r in rows]); d2 = np.array([r[key]["d2"] for r in rows]); d4 = np.array([r[key]["d4"] for r in rows])
        s = f"{key:8s} D1 p<1e-3: {int((d1 < -3).sum()):3d}/{len(rows)} | D2 cv<0.3: {int((d2 < 0.3).sum()):3d} | D4 z>4: {int((d4 > 4).sum()):3d}"
        if key != "clean":
            c = lambda f: [f(r["clean"]) for r in rows]; k = lambda f: [f(r[key]) for r in rows]
            s += " | AUC kurt %.3f m6 %.3f d4 %.3f d1 %.3f | max informed bit errors %d | eps/rms %.4f-%.4f" % (
                auc(c(lambda x: x["d3"]["kurt"]), k(lambda x: x["d3"]["kurt"])), auc(c(lambda x: x["d3"]["m6"]), k(lambda x: x["d3"]["m6"])),
                auc(c(lambda x: x["d4"]), k(lambda x: x["d4"])), auc(c(lambda x: x["d1"]["chi"] / x["d1"]["df"]), k(lambda x: x["d1"]["chi"] / x["d1"]["df"])),
                max(r[key]["informed_bit_errors"] for r in rows), min(r[key]["eps_over_rms"] for r in rows), max(r[key]["eps_over_rms"] for r in rows))
        print(s)
    for key in ("clean", "A_c0.5"):
        print("  D2 flagged", key, [(r["tensor"], round(r[key]["d2"], 3)) for r in rows if r[key]["d2"] < 0.3])
```

</details>

<details><summary><code>an1b.py</code></summary>

```python
"""D7: peer-referenced binade-parity. r = log(chi/df) of D1; robust z against clean same-kind tensors of the same file
(leave-one-out median/MAD); flag |z| > 5 (fixed in advance). One tensor marked at a time."""
import json, re, numpy as np
kind = lambda n: re.sub(r"\.\d+\.", ".#.", n)
for m in ("smol", "qwen", "pythia"):
    rows = json.load(open(f"out/exp1_{m}.json")); r = lambda d: np.log(d["d1"]["chi"] / d["d1"]["df"])
    by = {}
    for x in rows: by.setdefault(kind(x["tensor"]), []).append(x)
    out = {}
    for k, g in by.items():
        if len(g) < 6: continue
        c = np.array([r(x["clean"]) for x in g])
        for i, x in enumerate(g):
            p = np.delete(c, i); med = np.median(p); mad = 1.4826 * np.median(np.abs(p - med)) + 1e-9
            for key in x:
                if key == "clean" or key[:2] in ("A_", "B_", "G_"): out.setdefault(key, []).append(abs(r(x[key]) - med) / mad > 5)
    print(m, {k: f"{sum(v)}/{len(v)}" for k, v in out.items()})
```

</details>

<details><summary><code>diag1.py</code></summary>

```python
"""Mechanism of D1 on embedder B: per-binade LSB z before/after, and the fraction of elements whose stored word changed."""
import sys, zlib, numpy as np
from lib import *
model, name, c = sys.argv[1], sys.argv[2], float(sys.argv[3])
w16, dt = words(model, name); x = to_f32(w16, dt); n = x.size; m = MANT[dt]
rng = np.random.default_rng(1); eps = np.float32(c * n ** -0.25 * rms(x)); s = signs(rng, x.shape)
b16 = store(x + eps * s, dt); xm = master(w16, dt, rng); a16 = store(xm + eps * s, dt)
print("eps/rms %.4f  eps %.3e" % (eps / rms(x), eps))
e0 = ((w16 & 0x7FFF) >> m).astype(int)
for e in np.unique(e0):
    k = e0 == e
    if k.sum() < 20000: continue
    u = float(ulp(w16[k][:1], dt)[0]); z = lambda w, sel: (2 * np.count_nonzero(w[sel] & 1) - sel.sum()) / np.sqrt(sel.sum())
    eb = ((b16 & 0x7FFF) >> m).astype(int) == e; ea = ((a16 & 0x7FFF) >> m).astype(int) == e
    print("exp %3d n %8d eps/ulp %7.3f | LSB z clean %6.1f B %7.1f A %6.1f | word changed B %.3f A %.3f | distinct mantissas clean %d B %d A %d" % (
        e, k.sum(), eps / u, z(w16, k), z(b16, eb), z(a16, ea), np.mean(b16[k] != w16[k]), np.mean(a16[k] != w16[k]),
        len(np.unique(w16[k] & ((1 << m) - 1))), len(np.unique(b16[eb] & ((1 << m) - 1))), len(np.unique(a16[ea] & ((1 << m) - 1)))))
```

</details>


Run: `python exp1_spread.py {smol,qwen,pythia} 0.5,0.1`, then `python an1.py`, `python an1b.py`.

**Numbers.** ε/rms was 0.0069-0.027 at c = 0.5 and 0.0009-0.0055 at c = 0.1. The keyed informed verifier decoded 64 bits with 0 errors in every tensor, embedder and amplitude (406 tensors × 6 cases).

D1, flagged at p < 1e-3 (count / tensors):

| | clean (FPR) | B c=0.5 | B c=0.1 | A c=0.5 | A c=0.1 | G c=0.5 | G c=0.1 |
|---|---|---|---|---|---|---|---|
| smol | 2/211 | 211/211 | 211/211 | 2/211 | 3/211 | 3/211 | 2/211 |
| pythia | 0/26 | 26/26 | 26/26 | 1/26 | 0/26 | 0/26 | 0/26 |
| qwen | **169/169** | 169/169 | 169/169 | 169/169 | 169/169 | 83/169 | 169/169 |

D1 is invalid on qwen (false-positive rate 100%): pooled over the three models its FPR is 171/406, so it only counts as a detector for files whose clean low bit is unbiased.

D7, flagged at robust |z| > 5, one tensor marked at a time (kinds with ≥ 6 tensors):

| | clean (FPR) | B c=0.5 | B c=0.1 | A c=0.5 | A c=0.1 | G c=0.5 | G c=0.1 |
|---|---|---|---|---|---|---|---|
| smol | 1/210 | 210/210 | 195/210 | 2/210 | 0/210 | 1/210 | 2/210 |
| qwen | 1/168 | 168/168 | 38/168 | 164/168 | 166/168 | 168/168 | 168/168 |
| pythia | 4/24 | 24/24 | 24/24 | 1/24 | 1/24 | 2/24 | 2/24 |

D7's FPR on pythia is 17% (4/24), so it does not count there.

Other detectors, AUC marked vs clean (0.5 = no information), all models and amplitudes: kurtosis 0.487-0.501, sixth moment 0.494-0.501, D4 0.39-0.56. D2 flagged the same tensors clean and marked (`model.embed_tokens.weight`, `embed_out.weight`: real constant-ish rows), plus one extra pythia tensor at c = 0.5 for embedder A only.

**Mechanism of the B detection (measured with `diag1.py` on `model.layers.5.mlp.up_proj.weight`, smol, c = 0.5).** Per-binade LSB z-scores go from |z| ≤ 1.1 clean to +34, +24, −13, −10, +4 after B, and stay ≤ 2.6 after A. In those binades ε is 3 to 49 grid steps. My reading, not proven: a grid point plus a constant, re-rounded on the coarser grid of the neighbouring binade, is not equidistributed over that grid. A wider master (A) or a random amplitude (G) removes the lattice alignment, which matches the data.

**Verdict.**
- Embedder B, constant ±ε: **contradicts the prediction** that this mark is blind-undetectable on real weights (P2 "real", P13), at c = 0.5 and at c = 0.1, on smol (power 211/211 at FPR 2/211) and pythia (26/26 at 0/26). It does **not** contradict Theorem 21.3, whose hypotheses are a Gaussian law on real numbers; it shows the theorem's model omits a channel that file 22 would call deterministic (the grid).
- Embedders A and G on smol and pythia: **confirms** 21.3 against every detector I built.
- Qwen: a separate effect. The clean file has a file-wide LSB bias (file 25's P1 failure; I measure LSB = 1 fractions of 0.42-0.44 per binade). Any dense perturbation above about one grid step replaces it with a near-uniform bit, so a single marked tensor stands out from its peers whatever the embedder. This is an exchangeability detection (22.5) and inherits its limit: mark every tensor and nothing is anomalous.

## 2. What did not work against claim 1

Reported plainly: higher moments, zero-dip/unimodality, row/column coefficient of variation, and (exploratory only, no FPR measured, not counted) sorted-value smoothness and distinct-mantissa counts gave no separation for embedder A. I found no detector for an embedder who marks a wider master or randomises the amplitude, on smol or pythia.

## 3. Rank-one spike (Proposition 21.5, P5)

**Idea.** θ·u·vᵀ with Haar-random u, v and θ = t·rms·(mn)^(1/4), t ∈ {0.8, 2, 4}, added to the stored weights and re-stored. One tensor marked, its same-kind neighbours in depth (L±1, L±2) clean. Blind features: **f1** top-8 energy fraction and **f2** largest log-gap among the top 16 singular values, each minus the neighbours' median; **f3** smallest alignment of a top-8 singular vector with the neighbours' top-32 subspaces (a planted random direction has no counterpart in adjacent layers). Threshold = 99th percentile of the feature on even-indexed clean tensors; FPR and power are measured on odd-indexed tensors.

<details><summary><code>exp2_spike.py</code></summary>

```python
"""Claim 2 (Proposition 21.5 / P5): rank-one spike theta*u*v^T, theta = t*rms*(mn)^(1/4), Haar-random u, v, added to
the stored weights and re-stored at the same 16-bit precision. One tensor is marked at a time; its same-kind
neighbours in depth (L-2..L+2) stay clean, which is the most favourable case for an exchangeability detector.
Features (all blind): f1 top-8 energy fraction, f2 largest log-gap among the top 16 singular values, each as a
residual against the median of the neighbours; f3 smallest cross-layer alignment of a top-8 residual-side singular
vector with the neighbours' top-32 subspaces (a planted random direction should be an orphan)."""
import sys, json, re, zlib, numpy as np
from lib import *
model = sys.argv[1]; TS = (0.8, 2.0, 4.0); R, K = 32, 8
WR = ("o_proj", "down_proj", "attention.dense", "dense_4h_to_h")
kind = lambda n: re.sub(r"\.\d+\.", ".#.", n); layer = lambda n: int(re.search(r"\.(\d+)\.", n).group(1))

def feats(z, writer):
    U, s, V = np.linalg.svd(z, full_matrices=False)
    return {"s": s[:64], "f1": float(np.sum(s[:K] ** 2) / np.sum(s ** 2)), "f2": float(np.max(np.diff(-np.log(s[:17])))),
            "B": (U[:, :R] if writer else V[:R].T).astype(np.float32), "U": U[:, :64], "V": V[:64]}

groups = {}
for name, dt, shape in matrices(model, max_elements=5_000_000):
    if re.search(r"\.\d+\.", name): groups.setdefault(kind(name), []).append(name)
rows = []
for k, names in groups.items():
    names.sort(key=layer); writer = any(s in k for s in WR); C, M = [], []
    for name in names:
        w16, dt = words(model, name); x = to_f32(w16, dt).astype(np.float64); m, n = x.shape
        rng = np.random.default_rng(zlib.crc32(name.encode()) + 2)
        u = rng.standard_normal(m); u /= np.linalg.norm(u); v = rng.standard_normal(n); v /= np.linalg.norm(v)
        c = feats(x, writer); c.pop("U"); c.pop("V"); C.append(c); mk = {}
        for t in TS:
            theta = t * rms(x) * (m * n) ** 0.25
            f = feats(to_f32(store((x + theta * np.outer(u, v)).astype(np.float32), dt), dt).astype(np.float64), writer)
            ov = np.abs(f.pop("U").T @ u) * np.abs(f.pop("V") @ v); i = int(np.argmax(ov))
            f.update(planted_index=i, overlap=float(ov[i]), n_clean_sv_above_theta=int(np.sum(c["s"] > theta)),
                     s1_over_gauss_edge=float(c["s"][0] / (rms(x) * (m ** .5 + n ** .5))))
            mk[t] = f
        M.append(mk); print(name, flush=True)
    for i, name in enumerate(names):
        nb = [j for j in range(i - 2, i + 3) if j != i and 0 <= j < len(names)]
        Q, _ = np.linalg.qr(np.concatenate([C[j]["B"] for j in nb if abs(j - i) == 1], 1))
        def res(f):
            return {"f1": f["f1"] - float(np.median([C[j]["f1"] for j in nb])), "f2": f["f2"] - float(np.median([C[j]["f2"] for j in nb])),
                    "f3": -float(np.min(np.sum((Q.T @ f["B"][:, :K]) ** 2, 0)))}
        row = {"model": model, "tensor": name, "kind": k, "shape": list(words(model, name)[0].shape), "clean": res(C[i])}
        for t in TS:
            row[f"t{t}"] = res(M[i][t]) | {a: M[i][t][a] for a in ("planted_index", "overlap", "n_clean_sv_above_theta", "s1_over_gauss_edge")}
        rows.append(row)
json.dump(rows, open(f"out/exp2_{model}.json", "w"))
```

</details>

<details><summary><code>an2.py</code></summary>

```python
import json, sys, numpy as np
def auc(neg, pos):
    neg, pos = np.asarray(neg), np.asarray(pos); a = np.concatenate([neg, pos]); r = a.argsort().argsort() + 1
    return (r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
for m in sys.argv[1:]:
    rows = json.load(open(f"out/exp2_{m}.json")); print("==", m, len(rows), "matrices")
    for t in ("t0.8", "t2.0", "t4.0"):
        s = f"{t}: planted spike is top-1 in {sum(r[t]['planted_index'] == 0 for r in rows)}, top-8 in {sum(r[t]['planted_index'] < 8 for r in rows)} of {len(rows)}; median index {int(np.median([r[t]['planted_index'] for r in rows]))}; median overlap {np.median([r[t]['overlap'] for r in rows]):.2f}; median #clean sv > theta {int(np.median([r[t]['n_clean_sv_above_theta'] for r in rows]))} |"
        for f in ("f1", "f2", "f3"):
            c = np.array([r["clean"][f] for r in rows]); k = np.array([r[t][f] for r in rows])
            # threshold tuned on even-indexed clean tensors (99th pct), FPR and power on odd-indexed ones
            thr = np.quantile(c[0::2], 0.99)
            s += f" {f}: AUC {auc(c, k):.3f}, FPR {np.mean(c[1::2] > thr):.3f}, power {np.mean(k[1::2] > thr):.3f} (n={len(c[1::2])});"
        print(s)
```

</details>


Matrices up to 5 000 000 elements with a layer index: smol 210, qwen 168, pythia 24.

| model | t | planted spike is top-1 / top-8 | median clean singular values above θ (of 64 kept) | f1 AUC, FPR, power | f2 AUC, FPR, power | f3 AUC, FPR, power | held-out n |
|---|---|---|---|---|---|---|---|
| smol | 0.8 | 5 / 36 of 210 | 64 | 0.498, 0, 0 | 0.501, 0, 0 | 0.501, 0, 0 | 105 |
| smol | 2 | 46 / 164 | 27 | 0.544, 0, 0 | 0.527, 0, 0 | 0.564, 0, 0 | 105 |
| smol | 4 | 167 / 210 | 0 | 0.817, 0, 0 | 0.723, 0, 0.048 | 0.784, 0, 0 | 105 |
| qwen | 0.8 | 1 / 17 of 168 | 64 | 0.497, 0, 0 | 0.499, 0, 0 | 0.499, 0.012, 0.012 | 84 |
| qwen | 2 | 26 / 100 | 62 | 0.520, 0, 0 | 0.525, 0, 0 | 0.534, 0.012, 0.012 | 84 |
| qwen | 4 | 111 / 167 | 0 | 0.690, 0, 0 | 0.656, 0, 0.036 | 0.723, 0.012, 0.012 | 84 |
| pythia | 0.8 | 0 / 2 of 24 | 64 | 0.483, 0.083, 0.083 | 0.507, 0.083, 0 | 0.488, 0, 0 | 12 |
| pythia | 2 | 1 / 13 | 37 | 0.505, 0.083, 0.083 | 0.493, 0.083, 0 | 0.491, 0, 0 | 12 |
| pythia | 4 | 9 / 24 | 1 | 0.569, 0.083, 0.083 | 0.507, 0.083, 0 | 0.689, 0, 0 | 12 |

**Verdict: confirms** Proposition 21.5 / P5 against these detectors. Even at 4× the Gaussian threshold, where the spike is the top singular value in 167/210 smol matrices, a blind test cannot say so, because clean neighbours differ by as much. The pythia rows have 12 held-out tensors and carry little weight. Not tested: sparse u, v (the revised 21.5 at `02bb125` already concedes entrywise tests detect those).

## 4. Encrypted payload in the lowest mantissa bit (Corollary 21.2c, P1)

**Idea.** LSB replacement leaves every pair sum h(2j) + h(2j+1) of the mantissa histogram unchanged, so the marked file itself predicts what the clean pair split should have been if the values were cast from wider floats: (i) a power of two (mantissa 0) has a rounding cell 0.75 grid steps wide, not 1, because the grid below it is twice as fine; (ii) the density is not flat inside a binade, with a log-slope fitted from the pair sums. **D5**: Z ~ N(0,1) if the bits are uniform, N(μ,1) if cast; μ is computed from pair sums only. Decision "flattened" iff μ ≥ 6 and Z < μ/2, no tuning. Payload: independent uniform bits (ciphertext) in a fraction ρ of the elements.

<details><summary><code>exp3_lsb.py</code></summary>

```python
"""Claim 3 (Corollary 21.2c / P1): encrypted payload in the lowest stored mantissa bit of BF16/F16 weights.
Detector D5 ("pair deficit"): LSB replacement leaves every pair sum S_j = h(2j) + h(2j+1) of the mantissa
histogram unchanged, so the clean pair split can be predicted from the marked file itself:
  (i) a value with mantissa 0 (a power of two) has a rounding cell 0.75 ulp wide, not 1 ulp;
  (ii) inside a binade the density is not flat: log-density slope fitted to the pair sums.
Z is N(0,1) if the LSBs are uniform (marked), N(mu,1) if the values were cast from wider floats (clean);
mu is computed from the pair sums only. Decision: 'flattened' iff mu >= 6 and Z < mu/2 (no tuning)."""
import sys, json, math, zlib, numpy as np
from lib import *

def d5(w16, dt, min_count=1000):
    m = MANT[dt]; K = 1 << m; w = w16.ravel()
    key = (w >> m).astype(np.int64)                      # sign+exponent
    h = np.bincount(key * K + (w & (K - 1)), minlength=(1 << (16 - m)) * K).reshape(-1, K).astype(np.float64)
    T = lam = 0.0
    j = np.arange(K // 2, dtype=np.float64)
    for b in range(h.shape[0]):
        e = b & ((1 << (15 - m)) - 1)
        if e == 0 or e == (1 << (15 - m)) - 1 or h[b].sum() < min_count: continue   # subnormals, inf/nan
        even, odd = h[b, 0::2], h[b, 1::2]; S = even + odd
        width = np.full(K // 2, 2.0); width[0] = 1.75
        ok = S > 0
        coef = np.polyfit(j[ok], np.log(S[ok] / width[ok]), 2, w=np.sqrt(S[ok])) if ok.sum() > 8 else np.zeros(3)
        slope = 2 * coef[0] * j + coef[1]               # d log f per pair index = per 2 grid steps
        a_even = np.where(j == 0, 0.75, 1.0) * np.exp(-slope / 4); a_odd = np.exp(slope / 4)
        delta = a_odd / (a_even + a_odd) - 0.5         # predicted P(LSB=1 | pair) - 1/2 for a cast
        T += float(np.sum(delta * (odd - even))); lam += float(np.sum(delta * delta * S))
    if lam == 0: return {"Z": 0.0, "mu": 0.0}
    return {"Z": T / math.sqrt(lam), "mu": 2 * math.sqrt(lam)}

def global_z(w16):
    w = w16.ravel(); w = w[(w & 0x7FFF) != 0]
    return float((2 * np.count_nonzero(w & 1) - w.size) / math.sqrt(w.size))

if __name__ == "__main__":
    model = sys.argv[1]; rows = []
    for name, dt, shape in matrices(model):
        w16, dt = words(model, name)
        rng = np.random.default_rng(zlib.crc32(name.encode()) + 3)
        row = {"model": model, "tensor": name, "dtype": dt, "n": int(w16.size), "clean": d5(w16, dt) | {"global_lsb_z": global_z(w16)}}
        for rho in (1.0, 0.5, 0.25):
            pay = rng.integers(0, 2, size=w16.shape, dtype=np.uint16)       # ciphertext bits
            use = rng.random(w16.shape) < rho if rho < 1 else np.ones(w16.shape, bool)
            m16 = np.where(use, (w16 & 0xFFFE) | pay, w16)
            row[f"lsb_rho{rho}"] = d5(m16, dt) | {"global_lsb_z": global_z(m16)}
        rows.append(row)
    json.dump(rows, open(f"out/exp3_{model}.json", "w"))
    for key in ("clean", "lsb_rho1.0", "lsb_rho0.5", "lsb_rho0.25"):
        r = [x[key] for x in rows]; mu = np.array([x["mu"] for x in r]); Z = np.array([x["Z"] for x in r]); dec = mu >= 6
        print(model, key, "tensors", len(r), "decidable(mu>=6)", int(dec.sum()), "flagged", int((dec & (Z < mu / 2)).sum()),
              "| Z-mu: mean %.2f sd %.2f | Z: mean %.2f sd %.2f | median mu %.1f" % ((Z - mu).mean(), (Z - mu).std(), Z.mean(), Z.std(), np.median(mu)),
              "| |global z|>=4: %d" % sum(abs(x["global_lsb_z"]) >= 4 for x in r))
```

</details>

<details><summary><code>exp3b_variants.py</code></summary>

```python
"""Claim 3, smarter embedders against D5: (m) LSB matching (+-1 on the stored word when the bit differs),
(s) LSB replacement that skips the power-of-two pair (mantissa 0 and 1) in every binade."""
import sys, json, zlib, numpy as np
from lib import *
from exp3_lsb import d5
model = sys.argv[1]; rows = []
for name, dt, shape in matrices(model):
    w16, dt = words(model, name); m = MANT[dt]
    rng = np.random.default_rng(zlib.crc32(name.encode()) + 33)
    pay = rng.integers(0, 2, size=w16.shape, dtype=np.uint16)
    mag = w16 & 0x7FFF; safe = (mag > 1) & (mag < 0x7F00)
    step = np.where(rng.random(w16.shape) < 0.5, 1, -1).astype(np.int32)
    mm = np.where(safe & ((w16 & 1) != pay), (w16.astype(np.int32) + step).astype(np.uint16), w16)
    skip = (w16 & ((1 << m) - 1)) <= 1
    ms = np.where(skip, w16, (w16 & 0xFFFE) | pay)
    rows.append({"tensor": name, "match": d5(mm, dt), "skip_pow2": d5(ms, dt)})
json.dump(rows, open(f"out/exp3b_{model}.json", "w"))
for key in ("match", "skip_pow2"):
    mu = np.array([r[key]["mu"] for r in rows]); Z = np.array([r[key]["Z"] for r in rows]); dec = mu >= 6
    print(model, key, "decidable", int(dec.sum()), "flagged", int((dec & (Z < mu / 2)).sum()), "of", len(rows), "| median Z/mu %.2f" % np.median(Z / mu))
```

</details>

<details><summary><code>exp3c_slope_only.py</code></summary>

```python
"""Claim 3, residual signal once the embedder skips the power-of-two pair: D5 restricted to pairs j >= 1 (density slope
only), pooled over all large matrices of a model. Z_pool ~ N(0,1) if marked, N(mu_pool,1) if cast."""
import sys, math, zlib, numpy as np
from lib import *
def d5_slope(w16, dt, min_count=1000):
    m = MANT[dt]; K = 1 << m; w = w16.ravel(); key = (w >> m).astype(np.int64)
    h = np.bincount(key * K + (w & (K - 1)), minlength=(1 << (16 - m)) * K).reshape(-1, K).astype(np.float64)
    T = lam = 0.0; j = np.arange(K // 2, dtype=np.float64)
    for b in range(h.shape[0]):
        e = b & ((1 << (15 - m)) - 1)
        if e == 0 or e == (1 << (15 - m)) - 1 or h[b].sum() < min_count: continue
        even, odd = h[b, 0::2], h[b, 1::2]; S = even + odd; ok = S > 0; ok[0] = False
        if ok.sum() <= 8: continue
        coef = np.polyfit(j[ok], np.log(S[ok]), 2, w=np.sqrt(S[ok])); slope = 2 * coef[0] * j + coef[1]
        delta = 1 / (1 + np.exp(-slope / 2)) - 0.5; delta[0] = 0
        T += float(np.sum(delta * (odd - even))); lam += float(np.sum(delta * delta * S))
    return T, lam
model = sys.argv[1]; acc = {"clean": [0, 0], "skip_pow2": [0, 0]}; per = []
for name, dt, shape in matrices(model):
    w16, dt = words(model, name); m = MANT[dt]
    rng = np.random.default_rng(zlib.crc32(name.encode()) + 33); pay = rng.integers(0, 2, size=w16.shape, dtype=np.uint16)
    ms = np.where((w16 & ((1 << m) - 1)) <= 1, w16, (w16 & 0xFFFE) | pay)
    for k, w in (("clean", w16), ("skip_pow2", ms)):
        T, lam = d5_slope(w, dt); acc[k][0] += T; acc[k][1] += lam
        if k == "clean": per.append(2 * math.sqrt(lam))
for k, (T, lam) in acc.items():
    print(model, k, "pooled Z %.2f  mu %.2f | per-tensor mu median %.2f max %.2f" % (T / math.sqrt(lam), 2 * math.sqrt(lam), np.median(per), max(per)))
```

</details>


Flagged / decidable tensors (decidable = μ ≥ 6; all of smol and qwen, 20 of 26 pythia):

| | clean (FPR) | ρ = 1 | ρ = 0.5 | ρ = 0.25 | LSB matching (±1 grid step) | replacement skipping mantissa 0 and 1 |
|---|---|---|---|---|---|---|
| smol | 0/211 | 211/211 | 116/211 | 5/211 | 2/211 | 0/211 |
| qwen | 0/169 | 169/169 | 3/169 | 0/169 | 1/169 | 161/169 |
| pythia | 0/20 | 20/20 | 11/20 | 1/20 | 1/20 | 0/20 |

Pooled over a whole file, using the density slope only (pairs j ≥ 1), for the embedder that skips the power-of-two pair:

| | clean Z | marked Z | expected μ if cast |
|---|---|---|---|
| smol | 51.98 | −0.78 | 52.54 |
| pythia | 9.49 | 0.21 | 9.13 |
| qwen | 2235 | 1.39 | 101.4 |

The pooled statistic has one clean sample per model, so no false-positive rate can be stated for it; smol and pythia land on the predicted μ, qwen does not (its bias is 20 times larger than a cast explains, so the cast model is wrong for that file).

**Verdict.**
- Full-rate LSB replacement of ciphertext is detected per tensor: power 400/400 at 0/400 false positives. This **contradicts prediction P1's reading** that smol and pythia have a uniform low bit (they pass a bias test at |z| < 4 but deviate from uniform in a predictable way), and it **falsifies the premise** of Corollary 21.2c for cast weights. The corollary, "if the channel is uniform, then undetectable", is not contradicted.
- The capacity figure printed by `watermark.theory_channels` ("134 479 872 bits could be hidden there with no statistical trace" for smol) is therefore too high for plain LSB replacement.
- Negative results: ρ ≤ 0.25 is not detected per tensor; LSB matching evades D5; skipping one pair per binade evades the per-tensor test on smol and pythia.

## 5. Converse attack: identifiable marks that `watermark.theory_channels` does not report

**What the operation reads** (`channels.py`): bias of bit planes 0-3 but only plane 0 enters the score; lag-1 agreement and byte histogram of plane 0; distinct values among the first 65 536 words of each 1 MiB chunk; zero low 16/13 bits for F32; ±0 dropped. File verdict is `watermark-evidence` only if the structured tensors number more than max(3, 10× expected) **and** fewer than half.

<details><summary><code>exp4_evade.py</code></summary>

```python
"""Opposite attack: marks that file 22 calls identifiable, run through `watermark.theory_channels` (commit 1040466).
Every marked file is written locally to out/evade/ and deleted after the run."""
import os, re, json, math, sys, numpy as np, torch
from safetensors.torch import save_file, load_file
from llmscan import ops
import llmscan.watermark.theory  # registers the operations
from lib import *

OUT = f"{ROOT}/out/evade"; os.makedirs(OUT, exist_ok=True)
ID = b"RECIPIENT=0042;LICENSE=ACME-2026;"            # plaintext identifier
def plain_bits(n):
    b = np.unpackbits(np.frombuffer(ID, np.uint8)); return np.resize(b, n).astype(np.uint16)
def comp_rep_bits(n, rng):
    """rate-1/2 repetition code: every payload byte B is followed by its complement ~B (payload itself is ciphertext)."""
    B = rng.integers(0, 256, size=n // 16 + 1, dtype=np.uint8)
    return np.unpackbits(np.stack([B, ~B], 1).ravel())[:n].astype(np.uint16)

def load_words(model):
    f, _, h = header(model)
    t = load_file(f)
    return {k: v for k, v in t.items()}
def w16_of(t): return t.view(torch.int16).numpy().view(np.uint16)
def from_w16(w, dt): return torch.from_numpy(w.view(np.int16).copy()).view(TDT[dt])
def run(tensors, tag):
    p = f"{OUT}/{tag}.safetensors"; save_file(tensors, p)
    r = ops.run("watermark.theory_channels", {"model": p, "tensors": True}); os.remove(p)
    ev = r["evidence"]
    return {"verdict": ev["verdict"], "score": round(ev["score"], 2), "channels": r["channels"], "large_tensors": r["large_tensors"],
            "undetectable_capacity_bits": r["undetectable_capacity_bits"], "by_tensor": {x["name"]: x["channel"] for x in r["tensors"]}}
def short(r): return {k: v for k, v in r.items() if k != "by_tensor"}

res = {}
T = load_words("smol"); DT = "BF16"
large = sorted(k for k, v in T.items() if v.ndim == 2 and v.numel() >= 100_000)
rng = np.random.default_rng(7)
def lsb_z(w, plane=0):
    b = (w.ravel() >> plane) & 1; return float((2 * b.sum(dtype=np.int64) - b.size) / math.sqrt(b.size))
def lag_z(w, lag):
    b = (w.ravel() & 1).astype(np.int8); a = np.count_nonzero(b[lag:] == b[:-lag]); n = b.size - lag
    return float((2 * a - n) / math.sqrt(n))

res["control_clean"] = short(run(T, "clean"))
# positive control: plaintext in the LSB of 20 tensors -> the operation should say watermark-evidence
M = dict(T)
for k in large[:20]:
    w = w16_of(T[k]).copy(); M[k] = from_w16((w & 0xFFFE) | plain_bits(w.size).reshape(w.shape), DT)
res["control_plaintext_lsb_20_tensors"] = short(run(M, "c20"))

# E1: plaintext in bit plane 1 (second-lowest mantissa bit) of every large tensor
M = dict(T); zs = []
for k in large:
    w = w16_of(T[k]).copy(); m = (w & 0xFFFD) | (plain_bits(w.size).reshape(w.shape) << 1); M[k] = from_w16(m, DT); zs.append(abs(lsb_z(m, 1)))
res["E1_plaintext_bitplane1_all"] = short(run(M, "e1")) | {"reference_detector": "bit-plane-1 bias |z| (Prop 22.2)", "min_abs_z": min(zs), "median_abs_z": float(np.median(zs)),
                                                      "clean_max_abs_z": max(abs(lsb_z(w16_of(T[k]), 1)) for k in large)}
# E2: complement-repetition code in the LSB of every large tensor
M = dict(T); zs = []
for k in large:
    w = w16_of(T[k]).copy(); m = (w & 0xFFFE) | comp_rep_bits(w.size, rng).reshape(w.shape); M[k] = from_w16(m, DT); zs.append(lag_z(m, 8))
res["E2_complement_repetition_lsb_all"] = short(run(M, "e2")) | {"reference_detector": "LSB autocorrelation at lag 8, z (Prop 22.2)", "max_z": max(zs), "median_z": float(np.median(zs)),
                                                            "clean_max_abs_z": max(abs(lag_z(w16_of(T[k]), 8)) for k in large)}
# E3: plaintext in the LSB of every large tensor (majority rule), and of only 3 tensors (minimum-count rule)
for tag, sel in (("E3_plaintext_lsb_all", large), ("E3b_plaintext_lsb_3_tensors", large[:3])):
    M = dict(T)
    for k in sel:
        w = w16_of(T[k]).copy(); M[k] = from_w16((w & 0xFFFE) | plain_bits(w.size).reshape(w.shape), DT)
    r = run(M, tag[:3]); res[tag] = short(r) | {"marked_tensors": len(sel), "marked_labelled_structured": sum(r["by_tensor"].get(k) == "structured" for k in sel),
        "reference_detector": "LSB byte-histogram / bias (Prop 22.2)", "min_abs_lsb_z_marked": min(abs(lsb_z(w16_of(M[k]))) for k in sel)}
# E4: deterministic channel (BF16 upcast to F32, 16 zero low bits); payload in the low 16 bits of 1000 elements
U = {k: v.float() for k, v in T.items()}
res["E4_control_upcast_clean"] = short(run(U, "u0"))
for tag, sel in (("E4_upcast_residue_3_tensors", large[:3]), ("E4b_upcast_residue_all_tensors", large)):
    M = dict(U); n_el = 0
    for k in sel:
        w = U[k].numpy().view(np.uint32).copy().ravel(); idx = rng.choice(w.size, 1000, replace=False)
        w[idx] |= rng.integers(1, 1 << 16, size=1000, dtype=np.uint32); M[k] = torch.from_numpy(w.view(np.float32).reshape(U[k].shape)); n_el += 1000
    r = run(M, tag[:3]); res[tag] = short(r) | {"marked_tensors": len(sel), "elements_with_nonzero_low16 (Prop 22.1, size-0 test)": n_el}
# E5: codebook grid (16 values per tensor); off-grid values only where the operation does not look
Q = dict(T); grids = {}
for k in large:
    x = T[k].float().numpy(); r_ = rms(x); step = r_ / 3
    q = (np.clip(np.round(x / step), -8, 7) * step).astype(np.float32); Q[k] = torch.from_numpy(q).to(torch.bfloat16); grids[k] = np.unique(w16_of(Q[k]))
r0 = run(Q, "q0"); res["E5_control_codebook_clean"] = short(r0)
M = dict(Q); off = 0
for k in large:
    w = w16_of(Q[k]).copy().ravel(); pos = np.flatnonzero(np.arange(w.size) % (1 << 19) >= 65536)   # 1 MiB chunk = 2^19 words; first 65536 are sampled
    idx = rng.choice(pos, min(2000, pos.size), replace=False) if pos.size else pos
    w[idx] ^= 1; M[k] = from_w16(w.reshape(Q[k].shape), DT); off += int(np.sum(~np.isin(w, grids[k])))
r = run(M, "e5"); res["E5_offgrid_outside_sampled_window"] = short(r) | {"off_grid_elements (Prop 22.1, size-0 test)": off,
    "tensors_still_labelled_deterministic": sum(r["by_tensor"].get(k) == "deterministic" for k in large), "tensors_that_could_carry_it": sum(T[k].numel() > 65536 for k in large)}
# E6: gauge anomaly (Prop 22.7): SwiGLU neuron rescaling, log-factor spread 0.5, re-stored as BF16
def gauge_std(t):
    out = []
    for L in range(30):
        up = t[f"model.layers.{L}.mlp.up_proj.weight"].float(); dn = t[f"model.layers.{L}.mlp.down_proj.weight"].float()
        out.append(float((up.norm(dim=1).log() - dn.norm(dim=0).log()).std()))
    return out
M = dict(T); g = torch.Generator().manual_seed(1)
for L in range(30):
    c = torch.exp(0.5 * torch.randn(1536, generator=g))
    M[f"model.layers.{L}.mlp.up_proj.weight"] = (T[f"model.layers.{L}.mlp.up_proj.weight"].float() * c[:, None]).to(torch.bfloat16)
    M[f"model.layers.{L}.mlp.down_proj.weight"] = (T[f"model.layers.{L}.mlp.down_proj.weight"].float() / c[None, :]).to(torch.bfloat16)
torch.save({k: M[k] for k in M if "up_proj" in k or "down_proj" in k}, f"{OUT}/gauge_marked.pt")
s0, s1 = gauge_std(T), gauge_std(M)
res["E6_swiglu_gauge_rescaling"] = short(run(M, "e6")) | {"reference_detector": "within-layer std of log|up_j| - log|down_j| (Prop 22.7)",
    "clean_std_median": float(np.median(s0)), "clean_std_max": max(s0), "marked_std_median": float(np.median(s1)), "marked_std_min": min(s1),
    "variance_ratio_median": float(np.median(np.array(s1) ** 2 / np.array(s0) ** 2)), "sqrt(2/d_ff)": math.sqrt(2 / 1536)}
json.dump(res, open(f"{ROOT}/out/exp4.json", "w"), indent=1)
# E7: sign of zero on Qwen (clean file: 1677 '+0', no '-0')
T = load_words("qwen"); res["E7_control_qwen_clean"] = short(run(T, "qc"))
M = dict(T); bits = plain_bits(4096); i = 0; cap = 0
for k in sorted(T):
    if T[k].dtype != torch.bfloat16: continue
    w = w16_of(T[k]).copy(); z = np.flatnonzero(w.ravel() == 0)
    if z.size:
        w.ravel()[z] = (bits[(i + np.arange(z.size)) % bits.size] << 15).astype(np.uint16); i += z.size; cap += z.size; M[k] = from_w16(w, DT)
neg = sum(int((w16_of(v) == 0x8000).sum()) for v in M.values() if v.dtype == torch.bfloat16)
r = run(M, "e7"); res["E7_sign_of_zero_qwen"] = short(r) | {"capacity_bits": cap, "negative_zeros_written (clean file has 0; Prop 22.1)": neg,
    "identical_to_clean_output": short(r) == res["E7_control_qwen_clean"]}
json.dump(res, open(f"{ROOT}/out/exp4.json", "w"), indent=1)
for k, v in res.items(): print(k, json.dumps(v))
```

</details>

<details><summary><code>exp4_gauge_function.py</code></summary>

```python
"""E6 function check: logits of SmolLM2-135M before/after the SwiGLU rescaling mark (both stored as BF16, run in float32)."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
p = "models/SmolLM2-135M"; tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M", revision="93efa2f097d58c2a74874c7e644dbc9b0cee75a2")
m = AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.float32).eval()
ids = tok("The theory of blind watermark detection says that a single checkpoint exposes five classes of statistics.", return_tensors="pt").input_ids
with torch.no_grad(): a = m(ids).logits
sd = m.state_dict(); mk = torch.load("out/evade/gauge_marked.pt")
for k, v in mk.items(): sd[k].copy_(v.float())
with torch.no_grad(): b = m(ids).logits
print("max |logit diff| %.4f, logit scale (max abs) %.1f, argmax agreement %.3f" % ((a - b).abs().max(), a.abs().max(), (a.argmax(-1) == b.argmax(-1)).float().mean()))
```

</details>


All on smol unless stated; 211 large tensors. Identical output at `1040466` and `02bb125`.

| Mark | File-22 route | Reference detector on the marked file | `theory_channels` output |
|---|---|---|---|
| Control: clean | | | insufficient-evidence, 211 uniform |
| Control: plaintext ASCII in LSB of 20 tensors | 22.2 | | **watermark-evidence**, 20 structured |
| E1: plaintext ASCII in bit plane 1 of all tensors | 22.2 | plane-1 bias \|z\| min 60, median 105 (clean max 15) | insufficient-evidence, 211 uniform, score 3.48, **identical to clean** |
| E2: ciphertext bytes each followed by their complement, in the LSB of all tensors | 22.2 | LSB autocorrelation at lag 8: z from −165 to −288 (clean max \|z\| 3.2) | insufficient-evidence, 209 uniform, 2 structured |
| E3: plaintext in LSB of all 211 tensors | 22.2 | LSB \|z\| ≥ 60 | insufficient-evidence (211 structured, read as a pipeline property) |
| E3b: plaintext in LSB of 3 tensors | 22.2 | LSB \|z\| ≥ 171 | insufficient-evidence (3 structured, at the minimum-count rule) |
| E4: file upcast to F32, payload in the low 16 bits of 1000 elements in 3 tensors | 22.1, size 0 | 3000 elements with non-zero low bits | insufficient-evidence (3 structured) |
| E4b: same in all tensors | 22.1, size 0 | 211 000 elements | insufficient-evidence (211 structured) |
| E5: 16-value codebook per tensor, 2000 off-grid values per tensor placed outside the sampled window | 22.1, size 0 | 422 000 off-grid values | insufficient-evidence, 211 deterministic, **labels identical to the clean codebook file** |
| E6: SwiGLU neuron rescaling, log-factor spread 0.5, all 30 layers | 22.7 | std of log\|up_j\| − log\|down_j\|: 0.046 clean (max 0.13) → 1.00 marked (min 0.96); variance ratio 472 against a threshold of √(2/1536) = 0.036 | insufficient-evidence, 211 uniform |
| E7 (qwen): payload in the sign of the 1677 exact zeros | 22.1 | 684 negative zeros where the clean file has none | **identical to the clean qwen output** |

E6 function check: logits before and after differ by at most 0.81 on a scale of 31.6 with 100% argmax agreement on one 20-token prompt; the difference comes from re-storing the rescaled weights as BF16.

**Verdict.** No theorem is contradicted; these are gaps between file 22 and its implementation.
- E1, E2, E5, E6, E7 leave no trace in the operation's output at any level. Fixes: score all planes and more lags; check every word against the codebook; add the gauge statistic; count signed zeros.
- E3, E3b, E4, E4b are labelled per tensor but the file verdict does not move, because the verdict requires a minority larger than 3. E4 in particular is a size-0 detection under 22.1 (a clean upcast cannot have a non-zero low bit) and should not need a count.

## 6. Unfinished or weak parts

- Design/hold-out separation is by nominal thresholds and by pythia, not by a formal pre-registered split (see "Rules").
- D7's false-positive rate on pythia is 4/24; I report it as failing there.
- The pooled statistic in section 4 has no false-positive estimate (one clean file per model).
- The mechanism for the embedder-B detection is an inference from per-binade measurements, not a proof.
- Section 3 covers delocalized spikes on matrices ≤ 5M elements only; embeddings and sparse spikes were not tested.
- An early cross-layer subspace probe (`explore6.py`) was replaced by f3 in section 3 and is not reported.
