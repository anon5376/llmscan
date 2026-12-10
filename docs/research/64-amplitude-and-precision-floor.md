# 64. How small can a weight-space fingerprint be in a bf16 checkpoint?

Status: Preliminary (one author session, one model, one seed per point).
Pre-registration: H10 in [60](60-preregistration-team-c.md) (tested in a different form, see
Deviations). Code: `src/llmscan/watermark/collusion/designs.py`, `capability.py`,
`experiments.py`.

## Question

A detection team needs to know how faint a realistic adversary's mark can be. For the additive
spread-spectrum fixture in this repository, what amplitude still traces a user, what does it
cost in capability, and what does the storage precision do to it?

## Background

- **Established**: additive spread-spectrum marks with a keyed carrier and a correlation reader
  go back to Cox, Kilian, Leighton and Shamoon, "Secure spread spectrum watermarking for
  multimedia", IEEE TIP 1997. Uchida et al., "Embedding watermarks into deep neural networks",
  ICMR 2017, apply a keyed linear projection to network weights. The fixture here is the
  non-blind (owner holds the original) additive form; it is not a new scheme.
- **Established**: bfloat16 has an 8-bit significand (7 stored bits), so adjacent values differ
  by 2^-7 of the value's power-of-two bin, 0.4% to 0.8% relative.

## Fixture

`watermark.collusion.embed` writes `W + delta * std(W) * carrier * (2 * bit - 1)` for every 2-D
floating tensor, where each weight is assigned by a keyed hash to one of `length` code positions
and `carrier` is +/-1 (`dense`), a standard normal draw (`gaussian`), or +/-1 on a keyed subset
(`sparse`). `watermark.collusion.trace` knows the original and the key, estimates each position's
symbol by correlation, and scores every user with the symmetric Tardos score (file 63).

## Commands

Model `HuggingFaceTB/SmolLM2-135M` revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, bf16.
CPU only, torch 2.15.0+cpu, transformers 5.27.0. For each delta:

    python -m llmscan.watermark.collusion.experiments $S work --delta $DELTA --colluders 1

(first output line; code length 4096, 1000 users, Tardos code, dense design, seed 0, user 850.)
Capability is `watermark.collusion.capability`: mean next-token loss over 12 fixed passages
(722 tokens), KL divergence from the original model's predictions, and top-1 agreement.
Original model loss: 1.47888 nats per token.

## Results

| delta (x tensor std) | mark strength, mean abs(2y-1) | top score / accusation threshold | loss change (nats) | KL from original | top-1 agreement |
|---|---|---|---|---|---|
| 0.0005 | 0.2005 | 9.66 | +0.0006 | 0.00013 | 0.9986 |
| 0.001 | 0.3849 | 9.66 | +0.0015 | 0.00050 | 0.9945 |
| 0.002 | 0.677 | 9.66 | +0.0027 | 0.0021 | 0.9917 |
| 0.005 | 0.9802 | 9.66 | +0.0122 | 0.0119 | 0.9778 |
| 0.01 (seed-0 user 844) | 1.0 | 9.57 | +0.0471 | 0.0396 | 0.9557 |
| 0.02 | 1.0 | 9.66 | +0.1178 | 0.1193 | 0.9183 |

The unmarked original traced with the same key gives strength 0.0 and no accusation.

- **Preliminary**: the precision floor does not protect against a faint mark. At delta = 0.0005
  the requested step is below half a bf16 unit for most weights, so those weights are written
  back unchanged; the measured strength 0.20 is consistent with only the small-magnitude
  weights moving. The user is still traced with the same margin (9.66 times the threshold),
  because each code position is spread over about 32,800 weights and the reader only needs the
  sign of the correlation.
- **Preliminary**: at delta = 0.0005 the capability cost is at the noise level of this
  measurement (+0.0006 nats, 99.86% top-1 agreement). A detection method that relies on a
  capability drop will not see this mark.
- **Preliminary**: cost grows faster than linearly in delta over this range (x40 in delta, about
  x190 in loss change).
- **Speculation**: with roughly 1e8 markable weights and a reader that knows the original, the
  amplitude could be lowered further by marking only a keyed fraction of small weights by one
  unit each. Not tested.

## Deviations from the pre-registration

H10 predicted perplexity changes for flipping a fraction rho of weights by exactly one unit in
the last place. The run instead swept a relative amplitude and let rounding decide which weights
move. The qualitative prediction (a mark confined to a small fraction of weights has no
measurable capability cost) is supported at one point; the specific 1% thresholds were not
tested. No f32 checkpoint was run.

## Limitations

- One model, one key, one user per row; no confidence intervals. The capability set is small
  and is a regression check, not a benchmark.
- The reader is non-blind. A blind reader (no original) faces the full weight variance and needs
  far more weights per bit; not measured.
- Robustness of these marks to fine-tuning, quantization to GGUF, pruning or unit relabelling
  (file 62) was not measured. Relabelling alone breaks the keyed weight-to-position map unless
  the owner re-aligns first.
- Only these three carrier shapes exist in this repository. Marks trained into the model
  (behavioural or loss-regularised) are out of this file's scope.
