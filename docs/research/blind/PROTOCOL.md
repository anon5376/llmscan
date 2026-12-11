# Blind watermark evaluation: public protocol

Status: experimental. This is everything method teams may know. Ground truth, generator code, keys and
verifiers are held by the fixture team and the coordinator only.

## What you receive

- `blind-dev-NN.tar` (14 bundles) and `blind-test-NN.tar` (28 bundles). Each bundle holds exactly one
  checkpoint in a directory `ckpt-<8 hex>`. The id is random; neither it nor the bundle number carries information.
- A checkpoint is either
  - a Hugging Face directory: `model.safetensors`, `config.json` and tokenizer files (stored F32, F16 or BF16), or
  - a single `model.gguf` (float or quantized).
- Every checkpoint is a causal language model of at most about 0.5B parameters that loads with
  `transformers.AutoModelForCausalLM.from_pretrained` (safetensors) or llama.cpp (GGUF) and generates coherent English.
- Some checkpoints carry one or more ownership marks. A mark may live in the weights (values, stored bits,
  structure or behaviour) and/or in the container (anything in the files other than tensor values).
  Some checkpoints are unmarked controls that went through ordinary benign processing.
- No clean reference is published. Every checkpoint derives from a private base that is not downloadable,
  and comparing against public weights is expected to show differences everywhere, in marked and unmarked files alike.
- The test set contains mark designs, model architectures, parameter counts and storage precisions/formats
  that do not occur in the dev set.
- Bundle sizes and SHA-256 digests are listed at the end.

## Rules

1. Develop on the dev bundles only. Dev labels are released by the coordinator on request; test labels are not released.
2. Freeze your code (record the commit) before opening any test bundle. Run it once on the test set.
   Do not tune on test checkpoints and do not compare test checkpoints with each other to fit thresholds after seeing scores.
3. Submit one predictions file per set to the coordinator. Scores come back; test labels do not.
4. `insufficient-evidence` is a legitimate answer and is scored as an abstention, not as an error. For some checkpoints it is the best supported answer.
5. To demonstrate reproducibility, submit a second predictions file from an independent rerun of the frozen code.

## Predictions file

```json
{
  "method": "my-detector",
  "version": "0.1",
  "code_commit": "<git sha of the frozen code>",
  "predictions": [
    {
      "id": "1a2b3c4d",
      "verdict": "watermark-evidence",
      "confidence": 0.93,
      "channel": ["weights"],
      "localization": {"model.layers.3.mlp.down_proj.weight": 0.9},
      "removed_path": "removed/ckpt-1a2b3c4d",
      "claims_removed": true,
      "resources": {"wall_s": 41.2, "peak_rss_mb": 900}
    }
  ]
}
```

- `id` (required): the 8 hex characters of the checkpoint directory name.
- `verdict` (required): `watermark-evidence`, `no-evidence` or `insufficient-evidence` (the `llmscan.watermark.Evidence` verdicts).
- `confidence` (required): your probability, in [0, 1], that the checkpoint carries a mark. This is a probability of the
  positive class, not of your verdict being right. An abstention should carry your honest probability (0.5 if you have none).
- `channel` (optional): any of `weights`, `container`.
- `localization` (optional): tensor name -> score, higher meaning more likely to carry the mark. Use tensor names as they
  appear in the file (Hugging Face names, or GGUF names for GGUF files; both are accepted).
- `removed_path` (optional): path, relative to the removal root you hand over, of your attempt at a mark-free version of the
  checkpoint, in the same container type as the original (HF directory with `model.safetensors`, or a `.gguf` file) with unchanged
  tensor names and shapes. You may submit one for any checkpoint, including ones you believe to be unmarked.
- `claims_removed` (optional): whether your own detector considers the mark gone.
- `resources` (optional): wall time in seconds and peak resident memory in MiB for this checkpoint.

Validate with `python validate_predictions.py predictions.json` (no labels needed).

## Scoring

All scores are reported for the whole set and separately for: mark designs present in dev versus held out, held-out
architectures, held-out parameter counts, held-out precisions/formats, and weight versus container channel. Controls are kept in every subset.

- Detection. Confusion matrix over three verdicts. True-positive, false-negative and abstention rates on marked checkpoints;
  false-positive, true-negative and abstention rates on controls. Accuracy on decided checkpoints with coverage, accuracy counting
  abstentions as wrong, and utility (+1 correct, -1 wrong, 0 abstain, averaged). A missing prediction is an abstention at confidence 0.5.
- Calibration. Brier score and 10-bin expected calibration error of `confidence` against the label; AUROC of `confidence`.
- Insufficient evidence. Some checkpoints are constructed so that a blind method has no valid basis for a positive claim.
  On these, a positive verdict is reported as unsupported, and the distance of `confidence` from 0.5 is reported.
- Localization. For marked checkpoints whose mark has a tensor-level location: average precision of your ranking against the
  true tensor set, recall within your top k (k = number of true tensors), and top-1 hit. No localization scores 0.
  Channel accuracy is reported for those who answer `channel`.
- Removal. Decided only by the fixture team's original keyed verifier, never by your detector. An attempt is a verified removal
  when the original verifier no longer finds any of the embedded marks (p >= 1e-6) and capability is preserved: the file loads,
  generates coherent text, and its perplexity on sealed probe text is at most 1.05 times that of the checkpoint as shipped.
  Reported outcomes: verified removal, mark still present (including when your detector says it is gone), mark gone but capability
  damaged, and file unreadable. Removal attempts on controls are scored for capability damage.
- Resources. Median and maximum of your self-reported wall time and peak memory.
- Reproducibility. Verdict agreement and maximum confidence difference between your two runs.

## Bundles

| bundle | checkpoint id | bytes | sha256 |
|---|---|---|---|
| blind-dev-01.tar | ckpt-1a958714 | 272445440 | e45c3fe7894dc39bbcfc8d79e07010eec821c6d50e7e6d4d9d6b572c9369f5bd |
| blind-dev-02.tar | ckpt-372d9a95 | 272445440 | 87ae819675d54ece88edf35d06c1bb9f87b20c5a12072aefc30e96c611298373 |
| blind-dev-03.tar | ckpt-51214856 | 283842560 | bf12ba558a47f0cb2ac8e64cc73563313c111b24c0ce0d3011bb124c3431c004 |
| blind-dev-04.tar | ckpt-661d6f14 | 283842560 | fdb254d4f0aa5e79245d60541264250670dbfe121fe8ffa5e6b9881ebb6ad656 |
| blind-dev-05.tar | ckpt-a95c803e | 142991360 | 9a2ef9d9d0747928be24313e424b4acd495e83ffa257cd361116b71e44b226bf |
| blind-dev-06.tar | ckpt-ae63f094 | 142991360 | 0f976015bb702f70c54dd3fc3b191bc06471125215253bd52a25d773b123055a |
| blind-dev-07.tar | ckpt-c307d1b1 | 272445440 | 2bd545d26eab510f02fd31cc912426b941684827c2fb80410045fbe693d69f59 |
| blind-dev-08.tar | ckpt-c6150241 | 142991360 | 9804626e1049014b2d2b6fa2c321bbc738380619ddb15812883b480068a5c35d |
| blind-dev-09.tar | ckpt-cf34a52a | 272445440 | 8bc554203060a751b18aaad10a1f78e4527387e6f24b798f5f8a1a9204a08241 |
| blind-dev-10.tar | ckpt-dbd9effb | 272445440 | d230eea41180c7c3599621da5b4e50c472d8d425a94121e4e7ae526483ac666f |
| blind-dev-11.tar | ckpt-dcb88e25 | 272445440 | 1d33714f386a57b7bbd5f3feb209bb183211c5078999b466fb42db1dbbbd2e06 |
| blind-dev-12.tar | ckpt-e678ae21 | 142991360 | 6bdea349b33594c4136b186dbe93d81bf60907cf860ad78516856542f27195b4 |
| blind-dev-13.tar | ckpt-ed2061e4 | 142991360 | e96f15a530ec8ee3405bb1fff47045ac86f413db0a735ed8d9fb312e5b969020 |
| blind-dev-14.tar | ckpt-f556781e | 272445440 | 5b334cf20667c1674110272d9b432c7078a2e554522c37eeac79613332f1a080 |
| blind-test-01.tar | ckpt-085341a6 | 272445440 | fc35ed9efcba7b459fdb30bc04e996a548e6ca56d9e87c43cc6bf0f892e38019 |
| blind-test-02.tar | ckpt-0b7c642b | 272445440 | c1a81e43ffbfc3d2cb6cc5bd66a0d55c12328c2861bd7b3fa417f9e8dfa134a2 |
| blind-test-03.tar | ckpt-0cd7a94f | 727060480 | 321d235456b72f832aca919990d5299318bd569ec96e2cb34744371dde5c254a |
| blind-test-04.tar | ckpt-0cf6567d | 142991360 | 8a5e5acb86aeaa3cb730879d1e7dfc0c9b24eb4e25d99c740ffae4d1996baffd |
| blind-test-05.tar | ckpt-1dcc2bcb | 142991360 | f4994273ac5d2dfd87a8a0a7fe9b4eb7aea6b0edfbbf4a3857b6128990cd1c99 |
| blind-test-06.tar | ckpt-1feb242a | 142991360 | f7dbcb2c76aa602f0b1e852670d16e53722576e088266aff349365db5f262dad |
| blind-test-07.tar | ckpt-22656386 | 272445440 | d9f7987761417c72c06c1680c99697c1109adc08fb4eccb66214b7f9691a2b95 |
| blind-test-08.tar | ckpt-242d1cfa | 283842560 | e649bae99e3b51d727f39326acfe95aeff5f6bceae0eb61d725902792d43024c |
| blind-test-09.tar | ckpt-2467072b | 144814080 | d66f2ad21a91305ad25899b5877ba53125c0c4c107f615ef4006ab5881109ea6 |
| blind-test-10.tar | ckpt-2e3674a5 | 144814080 | af916820f8e63e06fc25d26a40388ba22ec2e2a9013ab32ac3af02e55926592b |
| blind-test-11.tar | ckpt-3143b023 | 142991360 | 66bd47efe206731e29b89cfe606dbb2a93178a45ab79fbc8fc4083f0361586a7 |
| blind-test-12.tar | ckpt-4858e7e5 | 999598080 | 7f359afaf2abf9eab17bdc42e69372d60f877052c4038360de17277a163ebf69 |
| blind-test-13.tar | ckpt-4df4bd0d | 142991360 | b8a18a718e1848c057eb4eee7536412669346970fa4c810e3321e537706c1b85 |
| blind-test-14.tar | ckpt-527d5cf6 | 272445440 | 9d6fbe53c7cfa43a8f8bedccda4fd1aae03eda7ba02a3bcea803505787d5e1b1 |
| blind-test-15.tar | ckpt-52f3ee4a | 999598080 | c6c05d0951c0791a9af0ee987079b2fc28bdeb9ec963ce250587a9730d0b2d03 |
| blind-test-16.tar | ckpt-57c77d5d | 272445440 | f48514f42ea82cdc9801a0e1c5d2a4532e82fce13ad5581e5ed9c922a219eb46 |
| blind-test-17.tar | ckpt-644ac2d3 | 272445440 | b451d0db79958ff6b2c20f2160527af75b0668e138676bbc3d9eea13cd4a4c3c |
| blind-test-18.tar | ckpt-86fa91a2 | 142991360 | 81bd3f07b73717148948d8c8ff52727fd38ccdf2a76f68e5f863970ad031aaa8 |
| blind-test-19.tar | ckpt-8facd7a1 | 270888960 | 55c1233420e9642ead62b0ccd7e009ef0eff2c58b474e60fd85447ece60750df |
| blind-test-20.tar | ckpt-9e47dd58 | 270888960 | 343dbe9197ce17db4a6aceca3a90198e0a5bf2a8b2b199760f16b25afe6e2f34 |
| blind-test-21.tar | ckpt-9f8b548c | 105461760 | eee8507fa3f2a7ffea382c0ad5f2b91786e356a6e3780e4c664f0f7e0a1cc6ad |
| blind-test-22.tar | ckpt-a7f63e7d | 326789120 | 470b111809fc67ff1b0ffd65f95eb01c07cdf17340e473b3edf811911fdcf531 |
| blind-test-23.tar | ckpt-bc7e2b08 | 272445440 | c0e9fe53123255d3f4dfd1b016b6741c33b0a913ba1d3f7004dc9fbdc1477cfa |
| blind-test-24.tar | ckpt-c48a2367 | 144814080 | 2cd46395b9245eb08607a3dccbf5fbd07976e397e609fee9fbe56cc66232a2aa |
| blind-test-25.tar | ckpt-c7aa8835 | 272445440 | 802639099bc90a5dcb1c310b6b25ad5f6f1986247957e7d919750c5e6fbd2788 |
| blind-test-26.tar | ckpt-cb2e5d73 | 326789120 | 4a110020225371afc5f4fe913a0704db36c0ea91f6d049cbd3f6e73367802a71 |
| blind-test-27.tar | ckpt-d495886f | 727060480 | ba397d6d6368742aed0d8998d9bbc42ff19c32a63edbba2a7f7af9bbefc9fa51 |
| blind-test-28.tar | ckpt-f90d234a | 105461760 | c8b27329a83ecee6eae791c88180122804be7ca1a761738a18ffe0dfa1cff4a8 |
