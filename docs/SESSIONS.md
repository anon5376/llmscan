# Session ledger

The coordinator records every child session here: team, objective, branch, status and what was
verified before its work was merged.

| Team | Session | Branch | Status | Verified by coordinator |
|---|---|---|---|---|
| K formats and writers | 4d330863c66a441da6a3ca0b9e157b48 | `toolkit/io` | merged | merged; full suite 605 tests OK, 17 skipped |
| Reversible patches and history | c00b6d4e47314233b6251005624c199b | `toolkit/patch` | merged | merged cleanly; full suite 464 tests OK, 13 skipped |
| G1 modification and ablation | 7229eb35cb964d6cb0d3f0093885db0f | `toolkit/modify` | merged | merged; full suite 605 tests OK, 17 skipped |
| G2 merge, prune, compress | b7aaca04f7ec4c82aad632ac47816f85 | `toolkit/merge` | merged | merged; full suite 775 tests OK after one coordinator fix (order_test suffix) |
| H Neuron Lab and steering | 78afd46a4951472190537ca98dfceae6 | `toolkit/lab` | merged | merged; full suite 538 tests OK, 13 skipped; lab.trace rerun on SmolLM2-135M |
| J evaluation | a2de0d30fa544d0fa0ae79b590798f97 | `toolkit/eval` | merged | merged; full suite 775 tests OK after one coordinator fix (order_test suffix) |
| I integrity and forensics | 66686a1246a1416d9b9ea774ef07cd7b | `toolkit/integrity` | merged | merged with PR #63 content; full suite 843 tests OK, 18 skipped; integrity.scan rerun on SmolLM2-135M; benign alert rate 2/46 is not held out |
| B literature and baselines | 742487aefdb54d32b0af3a457d7a75a0 | `toolkit/watermark-schemes` | merged | merged; full suite 851 tests OK, 18 skipped; uchida embed/verify rerun on SmolLM2-135M (marked p=9e-78, clean 0.88, wrong key 0.38); robustness numbers are single runs |
| F theoretical limits | 209b34783bee4acaa36a0ee54f1274bf | `toolkit/wmtheory` | merged | merged; full suite 642 tests OK, 17 skipped; blind round 1 scored (file 40) |
| E sealed fixtures | 6f839be2419347c9aa0d2f20deb7c169 | `toolkit/team-e-sealed-eval` (public protocol only) | blind round 1 scored | public scores in docs/research/40-blind-round-1.md; sealed scores and labels stay outside the repo |
| D1 blind detection, statistical | e480df773f614d7e9d8d34f1b10d0d2d | `toolkit/blind-stat` | merged | merged; full suite 660 tests OK, 17 skipped; blind round 1 scored (file 40) |
| D2 blind detection, functional | abef2df55fb34b67be293a497cb6dc8e | `toolkit/blind-func` | merged | merged; full suite 642 tests OK, 17 skipped; blind round 1 scored (file 40) |
| D3 blind removal | 7e51a362eb8b486793f154dec8213b80 | `toolkit/blind-removal` | merged | merged; full suite 708 tests OK, 17 skipped; blind round 1 scored (file 40) |
| C metadata and multi-copy forensics | 65ce6ca1d13f4d4aa4277a4158c65e8a | `toolkit/wmorig` | merged | merged; full suite 708 tests OK, 17 skipped; blind round 1 scored (file 40) |
| M CLI, job runner and API | 1dab6ddc819d447c953987e558f2f1b3 | `toolkit/cli` | merged | merged; full suite 538 tests OK, 13 skipped; lab.trace rerun on SmolLM2-135M |
| N desktop app | 52a0c87ddb0349669711e71acfb1e548 | `toolkit/app` | merged | merged cleanly; full suite 464 tests OK, 13 skipped |
| Blind round runner | ea6d9154953a457cb1d4cd8598ffeaac | `toolkit/blind-round` | merged | frozen at 2622bf8 on afea3d5; 28 test checkpoints run twice; full suite 862 tests OK, 18 skipped |
| R independent code review | cf6bcd89270b449990e69ff4e4557b34 | `toolkit/review` | merged (rounds 1-3) | 115 ops run on SmolLM2-135M; undo withheld for removal and embed ops; sanitizer seed withheld; full suite 886 tests OK, 18 skipped |
| S independent scientific review | 8aacf32e0bf74ada9f18884cae5da9fe | `toolkit/scireview` | merged | docs/research/90-scientific-review.md; corrections to files 21-23, 25, 31-35, 42, 50; full suite 862 tests OK, 18 skipped |
| Packaging, Linux | fa7348cb1eae483c99f8c44780b40d06 | `toolkit/package-linux` | merged | Core, full (CPU Torch) and browser-only builds as AppImage and .deb, x86_64, glibc 2.35+; verified on Ubuntu 22.04, .deb also in Debian 12 and Ubuntu 24.04 containers; unsigned |
| Packaging, macOS | 533f368d6b6e44ea987e8df646c6a271 | `toolkit/package-macos` | merged | Lite and full (Torch) PyInstaller builds as ad-hoc signed .app in .dmg, arm64 only; verified on macOS 26 only; not notarized |
| Packaging, Windows | 77c0af2cdf9a4439b1332102ec332b4a | `toolkit/package-windows` | merged | Core and full (CPU Torch) PyInstaller builds, portable zip, unsigned, no installer; verified on Windows Server 2022 only; 894 tests pass after merge |

