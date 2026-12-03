# Remote branch inventory

This is a point-in-time snapshot of the 17 remote heads on 2026-12-03,
before the knowledge-base change. [JSON snapshot](branch-inventory.json)
is the machine-readable copy. A branch head is not necessarily the evidence
commit for an experiment; use the [registry](registry.json) for evidence.
The original 2026-08-14 snapshot is preserved in
[Git history](https://github.com/msazanov/vivante-vip9000-llm-lab/blob/c5c98ecb7e616d3c6a19286d0b15ce35d9695865/docs/experiments/branch-inventory.json).

| Branch | Captured head | Role |
| --- | --- | --- |
| `codex/e022-fused-q1` | [`d5ac6d0a4570`](https://github.com/msazanov/vivante-vip9000-llm-lab/commit/d5ac6d0a4570b0a5cab761a2f5afd046baaa67a4) | fused packed-Q1 NPU evidence |
| `codex/e023-ggml-q1-seam` | [`7a79466f7f65`](https://github.com/msazanov/vivante-vip9000-llm-lab/commit/7a79466f7f65a67d64c0624eabf60d63652960b8) | CPU seam and E035/E044/E045 experiment history |
| `codex/e047-hard-profiling` | [`203f3db5454a`](https://github.com/msazanov/vivante-vip9000-llm-lab/commit/203f3db5454ab99a4b39b2376d43a2ccfdca77f7) | common benchmark contract and E047 |
| `codex/e048-per-op-trace` | [`f5bd54eebbfc`](https://github.com/msazanov/vivante-vip9000-llm-lab/commit/f5bd54eebbfc12c7399a64fd0f64ab56fa9172f5) | per-operation and per-layer trace |
| `codex/e049-nsi-calibration` | [`c8b7e2696c8f`](https://github.com/msazanov/vivante-vip9000-llm-lab/commit/c8b7e2696c8f5df89d752dd41e55a5855354cca0) | NPU system-identity calibration |
| `codex/e049b-trace-analysis` | [`06a810c2f333`](https://github.com/msazanov/vivante-vip9000-llm-lab/commit/06a810c2f3330f51ec0a8d97de041c4fdde8a452) | E049b trace analysis |
| `codex/e049c-arm-pmu` | [`2b33f6fc0387`](https://github.com/msazanov/vivante-vip9000-llm-lab/commit/2b33f6fc03878fdd0f992d758efcecb71d3ae0d1) | E049c PMU controls and E049d-v2 marker profile |
| `codex/e054-a76-q1-multiversion` | [`9ac72e4e7486`](https://github.com/msazanov/vivante-vip9000-llm-lab/commit/9ac72e4e7486d85b427ae93d73dcb2ed5ddee8c0) | E054 bounded rejection of A76 multiversion |
| `codex/e055-q1-hot-cold` | [`55210cbc2bea`](https://github.com/msazanov/vivante-vip9000-llm-lab/commit/55210cbc2bea99482985a978308364563214f935) | Historical work line; bounded E055 microgate at snapshot, no full-matrix promotion |
| `codex/e058-wake-nbg-compile` | [`0b761754cc19`](https://github.com/msazanov/vivante-vip9000-llm-lab/commit/0b761754cc195d4d3e0928ab959efb57d9a8bee0) | Wake embedding NBG compile, runtime corrections and streaming comparison |
| `codex/e059-rawb-fullnpu` | [`aa0422c8b1f0`](https://github.com/msazanov/vivante-vip9000-llm-lab/commit/aa0422c8b1f066f443f9ad4f2d5d8cf28bdf3321) | Raw-waveform wake v2: runtime worked, quality and parity failed |
| `codex/e060-rawb-v6next` | [`f382915ce8e6`](https://github.com/msazanov/vivante-vip9000-llm-lab/commit/f382915ce8e609efc0544996ea8876bee3cd1615) | Raw-waveform wake v6: bounded proxy validation; not a deployed result |
| `codex/e061-supertonic3-npu` | [`6f8c4a3216e7`](https://github.com/msazanov/vivante-vip9000-llm-lab/commit/6f8c4a3216e7778de1baa88cf2986ef8116e1f6a) | Supertonic 3 CPU/NPU hybrid TTS and compiler lessons |
| `codex/profiling-foundation` | [`c071476773ad`](https://github.com/msazanov/vivante-vip9000-llm-lab/commit/c071476773ad0f7fc499b6a39270a98bc1e25878) | requested canonical-layer foundation anchor |
| `codex/repository-index` | [`1e9ada38e038`](https://github.com/msazanov/vivante-vip9000-llm-lab/commit/1e9ada38e03827a01f6afcf1baec5a0b29869cc0) | Historical predecessor of main; no separate evidence lane |
| `exp/gigaam-ctc-probe` | [`baca22097176`](https://github.com/msazanov/vivante-vip9000-llm-lab/commit/baca22097176966949cc3589413b399a5f5bab26) | GigaAM CTC compiler probe, target CPU baseline and partial v3 run |
| `main` | [`c5c98ecb7e61`](https://github.com/msazanov/vivante-vip9000-llm-lab/commit/c5c98ecb7e616d3c6a19286d0b15ce35d9695865) | Canonical index and CPU screens E056/E057 |

Do not merge, delete, or rewrite branches merely to update this index.
The same experiment number can refer to different historical tracks;
the canonical registry uses descriptive suffixes when needed.
