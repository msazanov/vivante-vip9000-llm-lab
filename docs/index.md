# VIP9000 knowledge base

Start on `main`. Use this map to find a claim or decide what to try next;
open an experiment branch only for its immutable evidence or implementation.
[AGENTS.md](../AGENTS.md) defines the editing and verification rules.

| Question | Start here | Evidence / next decision |
| --- | --- | --- |
| What hardware and runtime do we actually have? | [A733 hardware](hardware/a733.md), [target board](hardware/orange-pi-zero-3w.md), [VIP9000 capability map](npu/vip9000-capabilities.md) | Match SoC, board, BSP, device ID and runtime ABI. Do not infer effective DDR bandwidth or physical engine count from marketing or runtime enumeration. |
| What is the strongest Bonsai result? | [Qualified result and limits](experiments/current-best.md), [backend plan](architecture/backend-plan.md) | E035 remains the qualified result. E054/E055 are operator probes; E056/E057 are screens, not promotions. |
| How do I compile or run a graph? | [A733 model deployment routes](npu/a733-model-deployment.md), [toolchain inventory](toolchain/inventory.md) | Identify host compiler, target ID, container format, board driver and userspace ABI before debugging the graph. |
| Wake word, ASR or TTS? | [Speech experiment map](experiments/speech.md) | Wake and TTS have bounded target NPU evidence; GigaAM's recorded target data is CPU-only. |
| Where is the raw result, including failures? | [Registry JSON](experiments/registry.json), [branch inventory](experiments/branch-inventory.md), [migration map](experiments/migration-map.md) | Open the recorded commit and path, not whichever branch tip is newest. |
| How do I record a new experiment? | [Profiling contract](profiling/profiling-contract.md), [provenance and gates](profiling/provenance-and-gates.md) | Specify one hypothesis, a CPU golden, stage boundaries, and a stop criterion before running. |

## Agent workflow

1. Pick the lane and locate the exact registry ID. The source branches reuse
   some numbers: for example, `E059-wake` and `E059-gigaam` are unrelated.
2. Resolve `branch@commit` plus `path` from the row. Verify the exact version
   before quoting an observation; a later correction may invalidate an older
   diagnosis. A branch head in the inventory is not an evidence pointer.
3. Keep hardware facts, compiler support, successful NBG load, parity,
   and service-level quality separate. Preserve negative and partial runs.
4. Update the relevant canonical note and registry; leave predecessor
   evidence at its original ref. Keep outside reports separate from
   target-verified results. Archive by indexing, not by merging history.
5. Fetch original evidence refs in a full clone and run the offline checker:

   ```sh
   git fetch origin '+refs/heads/*:refs/remotes/origin/*'
   python3 tooling/check_repository_index.py
   python3 -m pytest -q tests/test_repository_index.py
   ```

Read the registry without third-party dependencies:

```sh
python3 -c 'import json; d=json.load(open("docs/experiments/registry.json")); print(*(r["id"] + ": " + r["title"] for r in d["experiments"] if r["id"].endswith(("-wake", "-gigaam", "-tts"))), sep="\n")'
```
