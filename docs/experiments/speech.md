# Speech on A733: wake word, recognition, and synthesis

This is a navigation and decision note, not an extra benchmark registry.
Find exact evidence commits, paths, and statuses in [registry.json](registry.json).
The Bonsai objective and its qualified result are unchanged.

| Registry ID | What exists | What not to infer |
| --- | --- | --- |
| `E058-wake` | Static embedding compiled and ran on the target after a runtime correction. Compare the corrected student self-parity and streaming records rather than relying on the original diagnosis. | The initial MaxPool failure diagnosis was invalidated; a hardcoded NBG path also invalidated a recalibration comparison. The STFT frontend scanner failure is toolchain-specific. |
| `E059-wake` | Raw-waveform v2 NBG ran; task false alarms and INT8 parity failed. | Runtime success and low latency do not make this model usable. |
| `E060-wake` | Raw-waveform v6-next resident graph averaged 0.45 ms; 16-window CPU/NPU cosine mean was 0.9999. No false alarms were observed in the specified 30-minute mixed proxy at the chosen threshold. | The dense-speech stress stream still failed. A small synthetic proxy does not establish production false alarms/hour; postprocessing and service time are separate. |
| `E058-gigaam` | Host GigaAM CTC screen and Acuity import failures. Freezing tested dynamic-quant shapes did not fix the importer. | ONNX validity and importer acceptance differ. No NPU execution was shown. |
| `E059-gigaam` | Target CPU-only GigaAM CTC INT8, two A76 threads: RTF 0.12-0.19 on recorded clips; mean normalized WER 0.0154 on five Russian FLEURS clips. | No English or large-corpus quality claim, no NPU result, and no confirmed cause for the recorded reboot. |
| `E060-gigaam` | Three surviving v3 INT8 aarch64 CPU runs; the comparison was interrupted by stability incidents. | No stable v3 ranking or justification to repeat stress tests on a live appliance. |
| `E061-tts` | Supertonic 3 CPU frontend with resident VIP9000 estimator and vocoder: 0.658-0.659 s wall time and CPU/NPU waveform cosine 0.9970-0.9979 over two recorded utterances at eight steps. | Bounded hybrid TTS evidence. No general listening-quality claim or full-NPU/LLM inference claim. |

## Before another experiment

- **Wake word:** use the v6-next candidate in a staged A/B only after
  confirming the board is available. Keep the second-stage verifier. Check
  dense speech as well as quiet background; record recall, missed clips,
  exposure duration, and false alarms by condition.
- **ASR:** start with the known CPU provider baseline. To investigate NPU
  execution, first import a minimal static FP32 subgraph with a CPU golden.
  Record whether the failure is import, quantization, export, prepare, run,
  or quality. Do not resume interrupted stress runs without a stable test target.
- **TTS:** start with the [deployment workflow](../npu/a733-model-deployment.md)
  and use `E061-tts` for exact graph and quantization changes. Validate
  per-step parity across real trajectories and measure synthesis wall time,
  including CPU stages and transfers.
