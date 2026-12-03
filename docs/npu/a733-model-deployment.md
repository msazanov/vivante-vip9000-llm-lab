# A733 model deployment: ACUITY, VIPLite, and TIM-VX

Use this note to pick a compilation/runtime path and build a reproducible
smoke test. It supplements the lab's [target capability map](vip9000-capabilities.md);
an external result is not evidence from our Orange Pi Zero 3W.

| Layer | Role | What to verify |
| --- | --- | --- |
| Board driver and userspace | The driver exposes the device; compatible board-side libraries and headers expose the runtime. | Board/BSP/kernel, device node, product ID, runtime build/ABI, and permissions. A device node alone is not evidence of model execution. |
| ACUITY / Allwinner Model Zoo | Host-side import, calibration/quantization, and target-specific offline export. A precompiled network binary is commonly delivered as `.nb` (NBG). | Container image/version, full source graph hash, opset, explicit tensor order and shapes, dataset/procedure, compiler target, artifact hash and format. |
| VIPLite | Board-side API for loading/preparing/running a compatible precompiled NBG. It is not an ONNX importer. | Input/output count, order, shape, dtype, scale and zero point; load, prepare, repeated run, cache synchronization, parity and close. |
| OpenVX / TIM-VX | Separate graph paths; Radxa documents an OpenVX C-graph route and TIM-VX integrations separately from offline NBG loading. TIM-VX is a graph API, not a generic ONNX loader. | Exact runtime/backend and operator support. Do not assume an ONNX Runtime execution provider is available because TIM-VX exists. |

See Radxa's [ACUITY architecture](https://docs.radxa.com/en/cubie/a7s/app-dev/npu-dev/cubie-acuity-sdk),
[host environment](https://docs.radxa.com/en/cubie/a7s/app-dev/npu-dev/cubie-acuity-env),
[workflow](https://docs.radxa.com/en/cubie/a7s/app-dev/npu-dev/cubie-acuity-usage),
[NBG inspection tool](https://docs.radxa.com/en/cubie/a7s/app-dev/npu-dev/cubie-nbinfo),
[Allwinner Model Zoo downloads](https://docs.radxa.com/en/cubie/a7z/app-dev/npu-dev/model-zoo/model-zoo-download),
and [VeriSilicon TIM-VX](https://github.com/VeriSilicon/TIM-VX).
Chip family and filename extension alone do not establish NBG compatibility.

## External report: Orange Pi 4 Pro

In the [Habr article](https://habr.com/ru/articles/1113644/) the author reports
running a YOLO11 example on Orange Pi 4 Pro with Ubuntu 22.04.5 and
Linux 6.6.98-sun60iw2. On an x86-64 host the author used ACUITY Docker v2.0.10.2
and the Allwinner Model Zoo flow: static batch-1 640 x 640 ONNX (opset 11),
import, UINT8 calibration, target `a733` export, and VIPLite runtime loading.
The model's detection decode and NMS run on CPU. The
[comments](https://habr.com/ru/articles/1113644/comments/) add no independent
compatibility or benchmark evidence.

This is a useful **external reproduction candidate**, not a verified run
on the lab's board, an opset ceiling, or evidence about LLM decode. The
third-party [cubie-npu wrapper](https://pypi.org/project/cubie-npu/) documents
a different tested environment (Cubie A7A, Debian 11, kernel 5.15.147-a733);
its required userspace libraries and API must match the actual target.
It is not a new lab dependency.

## Reproduction checklist for the lab target

1. Capture read-only target identity and match the known runtime/driver in
   the [capability map](vip9000-capabilities.md).
2. Choose a small, redistributable fixed-shape FP32 ONNX graph and save a CPU
   golden before quantization. Pin the working toolchain rather than treating
   one model's opset as a hardware limit.
3. Import and export an exact target NBG. Inspect tensor metadata with the
   SDK tool or runtime; check channel order (for images, RGB/BGR), layout,
   normalization, scale and zero point.
4. Run a known small target input, then repeated resident runs. Compare the
   float CPU reference, the quantized path and final task output separately.
   Include CPU preprocessing, postprocessing, copies and synchronization in
   end-to-end latency. Compiler success and a successful prepare are not parity.
5. Record first failure phase and exact versions, shapes and commands. Keep the
   run unqualified until target evidence meets the
   [profiling and promotion gates](../profiling/provenance-and-gates.md).
