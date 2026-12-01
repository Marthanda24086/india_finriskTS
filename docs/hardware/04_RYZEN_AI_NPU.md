# 04 — RYZEN AI NPU (XDNA 2)

> **Headline finding: on this machine, there is no installed software path that executes a project
> model on the NPU.** The device exists, its driver is present, and Windows sees it — but the only
> execution providers available are `DmlExecutionProvider` and `CPUExecutionProvider`. Everything the
> repository labels "NPU inference" is **DirectML**, which in practice targets the integrated Radeon
> 860M (audit F14).

This document states what is verified, what is nominal, what would be required, and what to do instead.

---

## 1. What is verified about the device

| Property | Value | How verified |
|---|---|---|
| Present in Windows | "NPU Compute Accelerator Device", class `ComputeAccelerator` | `Get-PnpDevice -Class ComputeAccelerator` |
| PCI ID | `PCI\VEN_1022&DEV_17F0` | PnP instance ID |
| Driver | 32.0.203.329, provider AMD | `hardware_report.json` |
| Architecture | AMD XDNA 2 | vendor documentation for Ryzen AI 300-series |
| Host CPU | Ryzen AI 7 350 (Zen 5 / Zen 5c, 8C/16T) | verified |
| **Rated peak** | **50 TOPS — NOMINAL vendor rating, never measured here** | report only |
| Copilot+ eligible | vendor claim | report only |

## 2. What is NOT available (the operative facts)

```bash
$ .venv/Scripts/python -c "import onnxruntime as ort; print(ort.get_available_providers())"
['DmlExecutionProvider', 'CPUExecutionProvider']
```

| Requirement for real NPU execution | Status |
|---|---|
| `onnxruntime` | ✅ installed (1.24.4) — but the **DirectML** build |
| `VitisAIExecutionProvider` | ❌ **absent** |
| AMD Ryzen AI Software stack (`ryzen-ai-*.whl`, `onnxruntime-vitisai`) | ❌ **not installed** |
| A model compiled for the XDNA target (`.xmodel` / compiled graph) | ❌ none exists |
| Quantisation tooling (`onnxruntime.quantization`, `vai_q_onnx`) | ❌ not installed |

**Therefore:** statements in `reports/optimization/amd_npu_feasibility.md` such as "offloading rolling
inference to DirectML/NPU" describe an intention, not a measurement. The numbers in that file
(3.44 µs/sample, 290 668 samples/s) are real **DirectML** numbers and must be labelled as such.

---

## 3. What DirectML actually is, and why the label matters

DirectML is a Windows hardware-abstraction API. When ONNX Runtime selects `DmlExecutionProvider`, it
submits work to *a* DirectML device — chosen by the OS, in practice the **integrated Radeon 860M** on
this laptop, because it is the DirectML-capable adapter bound to the display.

So the honest chain is:

```
PyTorch → ONNX → onnxruntime DmlExecutionProvider → DirectX 12 → Radeon 860M (iGPU)
                                                                  ↳ possibly XDNA, unverified
```

Nothing guarantees the NPU received a single instruction. There is no profiler output, no
`npu-smi`-style counter, and no vendor log in the repository proving otherwise. Do not claim NPU
execution.

### 3.1 The measured DirectML result, correctly labelled

| Target | Provider | Batch time | Latency | Throughput | Val QLIKE |
|---|---|---|---|---|---|
| CPU (Zen 5) | `CPUExecutionProvider` | **0.085 ms** | 0.17 µs | 5.88 M/s | −6.2746 |
| DirectML (iGPU) | `DmlExecutionProvider` | 1.713 ms | 3.44 µs | 0.29 M/s | −6.2746 |

Two facts worth keeping:
1. **Numerically identical** (QLIKE −6.2746 both) — the ONNX graph is faithful.
2. **DirectML was 20× slower** at batch 498. Kernel-dispatch and D3D12 queue overhead dominate a
   ~5 k-parameter MLP.

That is a *finding*: for tiny models, the CPU EP wins and the correct engineering decision is to not
use the accelerator. Report it that way.

---

## 4. Why an NPU is not "a faster GPU"

| | GPU (CUDA) | NPU (XDNA) |
|---|---|---|
| Programming model | general SIMT; arbitrary kernels | fixed-function matrix engine; **compiled graphs only** |
| Training | ✅ autograd, arbitrary ops | ❌ inference only |
| Shapes | dynamic | mostly static; recompilation for new shapes |
| Ops | anything you can write | a supported subset |
| Memory | dedicated VRAM, 300+ GB/s | shares system memory |
| Wins on | throughput, large matmuls | **energy per inference**, always-on low-latency |
| Toolchain | CUDA / cuDNN / PyTorch | ONNX → vendor compiler → compiled binary |

**The sentence to remember:** a `torch.nn.Module` does not "run on the NPU". A *frozen, exported,
quantised, compiled ONNX graph* does. Moving a model there is a build-and-deploy exercise with its own
accuracy budget, not a `device="npu"` flag.

---

## 5. Would the NPU help this project at all?

Probably not, and it is worth stating why before investing a week:

| Constraint | Reality here |
|---|---|
| Model size | 30 k–124 k parameters. Trivially small. |
| Latency requirement | one prediction per day. 0.085 ms on CPU already. |
| Batch size | 498 rows once. Nothing streaming. |
| Energy | a laptop on mains; no battery-constrained deployment |
| Quantisation cost | INT8 on a log-volatility regressor risks systematic bias in the tails — the exact region a risk model cares about |

The one scenario where it would matter: **a live, always-on risk monitor** running inference every
minute on battery. That is not this project.

**Recommendation (matches the upgrade roadmap):** keep NPU work at Priority 4, do it as a documented
feasibility study with an honest negative result, and spend the time on the statistical and
modelling upgrades instead.

---

## 6. The path if you do pursue it

Follow [08_NPU_DEPLOYMENT.md](08_NPU_DEPLOYMENT.md) step by step. The gates, in order:

1. **Export** the MLP/HAR-proxy to ONNX with **static shapes** and opset ≥ 17.
2. **Parity gate**: float ONNX under the CPU EP must match PyTorch to < 1e-5 max abs difference. If
   not, stop — you cannot attribute later errors.
3. **Install the Ryzen AI stack** and confirm `VitisAIExecutionProvider` appears in
   `get_available_providers()`. If it does not, there is no NPU path on this machine — document that and
   stop.
4. **Quantise** to INT8 with a calibration set drawn from **training** data only.
5. **Parity gate 2**: compare quantised-CPU vs float-CPU outputs. Report the error distribution, not
   just the mean.
6. **Compile** for the XDNA target with the vendor tool and run.
7. **Benchmark** against CPU EP with the same batch, warm-up and repetitions; check QLIKE as well as
   latency.

Only step 3 is blocking, and it currently fails.

---

## 7. What to write in the report

Replace the current NPU section with:

> **NPU feasibility.** The host contains an AMD XDNA 2 NPU (PCI `VEN_1022&DEV_17F0`, driver
> 32.0.203.329), but at the time of measurement no NPU execution provider was installed:
> `onnxruntime.get_available_providers()` returned only `DmlExecutionProvider` and
> `CPUExecutionProvider`. The accelerator benchmark in this repository therefore measures
> **DirectML**, which dispatches to the integrated Radeon 860M. On a 5 k-parameter MLP at batch 498,
> DirectML achieved 1.713 ms versus 0.085 ms on the CPU execution provider (20× slower) with
> numerically identical outputs (QLIKE −6.2746 both). NPU execution remains **unverified**; the
> 50 TOPS figure is a vendor rating, not a measurement. This is consistent with the expectation that
> fixed-function matrix engines do not help sub-millisecond toy workloads.

That paragraph is defensible in a viva. The current text is not.

---

## 8. Verify the current state yourself

```bash
# device present?
powershell -NoProfile -Command "Get-PnpDevice -Class ComputeAccelerator | Select FriendlyName,Status"

# any NPU-capable provider?
.venv/Scripts/python -c "import onnxruntime as ort; print(ort.get_available_providers())"

# what does the project's NPU script actually select?
grep -n "Provider" scripts/benchmark_amd_npu.py

# run it and read the provider column
.venv/Scripts/python scripts/benchmark_amd_npu.py
```

---

## 9. Exercises

1. **Prove the absence.** Run the four commands in §8 and record the output verbatim in
   `docs/operations/05_TROUBLESHOOTING.md`.
2. **Identify the DirectML target.** Run `Get-CimInstance Win32_VideoController` and reason about which
   adapter DirectML would pick. Can you prove it? (Hint: try disabling the iGPU — do not actually do
   this on a laptop with a hybrid display.)
3. **Quantify the loss.** Take the ONNX MLP, quantise to INT8 dynamically, and compare variance
   predictions on validation. Plot the error against realised $RV$. Is the error larger in the tail?
4. **Cost the energy argument.** If you had a 60 W laptop and 50 TOPS, what fraction of a day's battery
   would 1 187 inferences cost? Compare with the CPU at 0.085 ms × 1 187.
5. **Rewrite the report section.** Replace the NPU paragraph in `reports/optimization/` with §7's text,
   preserving the numbers.

---

## 10. References

- AMD (2026). *Ryzen AI Software* documentation: <https://ryzenai.docs.amd.com/>
- AMD (2026). *Vitis AI Execution Provider* (ONNX Runtime docs):
  <https://onnxruntime.ai/docs/execution-providers/Vitis-AI-ExecutionProvider.html>
- ONNX Runtime (2026). *DirectML Execution Provider*:
  <https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html>
- Microsoft (2026). *Windows ML*: <https://learn.microsoft.com/windows/ai/windows-ml/>
- ONNX Runtime (2026). *Quantize ONNX models*:
  <https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html>

*Access date for all vendor pages: 4 November 2026.*

---

## 11. Next

[05_RAM_AND_VRAM_MANAGEMENT.md](05_RAM_AND_VRAM_MANAGEMENT.md) — staying inside 16 GB.
