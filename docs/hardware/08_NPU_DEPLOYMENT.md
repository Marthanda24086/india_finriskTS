# 08 — NPU DEPLOYMENT WORKFLOW

> **Read [04_RYZEN_AI_NPU.md](04_RYZEN_AI_NPU.md) first.** On this machine the NPU path is **blocked at
> step 3** because no Vitis AI execution provider is installed. This document is the complete procedure
> so that you can execute it the moment the software exists — and so that you can prove, on paper, that
> it does not yet.

---

## 0. The pipeline

```
PyTorch nn.Module
   │  ① freeze + static shapes
   ▼
ONNX graph (opset ≥ 17)
   │  ② parity gate: ONNX-CPU vs PyTorch  (< 1e-5)
   ▼
FP32 ONNX  ──────────────► ③ baseline latency/accuracy
   │  ④ quantise (INT8, training-data calibration)
   ▼
INT8 ONNX
   │  ⑤ parity gate: INT8-CPU vs FP32-CPU  (error distribution)
   ▼
Vendor compilation for XDNA
   │  ⑥ requires VitisAIExecutionProvider  ← BLOCKED HERE
   ▼
.npz/.xmodel compiled artefact
   │  ⑦ execute on NPU
   ▼
⑧ accuracy + latency comparison vs CPU/GPU
```

Every gate is mandatory. Skipping ② or ⑤ makes ⑧ meaningless.

---

## 1. Step ① — export

What exists in this project: `src/indiafints/models/mlp_onnx.py` exports a small MLP proxy and
`models/checkpoints/mlp_volatility.onnx` is the only saved artefact.

```python
import torch

class OnnxVolatilityMLP(torch.nn.Module):
    def __init__(self, n_in: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_in, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, 32),   torch.nn.ReLU(),
            torch.nn.Linear(32, 1),
        )
    def forward(self, x):              # x: (B, n_in)  float32
        return self.net(x)

model = OnnxVolatilityMLP(65).eval()
dummy = torch.randn(1, 65)
torch.onnx.export(
    model, dummy, "models/checkpoints/mlp_volatility.onnx",
    input_names=["features"], output_names=["log_rvol"],
    opset_version=17,
    dynamic_axes=None,                 # STATIC shapes — required for NPU compilation
)
```

Rules:

- **`model.eval()`** before export, or dropout/batchnorm export in training mode.
- **Static shapes.** Dynamic axes are convenient on CPU and often fatal for an NPU compiler.
- **No data-dependent control flow.** `if x.mean() > 0:` cannot be traced into a graph.
- **Keep the pre/post-processing outside the graph** (scaling, smearing) so the graph is pure arithmetic.

---

## 2. Step ② — the parity gate (non-negotiable)

```python
import numpy as np, onnxruntime as ort, torch

X = np.asarray(X_val_scaled, dtype=np.float32)          # (n, 65)
sess = ort.InferenceSession("models/checkpoints/mlp_volatility.onnx",
                            providers=["CPUExecutionProvider"])
onnx_out = sess.run(None, {"features": X})[0].ravel()

with torch.inference_mode():
    torch_out = model(torch.from_numpy(X)).numpy().ravel()

diff = np.abs(onnx_out - torch_out)
print(f"max |Δ| = {diff.max():.3e}   mean = {diff.mean():.3e}")
assert diff.max() < 1e-5, "ONNX export is not faithful — stop here"
```

If this fails, nothing downstream can be trusted: you would be comparing a quantisation error against an
export error.

---

## 3. Step ③ — FP32 baselines

Record, on the same 498 validation rows:

| Metric | CPU EP | DirectML EP | PyTorch CPU |
|---|---|---|---|
| Latency (ms, batch 498) | 0.085 | 1.713 | ~0.1 |
| Throughput (samples/s) | 5.88 M | 0.29 M | — |
| QLIKE | −6.2746 | −6.2746 | −6.2746 |

The project already has these numbers for CPU EP and DirectML. **They are the bar the NPU must beat.**

---

## 4. Step ④ — quantisation

### 4.1 Dynamic (easiest)

```python
from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic(
    model_input="models/checkpoints/mlp_volatility.onnx",
    model_output="models/checkpoints/mlp_volatility_int8.onnx",
    weight_type=QuantType.QInt8,
)
```

Weights become INT8; activations are quantised at run time. No calibration data needed. Typically 4×
smaller, 1.5–3× faster on CPU, and it usually works for MLPs.

### 4.2 Static (better for NPUs, needs calibration)

```python
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType

class VolCalibration(CalibrationDataReader):
    def __init__(self, X: np.ndarray, batch: int = 64):
        self.batches = [X[i:i+batch].astype(np.float32) for i in range(0, len(X), batch)]
        self.i = 0
    def get_next(self):
        if self.i >= len(self.batches): return None
        b = self.batches[self.i]; self.i += 1
        return {"features": b}

quantize_static(
    "models/checkpoints/mlp_volatility.onnx",
    "models/checkpoints/mlp_volatility_int8_static.onnx",
    VolCalibration(X_train_scaled),            # TRAINING data only
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QInt8,
    weight_type=QuantType.QInt8,
)
```

**Calibrate on training data, never validation or test.** Using validation to set activation ranges is
a subtle form of leakage — the ranges encode information about the evaluation distribution.

### 4.3 Why INT8 is risky for this specific model

A volatility regressor predicts $\ln RVOL$. Quantising the activations to 8 bits introduces a
*quantisation step* in log space, which becomes a **multiplicative** error in variance space. A 1 % log
error is a 2 % variance error — acceptable. But near the tails (a 5-sigma day), the activation
distribution is sparse and INT8 clips it, so the largest variance predictions are the ones most
distorted.

Consequence: **evaluate quantisation error by regime, not on average.** Report error in calm, normal and
turbulent buckets. A model that is 0.5 % worse on average but 15 % under-predicts in the turbulent tail
is not deployable for risk.

---

## 5. Step ⑤ — quantisation parity gate

```python
fp32 = ort.InferenceSession(".../mlp_volatility.onnx", providers=["CPUExecutionProvider"])
int8 = ort.InferenceSession(".../mlp_volatility_int8_static.onnx", providers=["CPUExecutionProvider"])
err = np.abs(fp32.run(None, {"features": X})[0] - int8.run(None, {"features": X})[0])
print("max", err.max(), "p99", np.quantile(err, 0.99))
```

Acceptance criteria to write down *before* running:

| Criterion | Threshold |
|---|---|
| max abs error in log-RVOL | < 0.05 (≈5 % in RVOL) |
| p99 abs error | < 0.02 |
| QLIKE degradation | < 0.01 |
| turbulent-regime QLIKE degradation | < 0.02 |

---

## 6. Step ⑥ — vendor compilation — **BLOCKED**

```bash
.venv/Scripts/python -c "import onnxruntime as ort; print(ort.get_available_providers())"
# ['DmlExecutionProvider', 'CPUExecutionProvider']   <-- no VitisAIExecutionProvider
```

To proceed you would need, on this machine:

1. **AMD Ryzen AI Software** (the `ryzen-ai` wheel set) matching the installed driver
   (`32.0.203.329`) and Python **3.12** — version compatibility is strict; a mismatch is the most
   common blocker.
2. The **Vitis AI execution provider** for ONNX Runtime, which ships as
   `onnxruntime-vitisai` / a custom EP build.
3. Confirmation that `VitisAIExecutionProvider` now appears in `get_available_providers()`.

```bash
# after installing
.venv/Scripts/python -c "
import onnxruntime as ort
print(ort.get_available_providers())
sess = ort.InferenceSession('models/checkpoints/mlp_volatility_int8_static.onnx',
                            providers=['VitisAIExecutionProvider'])
print('provider in use:', sess.get_providers())
"
```

If `get_providers()` returns `['VitisAIExecutionProvider']`, you have a real NPU session. Until then, any
"NPU" claim is DirectML.

**Also verify it is not silently falling back:** ONNX Runtime will fall back to CPU if the EP cannot
handle the graph. `sess.get_providers()` shows the *session* providers; check the run log for
`"Fallback to CPUExecutionProvider"` warnings.

---

## 7. Step ⑦ — execute and ⑧ — compare

Produce one table, with the same 498 rows, warm-up, and ≥5 repetitions:

| Target | Provider | Batch | Latency (ms) | Throughput | QLIKE | ΔQLIKE vs FP32 | Peak RAM/VRAM |
|---|---|---|---|---|---|---|---|
| PyTorch CPU | — | 498 | | | −6.2746 | 0 | |
| ONNX CPU EP | CPUExecutionProvider | 498 | 0.085 | 5.88 M/s | −6.2746 | 0 | |
| ONNX DirectML | DmlExecutionProvider | 498 | 1.713 | 0.29 M/s | −6.2746 | 0 | |
| ONNX INT8 CPU | CPUExecutionProvider | 498 | | | | | |
| ONNX INT8 NPU | VitisAIExecutionProvider | 498 | **blocked** | | | | |

---

## 8. What "success" would look like

Even if the NPU path worked, the honest success criterion is *not* "faster than CPU" — at 0.085 ms there
is nothing to win. It is:

- **energy per inference** lower than the CPU's, and
- **latency predictable** (no dispatch jitter), and
- **accuracy preserved** within the §5 thresholds.

If those three hold, the NPU is a legitimate deployment target for an always-on monitor. If only the
first holds, it is a curiosity.

---

## 9. Exercises

1. **Export and gate.** Re-export the MLP with static shapes, run §2, and record `max |Δ|`.
2. **Dynamic quantisation.** Apply §4.1, run §5, and report max/p99 error and QLIKE change.
3. **Static quantisation.** Apply §4.2 with training-only calibration and compare against dynamic.
4. **Tail check.** Bucket the validation rows by India VIX tercile and report quantisation error per
   bucket. Is the turbulent tail worse? By how much?
5. **Prove the block.** Run the §6 verification commands, capture the output, and paste it into
   `docs/operations/05_TROUBLESHOOTING.md` as the recorded state of this machine.

---

## 10. References

- ONNX (2026). *Operators*: <https://onnx.ai/onnx/operators/>
- ONNX Runtime (2026). *Quantize ONNX models*:
  <https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html>
- ONNX Runtime (2026). *Vitis AI Execution Provider*:
  <https://onnxruntime.ai/docs/execution-providers/Vitis-AI-ExecutionProvider.html>
- AMD (2026). *Ryzen AI Software*: <https://ryzenai.docs.amd.com/>
- PyTorch (2026). *torch.onnx*: <https://pytorch.org/docs/stable/onnx.html>
- Nagel, M. et al. (2021). A White Paper on Neural Network Quantization. arXiv:2106.08295.

---

## 11. Next

[09_ONNX_AND_QUANTISATION.md](09_ONNX_AND_QUANTISATION.md) — the concepts behind the gates.
