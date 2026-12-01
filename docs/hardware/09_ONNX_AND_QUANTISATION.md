# 09 — ONNX AND QUANTISATION

> **Status in this project: 🟡 Partial.** ONNX export and CPU/DirectML inference exist
> (`models/mlp_onnx.py`, `models/checkpoints/mlp_volatility.onnx`). **INT8 quantisation and a
> calibration dataset do NOT exist** (audit F20).

---

## 1. What ONNX is

ONNX (Open Neural Network Exchange) is a **graph interchange format**: a protobuf file describing
operators, tensors, shapes and initialisers. It is not a runtime. You export a graph once and then any
runtime (ONNX Runtime, TensorRT, OpenVINO, Vitis AI, DirectML) can execute it — possibly after its own
compilation.

Three consequences that matter:

1. **The graph is a snapshot, not the model.** Loops become unrolled, `if` becomes `Where`, and
   anything Pythonic is gone.
2. **Opset version determines the operator set.** Opset 17+ for modern ops; older runtimes may not
   support newer opsets.
3. **Shapes may be static or symbolic.** Static shapes are required by most NPU compilers.

### 1.1 Anatomy of the graph

```
Model
 ├── graph
 │    ├── input  (name, elem_type, shape)
 │    ├── output (name, elem_type, shape)
 │    ├── initializer[]   ← the weights (raw tensors)
 │    └── node[]          ← operator invocations, in topological order
 └── opset_import[]
```

Inspect yours:

```python
import onnx
m = onnx.load("models/checkpoints/mlp_volatility.onnx")
print(m.opset_import)
print([ (i.name, i.type.tensor_type.shape) for i in m.graph.input ])
print(len(m.graph.node), "nodes")
for n in m.graph.node[:10]:
    print(n.op_type, list(n.input), "->", list(n.output))
onnx.checker.check_model(m)
```

---

## 2. Export pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Forgetting `.eval()` | wrong outputs (dropout active) | `model.eval()` |
| Dynamic axes left symbolic | NPU compiler rejects the graph | `dynamic_axes=None` |
| Data-dependent `if` | traced with one branch only | rewrite with `torch.where` |
| Dictionary / list outputs | export error | return a tuple of tensors |
| In-place ops on views | shape mismatch | avoid `x[:, 0] = ...` |
| `nn.LSTM` on a variable-length input | needs `pack_padded_sequence` support | export fixed-length windows only |

The project's own model is a simple MLP, so export is clean. **Sequence models are where it hurts:** an
LSTM exports as an unrolled loop of `MatMul`/`Sigmoid`, which is both slower than the fused CUDA kernel
and frequently unsupported on NPUs.

---

## 3. Numerics: FP32 → FP16 → BF16 → INT8

| Format | Bits (sign/exp/mantissa) | Range | Precision | Use |
|---|---|---|---|---|
| FP32 | 1/8/23 | ±3.4e38 | ~7 decimal digits | reference |
| FP16 | 1/5/10 | ±65 504 | ~3 digits | GPU inference, needs scaling |
| BF16 | 1/8/7 | ±3.4e38 | ~2 digits | training AMP, safe range |
| INT8 | 8-bit integer | −128…127 (scaled) | relative to scale/zero-point | NPU inference |

### 3.1 Quantisation, formally

Affine (asymmetric) quantisation maps a real value $x$ to an integer:
$$
q=\mathrm{clip}\!\left(\mathrm{round}\!\left(\frac{x}{s}\right)+z,\ q_{\min}, q_{\max}\right),
\qquad \hat x=s\,(q-z),
$$
with scale $s$ and zero-point $z$ determined per-tensor or per-channel from a calibration set:
$$
s=\frac{x_{\max}-x_{\min}}{q_{\max}-q_{\min}},\qquad
z=\mathrm{round}\!\left(q_{\min}-\frac{x_{\min}}{s}\right).
$$

**The error is $\hat x-x$, bounded by $s/2$.** So the whole game is choosing a range $[x_{\min},x_{\max}]$
that is tight (small $s$, fine resolution) without clipping the real distribution (which produces large
errors on the extremes).

### 3.2 Why this is dangerous for a volatility model

The model predicts $\ln RVOL$, and downstream everything is exponentials.

- A quantisation error $\epsilon$ in log space becomes a **multiplicative** error $e^{\epsilon}$ in
  variance. $\epsilon=0.05\Rightarrow$ 5 % in RVOL, 10 % in RV.
- **Clipping happens in the tails.** A 5-sigma day activates the network far outside the calibrated
  range, so the largest predictions are exactly where INT8 is worst.
- Risk models are evaluated on tail behaviour. So the metric that matters is *turbulent-regime* QLIKE,
  not the mean.

Practical guidance: calibrate with a *skewed* sample that includes crisis days (training data includes
2008 and 2020? no — training ends 2019, so it includes 2008 but not 2020). **Say so explicitly:** the
calibration set for this project cannot include the COVID shock, which is the most extreme event in the
evaluation window. That single sentence is a strong point in a discussion section.

---

## 4. Dynamic vs static quantisation

| | Dynamic | Static |
|---|---|---|
| Weights | INT8 | INT8 |
| Activations | quantised at run time per batch | quantised using calibrated ranges |
| Calibration data | none | required |
| Speed | good on CPU | better on CPU, usually required for NPU |
| Accuracy | generally higher | depends entirely on calibration |
| Implementation | `quantize_dynamic` | `quantize_static` + `CalibrationDataReader` |

For an NPU, static (QDQ format) is normally mandatory: the compiler wants fixed scales baked into the
graph.

---

## 5. Numerical validation protocol

Never compare only means. Report a distribution:

```python
import numpy as np
err = int8_out.ravel() - fp32_out.ravel()
print("max|e|", np.abs(err).max())
print("p50/p95/p99", np.quantile(np.abs(err), [0.5, 0.95, 0.99]))
print("bias", err.mean(), "sd", err.std())

# and on the scale that matters
rv_fp32 = np.exp(2*fp32_out.ravel()); rv_int8 = np.exp(2*int8_out.ravel())
rel = (rv_int8 - rv_fp32) / rv_fp32
print("relative RV error p50/p95/p99", np.quantile(np.abs(rel), [0.5,0.95,0.99]))
```

Then bucket by regime:

```python
for name, mask in regime_masks.items():
    print(name, "QLIKE fp32", qlike(y[mask], rv_fp32[mask]),
                 "int8", qlike(y[mask], rv_int8[mask]))
```

---

## 6. Per-channel vs per-tensor

Per-tensor uses one scale for a whole weight matrix; per-channel uses one per output channel. Per-channel
is almost always better and is the default in most tooling. If your exporter offers it, take it.

```python
quantize_static(..., per_channel=True)
```

---

## 7. What ONNX gives you beyond deployment

Even if you never touch the NPU, ONNX export is worth having:

1. **A frozen artefact.** A `.onnx` file plus a data hash is a reproducible model in a way a pickle is
   not.
2. **Cross-checking the PyTorch implementation.** The parity gate (§[08](08_NPU_DEPLOYMENT.md) §2) is an
   independent numerical test of your forward pass.
3. **Fast CPU inference.** 0.085 ms for 498 rows beats re-running PyTorch.
4. **A deployment story.** "We can serve this in 87 µs without Python" is a legitimate engineering
   claim.

---

## 8. Current state in this repository

| Item | Status |
|---|---|
| `mlp_onnx.py` export helper | ✅ exists |
| `models/checkpoints/mlp_volatility.onnx` | ✅ exists (the only checkpoint in the repo) |
| CPU EP inference measured | ✅ 0.085 ms / 498 rows, QLIKE −6.2746 |
| DirectML inference measured | ✅ 1.713 ms, identical QLIKE |
| PyTorch ↔ ONNX parity test | ❌ **no test exists** |
| INT8 dynamic | ❌ |
| INT8 static + calibration reader | ❌ |
| Sequence-model export (LSTM/PatchTST) | ❌ (and would likely fail on NPU) |
| Per-regime quantisation error analysis | ❌ |

**Cheapest high-value addition:** the parity test. Ten lines, and it guards the only deployment artefact
you have:

```python
def test_onnx_matches_torch():
    ...  # §08 step ②
    assert np.abs(onnx_out - torch_out).max() < 1e-5
```

---

## 9. Exercises

1. **Inspect the graph.** Run §1.1 on the existing checkpoint. How many nodes? Which op types? Is
   `Softmax`/`Gemm` present or fused?
2. **Parity test.** Write the §8 test and confirm it passes. Then change one weight slightly and confirm
   it fails — proving the test has teeth.
3. **Dynamic quantisation.** Apply it and report size, latency, and p99 log-space error.
4. **Static + calibration.** Implement the `CalibrationDataReader` on training data, quantise QDQ, and
   compare error against dynamic. Which is better here?
5. **Regime buckets.** Using `RegimeDetector` labels on validation, report INT8 vs FP32 QLIKE per
   regime. Is the turbulent bucket worse, and by how much?

---

## 10. References

- ONNX (2026). *IR spec*: <https://onnx.ai/onnx/repo-docs/IR.html>
- ONNX Runtime (2026). *Quantization*:
  <https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html>
- PyTorch (2026). *torch.onnx*: <https://pytorch.org/docs/stable/onnx.html>
- Jacob, B. et al. (2018). Quantization and Training of Neural Networks for Efficient
  Integer-Arithmetic-Only Inference. CVPR. arXiv:1712.05877.
- Nagel, M., Fournarakis, M., Amjad, R., Bondarenko, Y., van Baalen, M. & Blankevoort, T. (2021).
  A White Paper on Neural Network Quantization. arXiv:2106.08295.
- Krishnamoorthi, R. (2018). Quantizing Deep Convolutional Networks for Efficient Inference.
  arXiv:1806.08342.

---

## 11. Next

[10_PERFORMANCE_BENCHMARKING.md](10_PERFORMANCE_BENCHMARKING.md) — measuring all of this honestly.
