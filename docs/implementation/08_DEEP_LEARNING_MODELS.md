# 08 — DEEP LEARNING MODELS

> **Status: ✅ Implemented and verified (with two fidelity caveats, audit F16).**
> `src/indiafints/models/deep_models.py` — `LSTMVolatilityNet`, `PatchTSTVolatilityNet`,
> `iTransformerVolatilityNet`, `SequenceDataset`, `DeepVolatilityModel`. Driven by
> `scripts/run_deep_experiments.py`.

---

## 1. Results (validation, 2020–2021, 498 days)

| Model | QLIKE | MSE (×1e−6) | Vol MAE (% ann) | DM vs LightGBM | p |
|---|---|---|---|---|---|
| HAR-RV | −6.2139 | 8.14 | 7.85 % | +2.313 | 0.0207 |
| LightGBM | −6.2932 | 6.94 | 5.95 % | 0.000 | 1.0000 |
| **LSTM (2-layer, H=48)** | **−6.3117** | 7.78 | 6.34 % | −0.555 | 0.5789 |
| PatchTST | −6.1456 | 12.02 | 8.45 % | +2.548 | 0.0108 |
| iTransformer | −6.0645 | 8.45 | 7.59 % | +2.196 | 0.0281 |

**H3 verdict: supported.** On ~2 840 windows, sequence models do not beat gradient boosting; two of
the three are significantly *worse*.

---

## 2. Exact architectures (constructor defaults, verified against source)

### 2.1 `LSTMVolatilityNet`

```
input (B, 30, 12)
LSTM(input_size=12, hidden_size=48, num_layers=2, dropout=0.2, batch_first=True)
take h_n[-1]                              # top layer's final state, (B, 48)
Linear(48→24) → ReLU → Dropout(0.2) → Linear(24→1)
```
≈ 30 k parameters.

### 2.2 `PatchTSTVolatilityNet`

```
input (B, 30, 12)
transpose → (B, 12, 30);  unfold(size=6, step=3) → (B, 12, 9, 6)
view → (B*12, 9, 6)                       # channel-independent batching
Linear(6→32) + pos_embed(1, 9, 32)
TransformerEncoderLayer(d_model=32, nhead=4, dim_feedforward=64, dropout=0.1, ReLU) × 2
view → (B, 12*9*32 = 3456)
Linear(3456→32) → ReLU → Dropout → Linear(32→1)
```
The encoder is genuinely channel-independent; the head is **channel-mixing** and is ~110 k of the
~124 k total parameters — it dominates the model. The published PatchTST applies one shared
`Linear(d_model→1)` per channel and sums. This is a real deviation (F16).

### 2.3 `iTransformerVolatilityNet`

```
input (B, 30, 12)
transpose → (B, 12, 30)                   # 12 variate tokens
Linear(30→32)                             # per-variate temporal embedding
TransformerEncoderLayer(32, 4 heads, FFN 64, dropout 0.1) × 2
view → (B, 384)
Linear(384→32) → ReLU → Dropout → Linear(32→1)
```
Structurally faithful; omits the paper's per-variate instance normalisation.

---

## 3. `SequenceDataset` — the shape that decides everything

```python
x_window = X[idx : idx+lookback]          # (30, 12)
y_target = y[idx + lookback - 1]          # target at the window's last index
len = len(X) - lookback + 1
```

Verified by `test_sequence_dataset`: 50 rows, lookback 10 → 41 samples; first target index 9. No
leak: the target at row 9 uses returns 10–14, all after the window ends.

Consequences:
- 2 869 train rows → 2 840 samples.
- The first 29 rows of any split cannot be predicted (audit F7 handles this badly — see §5).

---

## 4. `DeepVolatilityModel` — the training wrapper

| Parameter | Default | Note |
|---|---|---|
| `architecture` | required | `"lstm" \| "patchtst" \| "itransformer"` |
| `lookback` | 30 | |
| `epochs` | 25 | fixed; **no early stopping** |
| `batch_size` | 32 | |
| `learning_rate` | 1e-3 | Adam, constant |
| `weight_decay` | 0 | |
| `seed` | 42 | `torch.manual_seed` at network build |
| `device` | auto | `"cuda"` iff `is_cuda_executable()`, else `"cpu"` |
| `use_amp` | True | |

Training loop: Adam + `nn.MSELoss()` on log-RVOL, `clip_grad_norm_(params, 1.0)`,
`autocast` when AMP is on, `GradScaler` only for FP16.

### 4.1 The device probe is better than the usual pattern

```python
def is_cuda_executable() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        _ = torch.zeros(1, device="cuda") + 1
        return True
    except Exception:
        return False
```

`torch.cuda.is_available()` returned **True** on this machine while a `+cu126` wheel could not
execute any `sm_120` kernel — every op raised. Probing with a real op is the only correct check, and
it is one of the best decisions in the codebase. Keep it.

### 4.2 AMP dtype selection

```python
def _amp_dtype(device) -> torch.dtype:
    cc_major = torch.cuda.get_device_capability(0)[0]
    if cc_major >= 8: return torch.bfloat16
    elif cc_major >= 7: return torch.float16
    return torch.float32
```

BF16 at CC ≥ 8 (Ada/Blackwell): no `GradScaler` needed, FP32 exponent range. FP16 at Turing needs
scaling. CPU → FP32 (the docstring mentions CPU BF16 via MKLDNN, but the function returns FP32 for
CPU — a docstring/code mismatch worth noting).

### 4.3 Import-time global side effect

```python
torch.backends.cuda.matmul.allow_tf32 = True      # at module import
torch.backends.cudnn.allow_tf32 = True
```

This mutates global torch state for the whole process, including a caller who never uses these
models. It is a defensible research default and a bad library behaviour. Move it into
`DeepVolatilityModel.__init__` to scope it.

---

## 5. `predict` and audit F7 — fabricated first rows

`predict` builds sequences for the rows it can, then must fill the first `lookback-1 = 29` positions.
It uses `np.median(log_preds)` repeated. Those values are returned as if they were forecasts and enter
`evaluate_forecasts`.

**Magnitude:** 29 / 498 = 5.8 % of the validation sample; 29 / 1 187 = 2.4 % of test.

**Impact direction:** a median-sized prediction is neither optimistic nor pessimistic on average, so
the QLIKE bias is small — but it is a fabricated number in a results table, which is precisely what
R1 forbids. Fix:

```python
out = np.full(len(X), np.nan)
out[pred_positions] = var_preds
return out            # then evaluate on the NaN-free intersection, and report n_evaluated
```

---

## 6. Measured cost (25 epochs, batch 32)

| Model | CPU 8 threads | RTX 5060 + BF16 | Ratio | Peak VRAM | Peak RSS |
|---|---|---|---|---|---|
| LSTM | 11.84 s | 10.65 s | 0.91× | 85 MiB | 940 MB |
| iTransformer | 50.51 s | 14.97 s | 3.37× | 74 MiB | ~1.2 GB |
| PatchTST | 195.93 s | 18.38 s | 10.66× | 242 MiB | 2.1 GB |

The LSTM being slower on the GPU is the interesting datapoint: 30 sequential kernel launches per
sample of a 12→48 matmul. Do not "optimise" it — route it to the CPU.

---

## 7. Entry point

```
python scripts/run_deep_experiments.py                    # device = auto
python scripts/run_deep_experiments.py --device cpu       # force CPU
```

Writes `reports/tables/phase5_deep_results.md`, figures, and prediction parquets into `runs/`.

Because of F4 (unseeded EGARCH) and the fixed `seed=42` here, a deep-model rerun is deterministic on
the same device — but **not** reproducible *across* devices (CPU vs GPU reductions differ). That must
be stated whenever CPU and GPU timings are compared alongside accuracy.

---

## 8. What is missing

| Gap | Priority |
|---|---|
| Early stopping + LR schedule | P2 (cheapest accuracy win) |
| Channel-independent PatchTST head | P1 (the result currently does not test the paper) |
| QLIKE training loss instead of MSE | P3 (research contribution) |
| Fabricated-row fix (F7) | **P1** |
| TCN / GRU baselines (named in narrative, absent) | P3 |
| Attention-weight export for interpretation | P3 |

---

## 9. Exercises

1. **Shapes.** Instrument each `forward` and print tensor shapes for a `(32, 30, 12)` batch. Confirm
   9 patches and 3 456 head inputs.
2. **Fix F7.** Return `NaN` for the first 29 rows; confirm `evaluate_forecasts` receives 469 rows,
   and report the QLIKE change.
3. **Channel-independent head.** Replace the 3 456→32 head with per-channel `Linear(32→1)` over
   patches, summed across channels. Retrain. Report QLIKE and DM vs LightGBM.
4. **Early stopping.** Add validation-loss tracking with patience 5 and restore-best-weights. Report
   the best epoch per architecture — the LSTM probably converges well before 25.
5. **CPU vs GPU determinism.** Train iTransformer twice on CPU and twice on GPU with the same seed.
   Compare the four QLIKE values. How large is the device-induced spread?

---

## 10. Next

[09_FOUNDATION_MODELS.md](09_FOUNDATION_MODELS.md) — the module that does not exist, and the plan to
build it.
