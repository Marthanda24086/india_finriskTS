# 08 — DEEP LEARNING

Why sequence models at all? Because the *order* of a feature vector might carry information a
tree flattens away: a 3 % return preceded by three calm days means something different from the
same return after three turbulent days. This file explains the mechanics, then what the three
architectures in `deep_models.py` actually are (and are not).

---

## 1. The neuron, layer, network

A single unit:
$$
z=\sum_{j} w_j x_j + b,\qquad a=\phi(z).
$$

A layer stacks units; a network stacks layers:
$$
h^{(1)}=\phi_1(W_1x+b_1),\quad h^{(2)}=\phi_2(W_2h^{(1)}+b_2),\quad \hat y=W_3h^{(2)}+b_3 .
$$

**Activations** (and why non-linearity is mandatory):

| $\phi$ | Formula | Use in this project |
|---|---|---|
| ReLU | $\max(0,z)$ | Transformer FFN, LSTM internals use tanh/sigmoid |
| GELU | $z\Phi(z)$ | `nn.GELU()` in the Transformer blocks |
| tanh | $(e^z-e^{-z})/(e^z+e^{-z})$ | LSTM cell state candidate |
| sigmoid | $1/(1+e^{-z})$ | gates |

Without a non-linearity the composition collapses to a single linear map — no matter how many
layers, the model is a linear regression.

**Parameters** for an MLP layer $n_{in}\to n_{out}$: $n_{in}n_{out}+n_{out}$.

---

## 2. Backpropagation

Chain rule applied to a computational graph. For loss $L$ and pre-activation $z^{(l)}$:
$$
\frac{\partial L}{\partial W^{(l)}}=\delta^{(l)}\big(a^{(l-1)}\big)^\top,\quad
\delta^{(l)}=\big(W^{(l+1)\top}\delta^{(l+1)}\big)\odot\phi'(z^{(l)}).
$$
Cost is one forward + one backward pass, i.e. $\approx 2\times$ forward compute. Autograd
(`torch.autograd`) builds the graph dynamically, which is why a `for` loop over timesteps in an
LSTM works without expressing it as a static graph.

**Numerical check** you can run: compare an analytic gradient of a 2-layer network with
`torch.autograd.gradcheck` on a small input. Any mismatch >1e-6 indicates a bug in a custom
layer, not in PyTorch.

---

## 3. Optimisers

### SGD with momentum
$$
v_t=\mu v_{t-1}+g_t,\qquad \theta_t=\theta_{t-1}-\eta v_t .
$$

### Adam (used here)
$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,
$$
$$
\hat m_t=\frac{m_t}{1-\beta_1^t},\quad \hat v_t=\frac{v_t}{1-\beta_2^t},\quad
\theta_t=\theta_{t-1}-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
$$
Defaults $\beta_1=0.9,\beta_2=0.999,\epsilon=10^{-8}$. Adam's per-parameter step scaling is
what makes it work with the wildly different gradient magnitudes across an embedding
(`Linear(12→48)`) and an attention head.

**Note on generalisation:** Adam sometimes generalises slightly worse than tuned SGD on small
datasets. With 2 869 samples, that is a real (if second-order) concern — a fair ablation would
be AdamW with weight decay vs plain Adam.

---

## 4. Regularisation and training control

| Technique | Mechanism | In this project |
|---|---|---|
| Dropout | randomly zero units with prob $p$; expectation-corrected at train time | `Dropout(0.1)`–`0.2` in the Transformer blocks |
| Weight decay | $L_2$ penalty via optimiser | not used |
| Batch norm | normalise per-batch, learnable $\gamma,\beta$ | not used |
| Layer norm | normalise across features per sample | `nn.LayerNorm` in blocks (correct for sequences) |
| Early stopping | stop when val loss stops improving | **not implemented** — fixed 25 epochs |
| Gradient clipping | rescale if $\|g\|>c$ | `clip_grad_norm_(params, 1.0)` |
| LR schedule | e.g. cosine or plateau | **not implemented** — constant `1e-3` |

Layer norm is preferred over batch norm for sequences because batch statistics mix across
samples, which leaks information between training examples and breaks at batch size 1.

Early stopping and LR scheduling are the two cheapest real improvements available (Priority 2);
the current fixed-epoch protocol can both overfit (25 epochs on a 500 k-parameter LSTM) and
underfit (25 epochs is short for a Transformer).

---

## 5. Recurrence and LSTM

### Vanilla RNN
$$
h_t=\tanh(W_{hh}h_{t-1}+W_{xh}x_t+b_h).
$$
Gradient through $T$ steps contains $\prod_{t}(W_{hh}^\top \mathrm{diag}\,\phi')$; if the
spectral radius of that product is < 1 the gradient vanishes exponentially.

### LSTM (Hochreiter & Schmidhuber, 1997)
$$
\begin{aligned}
f_t&=\sigma(W_f[h_{t-1},x_t]+b_f) &&\text{forget gate}\\
i_t&=\sigma(W_i[h_{t-1},x_t]+b_i) &&\text{input gate}\\
\tilde c_t&=\tanh(W_c[h_{t-1},x_t]+b_c) &&\text{candidate}\\
c_t&=f_t\odot c_{t-1}+i_t\odot\tilde c_t &&\text{cell state}\\
o_t&=\sigma(W_o[h_{t-1},x_t]+b_o) &&\text{output gate}\\
h_t&=o_t\odot\tanh(c_t) &&
\end{aligned}
$$

The additive cell-state update $\partial c_t/\partial c_{t-1}=f_t$ is the whole trick: the
gradient path is a product of *gates* rather than a product of matrices, so it does not
uniformly vanish. LSTM also learns to *hold* a volatility level across a calm stretch and
release it on a shock, which is exactly the persistence structure of volatility.

**Parameter count** for `input_dim=12, hidden=48, layers=2`: layer 1 has
$4\times(48\times12+48^2+48)=4\times(576+2304+48)=11\,712$; layer 2 has
$4\times(48\times48+48^2+48)=18\,624$; plus head $48\to1$. Total ≈ 30 k — small, appropriate.

### GRU
Merges forget/input into a single update gate; ~25 % fewer parameters, similar accuracy. Not
implemented here; a 20-line addition.

### TCN
Dilated causal convolution: receptive field $1+(k-1)(2^{L}-1)$. Parallel over time (better GPU
utilisation than an LSTM's sequential loop), fixed receptive field. Also not implemented, but
mentioned in the project narrative — labelling it "implemented" would be false.

---

## 6. Sequence construction — the part that quietly breaks

`SequenceDataset(X, y, lookback=30)` yields, for index $i$:
$$
x_i = X[i:i+30],\qquad y_i = y[i+29].
$$
So `len = n - lookback + 1` (verified in `test_sequence_dataset`: 50−10+1 = 41, first target
index 9). This is **not** a leak: row $i+29$'s target uses returns $i+30..i+34$, all after the
window ends. Good.

Two consequences the docs must state plainly:
1. The first `lookback-1` rows of any split cannot be predicted. `DeepVolatilityModel.predict`
   fills them with the median prediction rather than `NaN` (audit F7) — ~6 % of the 498-row
   validation set is fabricated. Fix before quoting deep-model QLIKE.
2. The effective training set shrinks from 2 869 to 2 840.

---

## 7. The three architectures as implemented

### 7.1 `LSTMVolatilityNet`
`LSTM(input_dim → hidden=48, num_layers=2, batch_first=True, dropout=0.2)` → last hidden state
→ `Linear(48→1)`. ~30 k parameters. 25 epochs, batch 32, Adam 1e-3, MSE on log-RVOL.

### 7.2 `PatchTSTVolatilityNet` — **not** the paper's PatchTST
Implemented: split the 30-step window into patches of length `patch_len` with stride `patch_len`,
project each patch to `d_model`, add a learnable patch embedding, run `TransformerEncoder` with
2 layers / 4 heads / FFN 128, then flatten **all channels × all patches × d_model** through one
`Linear`.

The published PatchTST (Nie et al., 2023) is **channel-independent**: it shares one set of
weights across variates and concatenates the per-channel predictions. Flattening every channel
into one head makes the model channel-*mixing* at the output, which is a different (and
stronger) assumption: it forces the head to learn a joint map from 12 series to one target. With
612 windows this is a lot of parameters to identify. This is audit F16 and it is a genuine
reason the reported PatchTST number (−6.1456) is poor: **the result does not test the paper's
method.**

### 7.3 `iTransformerVolatilityNet` — structurally close
Each *variate* is embedded by `Linear(lookback → d_model)` (invert the axes: tokens are series,
not timesteps), then self-attention across the 12 tokens, then a linear head. This matches Liu
et al. (2024)'s central idea: attention across variates captures cross-series correlation
(Bank NIFTY ↔ NIFTY, VIX ↔ realised). It omits the paper's per-variate instance normalisation
and its specific FFN/head design. With only 12 tokens the attention matrix is 12×12 — cheap, and
the model is small enough to train on 2 840 windows.

---

## 8. Mixed precision (AMP)

`_amp_dtype()` returns BF16 on compute capability ≥ 8 (Ada/Blackwell), else FP16, else no
autocast. Inside `torch.autocast`:
- matmuls run in 16-bit (2× tensor-core throughput on Ada/Blackwell),
- master weights stay FP32,
- `GradScaler` is needed for FP16 (small gradients underflow) but **not** for BF16 (same
  exponent range as FP32).

BF16 is the right default for financial regressors: FP16's 10-bit mantissa can visibly perturb
a loss of order $10^{-2}$; BF16's 8-bit mantissa with FP32 range is more forgiving. Measure
numerical drift, do not assume it: run 25 epochs in both and compare final validation QLIKE
(accept if within ~1e-3).

---

## 9. What the measurements say (from `reports/optimization/final_benchmarks_comparison.md`)

| Model | CPU 8 threads | RTX 5060 + BF16 | Speedup |
|---|---|---|---|
| LSTM (25 ep) | 11.84 s | 10.65 s | **0.91×** |
| PatchTST (25 ep) | 195.93 s | 18.38 s | 10.66× |
| iTransformer (25 ep) | 50.51 s | 14.97 s | 3.37× |

Peak VRAM: 85 / 242 / 74 MiB — the GPU is essentially empty. Peak RSS on CPU: 940 MB / 2.1 GB.

**Interpretation, and it matters:** the LSTM is *slower* on the GPU because it is a sequential
loop over 30 timesteps of a tiny 12→48 matmul. Each step launches a kernel; launch overhead
(~5–10 µs) dominates arithmetic (~1 µs). This is not a bug to fix — it is the classic
small-workload regime, and the honest engineering conclusion is *"route recurrent models to the
CPU at this size; route attention models to the GPU"*. That is exactly what
`hardware/resource_manager.py` does.

---

## 10. Mapping to code

| Concept | Symbol | File |
|---|---|---|
| Sequence windows | `SequenceDataset` | `models/deep_models.py` |
| LSTM | `LSTMVolatilityNet` | same |
| Patch Transformer | `PatchTSTVolatilityNet` | same |
| Variate attention | `iTransformerVolatilityNet` | same |
| Training loop | `DeepVolatilityModel.fit` | same |
| AMP dtype selection | `_amp_dtype` | same |
| CUDA probe | `is_cuda_executable` | same |
| Smearing back-transform | `DeepVolatilityModel.predict` | same |
| Experiment driver | `scripts/run_deep_experiments.py` | scripts |

---

## 11. Exercises

1. **Gradient check.** Build a 2-layer MLP with tanh, and verify `torch.autograd.gradcheck` on a
   4-feature input. Then break the backward pass deliberately (scale a gradient by 1.0001) and
   confirm the check fails.
2. **Receptive field.** For `patch_len=5, stride=5, lookback=30`, how many tokens does the
   Transformer see? What happens to the receptive field if you set `patch_len=6` (non-divisible
   lookback)? Inspect the code and state precisely how the remainder is handled.
3. **Channel independence.** Re-implement the PatchTST head as channel-independent
   (`Linear(d_model→1)` applied per patch, then average across patches, then sum across
   channels). Retrain and report validation QLIKE. This is the single most valuable
   architecture experiment available (audit F16).
4. **Early stopping.** Add a validation-loss monitor with patience 5, restore best weights, and
   record the best epoch. Compare 25-epoch and early-stopped QLIKE for all three models.
5. **Batch size sweep.** For iTransformer on the GPU, sweep batch ∈ {16, 32, 64, 128} and record
   time/epoch and peak VRAM. At what batch does VRAM become the constraint?

---

## 12. References

- Hochreiter, S. & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation* 9(8).
- Kingma, D. & Ba, J. (2015). Adam: A Method for Stochastic Optimization. ICLR. arXiv:1412.6980.
- Ba, J., Kiros, J. & Hinton, G. (2016). Layer Normalization. arXiv:1607.06450.
- Bai, S., Kolter, J. & Koltun, V. (2018). An Empirical Evaluation of Generic Convolutional and
  Recurrent Networks for Sequence Modeling. arXiv:1803.01271.
- Nie, Y. et al. (2023). A Time Series is Worth 64 Words: Long-term Forecasting with
  Transformers (PatchTST). ICLR. arXiv:2211.14730.
- Liu, Y. et al. (2024). iTransformer: Inverted Transformers Are Effective for Time Series
  Forecasting. ICLR. arXiv:2310.06625.
- PyTorch docs, *Automatic Mixed Precision*: <https://pytorch.org/docs/stable/amp.html>

---

## 13. Next

[09_TRANSFORMERS_AND_ATTENTION.md](09_TRANSFORMERS_AND_ATTENTION.md) — attention from first
principles, worked numerically.
