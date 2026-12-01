# 09 — TRANSFORMERS AND ATTENTION

Attention answers one question: *given what I am predicting, which parts of the past should I
weight?* This file derives it, works a two-token example by hand, then maps the algebra onto
`PatchTSTVolatilityNet` and `iTransformerVolatilityNet`.

---

## 1. The problem attention solves

A fixed-size hidden state compresses the whole past into one vector (an LSTM's $h_t$) or into a
fixed convolutional receptive field (a TCN). Attention instead keeps the whole sequence of
representations and *selects* from them at every layer, with weights computed from content. For
volatility, that is appealing: the relevant history is not fixed-lag — it depends on the regime.

---

## 2. Query, key, value

For each token $i$ we project its embedding $x_i\in\mathbb R^{d}$ three ways:
$$
q_i=W_Qx_i,\quad k_i=W_Kx_i,\quad v_i=W_Vx_i,\qquad W_Q,W_K,W_V\in\mathbb R^{d_k\times d}.
$$

Interpretation: $q_i$ is "what token $i$ is looking for", $k_j$ is "what token $j$ offers",
$v_j$ is "what token $j$ would contribute if selected".

---

## 3. Scaled dot-product attention

$$
\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V .
$$

Row $i$ of $QK^\top/\sqrt{d_k}$ holds scores $s_{ij}=q_i^\top k_j/\sqrt{d_k}$; the softmax turns
them into weights $\alpha_{ij}$ summing to 1; the output is $\sum_j\alpha_{ij}v_j$.

**Why divide by $\sqrt{d_k}$?** If $q,k$ have i.i.d. entries with unit variance, then
$q^\top k$ has variance $d_k$. Without scaling, scores grow like $\sqrt{d_k}$ and the softmax
saturates (one weight ≈ 1, gradients ≈ 0). Dividing restores unit variance.

### Worked numerical example ($d_k=2$, two tokens)

Let
$$
q_1=(1,0),\ q_2=(0,1);\qquad k_1=(1,0),\ k_2=(1,1);\qquad v_1=(10,0),\ v_2=(0,10).
$$

Scores: $s_{11}=1\cdot1+0\cdot0=1$; $s_{12}=1\cdot1+0\cdot1=1$. Divide by $\sqrt2$:
$s=(0.7071,\,0.7071)$.

Softmax: $e^{0.7071}=2.0281$ each, total $4.0562$ → $\alpha_{11}=\alpha_{12}=0.5$.

Output for token 1: $0.5\cdot(10,0)+0.5\cdot(0,10)=(5,5)$.

Now token 2: $q_2=(0,1)$. $s_{21}=0\cdot1+1\cdot0=0$; $s_{22}=0\cdot1+1\cdot1=1$. Scaled:
$(0,\,0.7071)$. Softmax: $e^0=1$, $e^{0.7071}=2.0281$, total $3.0281$ →
$\alpha_{21}=0.3302,\ \alpha_{22}=0.6698$.

Output for token 2: $0.3302\cdot(10,0)+0.6698\cdot(0,10)=(3.302,\,6.698)$.

So token 2 — whose query aligns with $k_2$ — pulls 67 % of its value from token 2, while token 1
splits evenly. **This is the entire mechanism**: a learned similarity decides the blend.

Numeric sanity check you can run in Python:

```python
import numpy as np
q = np.array([[1.,0.],[0.,1.]]); k = np.array([[1.,0.],[1.,1.]]); v = np.array([[10.,0.],[0.,10.]])
s = q @ k.T / np.sqrt(2)
a = np.exp(s - s.max(1, keepdims=True)); a /= a.sum(1, keepdims=True)
print(a); print(a @ v)   # [[5. 5.] [3.302 6.698]]
```

---

## 4. Multi-head attention

One attention pattern is one "view". Multi-head runs $H$ parallel attentions with independent
projections and concatenates:
$$
\mathrm{MHA}(X)=\big[\mathrm{head}_1;\dots;\mathrm{head}_H\big]W_O,\qquad
\mathrm{head}_h=\mathrm{Attn}(XW_Q^h,XW_K^h,XW_V^h).
$$
Cost is the same as one head of width $H d_k$ if $d_k=d/H$: in this project `d_model=64` with
`nhead=4` gives $d_k=16$ per head.

Different heads plausibly learn different things in this domain: one attends to the last 2 days
(shock), one to the last 20 (level), one to the VIX token.

---

## 5. Positional encoding

Attention is permutation-equivariant: shuffling tokens permutes the outputs identically. Time
series need order, so position must be injected.

Sinusoidal (Vaswani et al., 2017):
$$
PE_{(pos,2i)}=\sin\!\big(pos/10000^{2i/d}\big),\qquad
PE_{(pos,2i+1)}=\cos\!\big(pos/10000^{2i/d}\big).
$$
Learnable alternatives: `nn.Parameter(torch.zeros(1, n_tokens, d_model))`.

**In this project** the patch embedding is learnable per patch index
(`self.patch_embed = nn.Parameter(...)`), which encodes position implicitly, and the iTransformer
**inverts** the axes so tokens are variates and no temporal position is needed at the attention
layer (time is compressed by the `Linear(lookback→d_model)` embedding).

That last point is worth understanding: iTransformer deliberately discards temporal ordering at
the attention stage, on the argument that the *series* dimension is where multivariate
correlation lives and that a linear embedding already summarises each series' temporal shape.
For 30-day volatility windows that is a defensible bet; for long horizons it is not.

---

## 6. The encoder block

$$
\begin{aligned}
z&=\mathrm{LayerNorm}(x)\\
x'&=x+\mathrm{MHA}(z) &&\text{residual + attention}\\
x''&=x'+\mathrm{FFN}(\mathrm{LayerNorm}(x')) &&\text{residual + MLP}\\
\mathrm{FFN}(u)&=\max(0,uW_1+b_1)W_2+b_2 \quad(\text{or GELU})
\end{aligned}
$$

Residual connections make the block near-identity at initialisation, which is what allows
stacking; layer norm keeps activation scale stable without batch statistics.

**Parameter cost** per block with the project's actual $d=32$, FFN 64, 4 heads ($d_k=8$): attention
$4\times(32\times8)\times2\approx 2\,048$ + output proj $32\times32=1\,024$; FFN
$32\times64+64\times32=4\,096$. ≈ 7 k per block, so 2 blocks ≈ 14 k — plus the head, which is far
larger than the encoder (see §9).

---

## 7. Complexity and memory

$$
\text{time}=O(n^2d),\qquad \text{memory}=O(n^2)\ \text{(attention matrix)}.
$$

| Tokens $n$ | Attention entries $n^2$ | Comment |
|---|---|---|
| 9 (patch_len 6, stride 3, lookback 30) | 81 | trivial — the project's actual token count |
| 12 (variates) | 144 | trivial |
| 252 (one trading year) | 63 504 | still fine |
| 4 619 (full history) | 21.3 M | 170 MB per head in FP32 — the reason long-context work exists |

This is why the project's token counts matter more than its parameter count. At $n=6$ the
Transformer has almost nothing to attend over: two layers of 6×6 attention on 612 training
windows is a very small sample for a mechanism whose strength is *large*-context selection. That
is the mechanistic explanation of the Phase 5 result (PatchTST −6.1456, iTransformer −6.0645, both
worse than LightGBM), and it is the right thing to teach: **a Transformer is not a better model,
it is a better model for long, information-rich contexts.**

---

## 8. Patching (PatchTST's actual contribution)

Instead of one token per timestep (which at lookback 30 gives 30 very similar tokens), group
consecutive timesteps into patches of length $P$ with stride $S$:
$$
n_{\text{patches}}=\left\lfloor\frac{L-P}{S}\right\rfloor+1 .
$$
For the project's $L=30,P=6,S=3$: $\lfloor 24/3\rfloor+1=9$ patches (stride 3 halves the patch
length, so 9 tokens rather than 5 — a choice that trades token count against overlap). Benefits:
- attention cost drops from $O(L^2)$ to $O((L/P)^2)$;
- each token is a *local shape* rather than a scalar, so the representation is less noisy;
- longer history becomes affordable without exploding cost.

The third point is the real prize and the project does not exploit it: with patching you could
use $L=252$ (one year) at $n=50$ patches, and that is where a Transformer could plausibly beat a
tree.

---

## 9. What the code actually builds

```
PatchTSTVolatilityNet                 # exact constructor defaults
  input  (B, 30, 12)
  transpose → (B, 12, 30); unfold(size=6, step=3)
  → (B, 12, 9, 6)                     # num_patches = (30-6)//3 + 1 = 9
  view → (B*12, 9, 6)                 # channel-independent batching
  Linear(6 → d_model=32) + pos_embed(1, 9, 32)
  TransformerEncoder(2 layers, 4 heads, FFN=64, ReLU, dropout 0.1)
  view → (B, 12*9*32 = 3456)
  Linear(3456 → 32) → ReLU → Dropout → Linear(32 → 1)
```

The encoder **is** channel-independent (the `view` to `B*input_dim` is exactly the paper's move:
one shared set of weights per series). The **head is not** — it flattens all 12 channels × 9 patches ×
32 dimensions into one 3 456-wide vector, so the final projection mixes channels (audit F16). Note also
that the head (3 456×32 ≈ 110 k parameters) dwarfs the entire encoder (~14 k), which inverts the
paper's design intent.

```
iTransformerVolatilityNet             # exact constructor defaults
  input  (B, 30, 12)
  transpose → (B, 12, 30)             # 12 variate tokens
  Linear(30 → d_model=32)             # per-variate embedding
  TransformerEncoder(2 layers, 4 heads, FFN=64, dropout 0.1)
  view → (B, 12*32 = 384)
  Linear(384 → 32) → ReLU → Dropout → Linear(32 → 1)
```

Structurally faithful to the paper's central idea; missing per-variate instance normalisation and the
paper's specific FFN/head design.

---

## 10. Why Transformers lose here — the honest account

| Factor | Detail |
|---|---|
| Sample size | 2 840 training windows; a 124 k-parameter head-dominated stack needs more |
| Signal | 5-day variance is ~50 % predictable by a 3-term HAR; the residual is close to noise |
| Context length | 6–12 tokens is too short for attention to pay off |
| Inductive bias | trees encode "threshold on VIX" natively; attention must learn it from scratch |
| Evaluation | fixed 25 epochs, no LR schedule, no early stopping — Transformers are the most sensitive to this |

Note also that the *reported* conclusion is correct but for partly accidental reasons: the
implementation is not the paper's model, so "PatchTST fails on Indian volatility" overstates
what was shown. The defensible claim is narrower: *"at 30-day context, 2 869 samples, and 25
epochs, this patch-Transformer implementation underperforms shallow gradient boosting."*

---

## 11. Mapping to code

| Concept | Symbol / file |
|---|---|
| Patch construction | `PatchTSTVolatilityNet.forward` — `models/deep_models.py` |
| Multi-head attention | `nn.TransformerEncoderLayer(..., nhead=4)` |
| Layer norm | inside `TransformerEncoderLayer` |
| Positional information | learned `patch_embed` parameter |
| Variate tokens | `iTransformerVolatilityNet.forward` (`transpose(1,2)`) |
| Masking | **not used** — no causal mask needed, since the whole window is past |

That last row is worth noting: the project does *not* need a causal mask because each sample's
input window already ends at the forecast origin. Masks are only required when predicting inside
a sequence.

---

## 12. Exercises

1. **By hand.** With $d_k=3$, $q=(1,1,0)$, $k_1=(1,0,0)$, $k_2=(0,1,0)$, $k_3=(1,1,1)$, compute
   the softmax weights. Which token dominates and why?
2. **Saturation.** Set $d_k=64$ and draw $q,k\sim N(0,1)$. Compute the entropy of the softmax
   weights with and without the $1/\sqrt{d_k}$ scaling. Explain the gradient consequence.
3. **Count tokens.** For the default `lookback=30, patch_len=6, stride=3`, confirm
   `num_patches = 9` and work out how many timesteps the final patch leaves unread. Then compute it
   for `patch_len=5, stride=5` and explain the trade-off in tokens vs overlap.
4. **Longer context.** Retrain the patch model with `lookback=120, patch_len=10` (12 tokens) and
   compare validation QLIKE with `lookback=30`. Does context length help at equal token count?
5. **Attention inspection.** After training, extract the attention weights for one calm and one
   turbulent validation date and compare their entropy. Is attention sharper in the turbulent
   case?

---

## 13. References

- Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS. arXiv:1706.03762.
- Dosovitskiy, A. et al. (2021). An Image is Worth 16×16 Words (ViT). ICLR. arXiv:2010.11929.
- Nie, Y. et al. (2023). PatchTST. ICLR. arXiv:2211.14730.
- Liu, Y. et al. (2024). iTransformer. ICLR. arXiv:2310.06625.
- Zeng, A. et al. (2023). Are Transformers Effective for Time Series Forecasting? AAAI.
  arXiv:2205.13504 — the paper that motivates scepticism here.
- PyTorch `nn.TransformerEncoderLayer` docs:
  <https://pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html>

---

## 14. Next

[10_TIME_SERIES_FOUNDATION_MODELS.md](10_TIME_SERIES_FOUNDATION_MODELS.md) — what pretrained
forecasters are, and why H4 was never actually tested.
