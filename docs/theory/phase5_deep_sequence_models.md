# Teaching Note: Deep Sequence Models for Financial Volatility (LSTM, PatchTST, iTransformer)

## 1. Sequence Modeling vs. Tabular Feature Aggregation
In Phase 4, our tree and linear models processed a tabular vector $x_t \in \mathbb{R}^{65}$ of pre-aggregated summary statistics (e.g. rolling 5d, 20d, 60d standard deviations, EWMA spans).
In Phase 5, we test whether **deep sequence architectures** can learn richer temporal representations directly from raw multi-day historical trajectories:
$$\mathbf{X}_t = \begin{bmatrix} x_{t-L+1} \\ x_{t-L+2} \\ \vdots \\ x_t \end{bmatrix} \in \mathbb{R}^{L \times D}$$
where $L = 60$ trading days (approx. one quarter of market memory) and $D$ is the number of input series.

---

## 2. Long Short-Term Memory (LSTM)
Recurrent Neural Networks (RNNs) suffer from exponential gradient decay or explosion when backpropagating across $L = 60$ time steps.
Hochreiter & Schmidhuber (1997) introduced the constant error carousel via additive cell state updates:
$$\mathbf{f}_t = \sigma(\mathbf{W}_f \mathbf{x}_t + \mathbf{U}_f \mathbf{h}_{t-1} + \mathbf{b}_f) \quad \text{(Forget Gate)}$$
$$\mathbf{i}_t = \sigma(\mathbf{W}_i \mathbf{x}_t + \mathbf{U}_i \mathbf{h}_{t-1} + \mathbf{b}_i) \quad \text{(Input Gate)}$$
$$\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_c \mathbf{x}_t + \mathbf{U}_c \mathbf{h}_{t-1} + \mathbf{b}_c) \quad \text{(Candidate Cell)}$$
$$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t \quad \text{(Additive Cell Update)}$$
$$\mathbf{o}_t = \sigma(\mathbf{W}_o \mathbf{x}_t + \mathbf{U}_o \mathbf{h}_{t-1} + \mathbf{b}_o) \quad \text{(Output Gate)}$$
$$\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t) \quad \text{(Hidden State)}$$

For financial volatility, we feed the final hidden state $\mathbf{h}_t$ through a linear projection head with dropout to predict $\ln(RVOL_{t, t+5})$.

---

## 3. PatchTST: Patch-Based Time-Series Transformer (Nie et al., ICLR 2023)
Traditional Transformers apply self-attention across individual time steps $t \in \{1 \dots L\}$.
In financial returns, **individual time steps have near-zero signal-to-noise ratio**. A single day's price return contains almost no semantic meaning on its own.

PatchTST resolves this via two core principles:
1. **Patching (Local Subsequence Tokens)**:
   A lookback sequence of length $L = 60$ is segmented into overlapping patches of length $P = 12$ with stride $S = 6$.
   The number of patch tokens is:
   $$N = \left\lfloor \frac{L - P}{S} \right\rfloor + 1$$
   Each patch captures local volatility clustering and momentum, providing dense semantic tokens.
2. **Channel Independence (CI)**:
   Rather than mixing all $D$ channels in early self-attention layers (which leads to catastrophic overfitting on spurious cross-asset noise), the Transformer processes each channel as an independent univariate sequence sharing the same attention weights.
   The resulting representations are flattened and projected to the scalar volatility target.

---

## 4. iTransformer: Inverted Time-Series Transformer (Liu et al., ICLR 2024)
Standard time-series transformers embed the temporal dimension and apply attention across time.
Liu et al. (2024) showed that this design is fundamentally sub-optimal for multivariate series:
- Time-series data is already ordered and highly correlated across adjacent time steps (better modeled by feed-forward layers or convolution).
- The primary challenge in multivariate forecasting is capturing the **cross-variable dependencies** (e.g. how NIFTY Bank returns and India VIX spikes lead NIFTY 50 volatility).

**The Inverted Architecture**:
1. For each variable $d \in \{1 \dots D\}$, the entire lookback sequence $X_{:, d} \in \mathbb{R}^L$ is treated as a single token!
2. An MLP projects $X_{:, d}$ into an embedding vector $\mathbf{e}_d \in \mathbb{R}^{d_{\text{model}}}$.
3. **Self-Attention is applied across variate tokens**:
   $$\mathbf{A} = \text{Softmax}\left(\frac{\mathbf{Q} \mathbf{K}^T}{\sqrt{d_{\text{model}}}}\right) \mathbf{V}$$
   This explicitly learns which assets/features attend to each other (e.g. VIX attending to NIFTY 50).
4. Feed-Forward Networks then model the temporal transformations independently per token.

---

## 5. Inductive Bias & Pre-Registered Hypothesis H3
Why do deep models often underperform on daily financial series?
- Sample size: ~2,800 daily training samples over 12 years.
- In computer vision or NLP, models train on millions of tokens. On 2,800 samples, high-capacity attention layers with thousands of parameters easily overfit transient noise.
- Gradient boosting (LightGBM) enforces strong step-function inductive bias and greedy variance reduction.
- **Hypothesis H3**: On ~2,800 daily observations, LSTM, PatchTST, and iTransformer do not significantly beat well-tuned gradient boosting (LightGBM).
