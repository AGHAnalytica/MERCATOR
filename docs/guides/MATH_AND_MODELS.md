# Mathematical Models & Equations

All quantitative scoring, macro modulation, and portfolio execution formulas in **MERCATOR** are deterministic, stateless, and free of hidden LLM opinion overrides so A/B/n comparisons across severity variants remain strictly attributable.

---

## 1. Per-Topic Inputs & Quantization

Each article produces one or more extracted events (topics). In the **Upper Path** (`analytica_mercator.upper_path`), an LLM maps each topic to directly impacted instruments and assigns a sentiment score snapped to a fixed 5-point discrete lattice:

$$
s_i \in \{-1.0, -0.5, 0.0, +0.5, +1.0\}
$$

Each topic inherits a **publisher credibility weight** $w_i \in [0, 1]$ from `configs/sources.yaml` (e.g., Bloomberg `1.0`, Reuters `0.95`, WSJ/FT/AP News `0.90`, CNBC `0.80`, Benzinga `0.75`, Motley Fool `0.30`). Unconfigured publishers fall back conservatively to `DEFAULT_SOURCE_WEIGHT = 0.5`.

---

## 2. Exponential Time Decay

For an evaluation timestamp $t_{\text{now}}$ (UTC) and article publication timestamp $t_i$ (UTC), the non-negative age in hours $\Delta t_i$ and exponential decay weight $d_i$ with half-life $\tau > 0$ are:

$$
\Delta t_i = \max\left(0, \frac{t_{\text{now}} - t_i}{3600}\right)
$$

$$
\lambda = \frac{\ln 2}{\tau}, \qquad d_i = e^{-\lambda \Delta t_i}
$$

At $\Delta t_i = \tau$, an article retains exactly 50% of its initial impact weight.

---

## 3. Upper-Path Instrument Severity Models

All upper-path models live in `analytica_mercator.core.severity_models` (`SEVERITY_REGISTRY`) and map an instrument's in-window impact records $\{(t_i, u_i, s_i, w_i)\}_{i=1}^{N}$ into a bounded directional severity $S \in [-1, 1]$.

### 3.1 Control Baseline (`baseline`)

Simple time-decayed credibility-weighted sentiment sum squashed through $\tanh$:

$$
S_{\text{baseline}} = \operatorname{clip}\left(\tanh\left(\kappa \sum_{i=1}^{N} w_i s_i e^{-\lambda \Delta t_i}\right), -1, 1\right)
$$

Does not penalize single-publisher repetition or reward multi-source confirmation.

### 3.2 Directional Confirmed Impact Model (`dcim`)

MERCATOR's primary 5-phase model addresses publisher echo chambers, cross-agency confirmation, and breaking-news surges.

#### Phase 1 — Decayed Impact

$$
I_i = w_i s_i e^{-\lambda \Delta t_i}
$$

Records are sorted newest-first ($\Delta t_i$ ascending) within each publisher $u$.

#### Phase 2 — Per-Source Echo-Chamber Penalty

Within each unique publisher $u \in \{1, \dots, U\}$, positive impacts $I_{u,k}^{+}$ and negative impacts $I_{u,k}^{-}$ are attenuated separately with harmonic diminishing returns controlled by $\beta \ge 0$:

$$
I_u = \sum_{k=0}^{m_u^{+} - 1} \frac{I_{u,k}^{+}}{1 + \beta k} + \sum_{k=0}^{m_u^{-} - 1} \frac{I_{u,k}^{-}}{1 + \beta k}
$$

$$
I_{\text{total}} = \sum_{u=1}^{U} I_u
$$

If $I_{\text{total}} = 0$, the model immediately returns $S_{\text{DCIM}} = 0$.

#### Phase 3 — Cross-Source Consensus Bonus

Let $U_{\text{agree}}$ be the number of unique publishers whose net impact sign matches the aggregate sign:

$$
U_{\text{agree}} = \sum_{u=1}^{U} \mathbf{1}\left[\operatorname{sign}(I_u) = \operatorname{sign}(I_{\text{total}})\right]
$$

When at least two distinct publishers cover the instrument ($U \ge 2$), the consensus multiplier is:

$$
C = 1 + \gamma \frac{U_{\text{agree}}}{U}
$$

For a single publisher ($U < 2$), no consensus bonus is applied ($C = 1$).

#### Phase 4 — Breaking-News Velocity Multiplier

Let $N_{\text{recent}}$ be the number of articles younger than `recent_window_hours` ($W_{\text{recent}}$):

$$
N_{\text{recent}} = \sum_{i=1}^{N} \mathbf{1}\left[\Delta t_i \le W_{\text{recent}}\right]
$$

$$
V = \frac{N_{\text{recent}}}{N + 1}, \qquad M_v = 1 + \delta V
$$

#### Phase 5 — Sensitivity Gain & Hyperbolic Squash

$$
S_{\text{DCIM}} = \operatorname{clip}\left(\tanh\left(\kappa \cdot C \cdot M_v \cdot I_{\text{total}}\right), -1, 1\right)
$$

### 3.3 Abnormal Volume / Attention Surge (`abnormal_volume`)

Direction is taken purely from decayed net sentiment, while magnitude measures excess coverage above the cross-sectional mean topic count $B$ across all active instruments in the window:

$$
\text{net} = \sum_{i=1}^{N} w_i s_i e^{-\lambda \Delta t_i}, \qquad \text{excess} = \max\left(0, \frac{N}{\max(B, 10^{-9})} - 1\right)
$$

$$
S_{\text{abnvol}} = \operatorname{clip}\left(\operatorname{sign}(\text{net}) \cdot \tanh(\kappa \cdot \text{excess}), -1, 1\right)
$$

Instruments with coverage at or below the cross-sectional average score `0.0`.

### 3.4 Configured A/B/n Variants (`configs/severity.yaml`)

| Variant | Model | Window | Half-Life | Beta | Gamma | Delta | Kappa | Recent Window | Role |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `baseline_16h` | `baseline` | 16h | 12h | — | — | — | 0.8 | — | Control baseline |
| `dcim_12h_fast` | `dcim` | 12h | 8h | 0.2 | 0.3 | 0.30 | 0.8 | 1.0h | Fast intraday momentum |
| `dcim_16h` | `dcim` | 16h | 12h | 0.2 | 0.3 | 0.25 | 0.7 | 1.5h | Primary balanced default |
| `dcim_24h_slow` | `dcim` | 24h | 16h | 0.2 | 0.3 | 0.20 | 0.6 | 2.0h | Slow information diffusion |
| `dcim_16h_consensus` | `dcim` | 16h | 12h | 0.2 | 0.6 | 0.20 | 0.7 | 1.5h | 2x cross-source consensus |
| `abnvol_16h` | `abnormal_volume` | 16h | 12h | — | — | — | 1.0 | — | Attention-surge benchmark |

---

## 4. Lower-Path Macro Clustering & Intensity

The **Lower Path** (`analytica_mercator.lower_path`) discovers market-wide narratives over the rolling `climate_window_hours` (24h) lookback without relying on ticker tags.

### 4.1 Semantic Embedding & Density Clustering

- Topics (`"<topic_name>. <topic_description>"`) are embedded with `text-embedding-3-small` (1536-dimensional vectors, cached in `FeatureStore`).
- `HDBSCAN(min_cluster_size=3, metric="euclidean")` partitions embeddings into dense narrative clusters; noise points (`cluster_id == -1`) are discarded.

### 4.2 Unsigned Macro Cluster Intensity (`MACRO_SEVERITY_REGISTRY`)

- **`count`**: raw topic count $M_c = |c|$.
- **`decayed_weighted`** (production default, $\tau_{\text{macro}} = 18\text{h}$):

$$
M_c = \sum_{i \in c} w_i e^{-\frac{\ln 2}{\tau_{\text{macro}}} \Delta t_i}
$$

Only clusters satisfying $M_c \ge \theta_{\text{macro}}$ (`severity_threshold = 2.0`) are summarized into `GlobalTrend` narratives.

### 4.3 Per-Instrument Macro Conviction

Let $\mathcal{C}_{\text{driver}}(j)$ be the set of macro clusters sharing at least one `topic_id` with instrument $j$, and $\mathcal{C}_{\text{all}}$ be the set of all active macro clusters.

- If direct driver clusters exist ($\mathcal{C}_{\text{driver}}(j) \neq \emptyset$):

$$
V_{\text{macro}}(j) = \sum_{c \in \mathcal{C}_{\text{driver}}(j)} M_c
$$

- Otherwise (diffuse macro mood fallback):

$$
V_{\text{macro}}(j) = \sum_{c \in \mathcal{C}_{\text{all}}} M_c
$$

Macro conviction is then squashed into $[0, 1]$ using `macro_conviction_scale` ($\sigma_{\text{macro}} = 4.0$):

$$
\text{conviction}_j = \tanh\left(\frac{V_{\text{macro}}(j)}{\sigma_{\text{macro}}}\right)
$$

---

## 5. Deterministic Signal Fusion & Macro Veto

`SignalGenerator` (`analytica_mercator.signal.signal_generator`) fuses upper-path severity $S \in [-1, 1]$ with lower-path `MacroOverlay` effects (`tailwind`, `headwind`, or `neutral`, with strength $r_j \in [0, 1]$).

### 5.1 Direction & Effective Alignment

- **Direction** is determined strictly by $\operatorname{sign}(S)$ (`UP` if $S > 0$, `DOWN` if $S < 0$, `NEUTRAL` if $S = 0$). **Macro context never flips signal direction.**
- **Effective alignment strength**:

$$
c_{\text{eff}} = r_j \cdot \text{conviction}_j
$$

- If the macro effect aligns with $\operatorname{sign}(S)$ (`UP` + `tailwind` or `DOWN` + `headwind`), then $c_{\text{agree}} = c_{\text{eff}}$ and $c_{\text{conflict}} = 0$.
- If the macro effect opposes $\operatorname{sign}(S)$, then $c_{\text{agree}} = 0$ and $c_{\text{conflict}} = c_{\text{eff}}$.
- If `MacroOverlay` is absent, topic-overlap coverage $|T_j \cap T_c| / |T_j|$ serves as fallback.

### 5.2 Confidence Modulation

$$
\text{conf} = \operatorname{clip}\left(|S| \cdot \max\left(0, 1 + \alpha_{\text{align}} c_{\text{agree}} - \alpha_{\text{conflict}} c_{\text{conflict}}\right), 0, 1\right)
$$

Production defaults (`configs/hyperparameters.yaml`): $\alpha_{\text{align}} = 0.25$ and $\alpha_{\text{conflict}} = 0.50$.

### 5.3 Actionability & Macro Veto Gating

1. **Neutral Gate**: if $|S| < \theta_{\text{neutral}}$ (`0.15`), the emitted signal is forced to `NEUTRAL`.
2. **Macro Veto**: if `macro_veto = true`, $c_{\text{conflict}} \ge 0.50$, and $|S| < 0.40$ (`veto_strength_cap`), the weak contrarian signal is gated to `NEUTRAL`. Strong company-specific catalysts ($|S| \ge 0.40$) override the macro veto.

---

## 6. Backtesting Execution & Position Sizing (`PyBrokerBacktester`)

### 6.1 Split & Dividend OHLC Adjustment

When `use_adjusted_close = true`, historical OHLC bars are scaled consistently using the adjustment ratio $f_t$:

$$
f_t = \frac{C_t^{\text{adj}}}{C_t}
$$

$$
O'_t = f_t O_t, \qquad H'_t = f_t H_t, \qquad L'_t = f_t L_t, \qquad C'_t = C_t^{\text{adj}}
$$

### 6.2 Point-in-Time (PIT) Survivorship Guard

For each bar $(s, t)$, `BacktestDataLoader` computes the binary membership flag $m_{s,t} \in \{0, 1\}$ (`in_index`) from Xfinlink constituent intervals $[t_{\text{added}}, t_{\text{removed}}]$. New entries are blocked whenever $m_{s,t} = 0$, and open positions are liquidated if a stock leaves the index.

### 6.3 Confidence Ranking & Target Position Weight

Qualifying signals ($\text{conf} \ge 0.15$) are ranked descending by `confidence` (eliminating alphabetical bias) and allocated a target portfolio weight:

- **Confidence sizing** (`position_sizing = "confidence"`):

$$
w_{\text{target}} = \min\left(w_{\max}, \frac{\text{conf}}{K_{\max}}\right)
$$

- **Equal sizing** (`position_sizing = "equal"`):

$$
w_{\text{target}} = \min\left(w_{\max}, \frac{1}{K_{\max}}\right)
$$

Production defaults (`configs/backtesting.yaml`): $K_{\max} = 10$ max positions, $w_{\max} = 0.15$ (15% single-name cap), `buy_delay = sell_delay = 1` bar (T+1 execution), `holding_period_bars = 2`, and `fee_mode = "order_percent"` with `fee_amount = 0.05` (5 bps per order).
