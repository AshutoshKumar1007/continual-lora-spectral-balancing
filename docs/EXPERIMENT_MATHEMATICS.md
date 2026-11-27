# Mathematical Formulation of Experiments

This document specifies the exact mathematical definitions, derivations, and numerical guarantees implemented in `spectral-forgetting-nlp`.

---

## 1. LoRA Parameterization & Continual Learning Paradigms

For a frozen pretrained linear transformation $W_0 \in \mathbb{R}^{m \times n}$, PEFT LoRA adds a rank-$r$ residual ($r \ll \min(m, n)$):
$$W = W_0 + \gamma \, B A, \qquad B \in \mathbb{R}^{m \times r}, \; A \in \mathbb{R}^{r \times n}, \; \gamma = \frac{\alpha}{r}$$
where in our standard T5-large configuration $r = 8$, $\alpha = 32$ ($\gamma = 4.0$), adapted over attention projections `{q, v}`.

Given a sequence of $T$ tasks $\{\mathcal{T}_0, \dots, \mathcal{T}_{T-1}\}$:

1. **Zero-Shot (`zeroshot`):** Parameters remain at $W_0$ ($B=0$), measuring initial accuracy $a_{0,j}^{\text{zs}}$.
2. **Independent Oracle (`oracle`):** Each task $t$ starts cleanly from $W_0$ with a fresh $(A_t, B_t)$ and yields single-task accuracy $a_t^{\text{oracle}}$.
3. **Sequential Fine-Tuning (`seqft`):** A single adapter $(A, B)$ is updated across all tasks with objective $\mathcal{L}_{\text{task}}^{(t)}(W_0 + \gamma B A)$. After task $t$, the cumulative adapter is $\Delta W_{\le t} = \gamma B^{(t)} A^{(t)}$ and the **task-$t$ increment** is:
   $$\delta W_t = \Delta W_{\le t} - \Delta W_{< t}, \qquad \operatorname{rank}(\delta W_t) \le 2r$$
4. **O-LoRA (`olora`):** Prior task adapters $\{(A_j, B_j)\}_{j < t}$ are **frozen** and accumulated into the effective base matrix $W_{\text{eff}}^{(t-1)} = W_0 + \sum_{j=0}^{t-1} \gamma B_j A_j$. Only $(A_t, B_t)$ is trained on task $t$, minimizing:
   $$\mathcal{L}_{\text{O-LoRA}}^{(t)} = \mathcal{L}_{\text{task}}^{(t)} + \lambda_{\text{orth}} \sum_{l} \sum_{j=0}^{t-1} \big\| A_{l}^{(t)} \big(A_{l}^{(j)}\big)^T \big\|_{*} + \lambda_{\ell_2} \sum_l \Big( \|A_l^{(t)}\|_F^2 + \|B_l^{(t)}\|_F^2 \Big)$$
   where $\|\cdot\|_{*}$ is selectable via `method.ortho_norm`: the **default `"l1"`** uses the entrywise $\ell_1$ norm $\sum_{ab} |(A_t A_j^T)_{ab}|$ to match the official `cmnfriend/O-LoRA` implementation; `"fro_sq"` uses the squared Frobenius form $\|A_t A_j^T\|_F^2$ as written in the O-LoRA paper. In PEFT row convention ($A \in \mathbb{R}^{r \times n}$), $A^{(t)} x$ projects inputs onto $\operatorname{row}(A^{(t)})$, so $A^{(t)} (A^{(j)})^T = 0$ enforces orthogonality between task input subspaces. With $\lambda_{\text{orth}} = 0.5$ this reproduces the official O-LoRA baseline scale.

**Prompt / label / scoring convention (all methods).** Every example is rendered text-to-text as `<instruction>\nOptions: <label_1>, …, <label_K>\nAnswer:` with the input block placed after the Option list so valid labels survive `max_length` truncation. Label surface forms are natural, spaced, punctuation-light strings (O-LoRA `labels.json`), e.g. `Science or Technology`, `Educational Institution`, `Not entailment`. Exact-match scoring normalizes both prediction and gold by lowercasing, mapping punctuation to spaces, and collapsing whitespace (`benchmark.normalize_answer`). This constrains the output set, lets vanilla (non-instruction-tuned) T5 produce a meaningful zero-shot baseline for FWT, and prevents label-format drift from being mis-scored as semantic forgetting.

---

## 2. Exact Rank-$r$ Thin QR+SVD Decomposition

Forming dense $\Delta W = \gamma B A \in \mathbb{R}^{m \times n}$ ($1024 \times 1024$) wastes $\mathcal{O}(mn \min(m,n))$ compute and introduces $\min(m,n) - r$ roundoff noise singular values ($\sim 10^{-7}$). Instead, `src/models/lora_utils.py` computes reduced QR factorizations:
$$\gamma B = Q_B R_B, \quad Q_B \in \mathbb{R}^{m \times r},\; R_B \in \mathbb{R}^{r \times r}$$
$$A^T = Q_A R_A, \quad Q_A \in \mathbb{R}^{n \times r},\; R_A \in \mathbb{R}^{r \times r}$$
Then compute the SVD of the tiny $r \times r$ core matrix $M = R_B R_A^T$:
$$M = U_M \Sigma V_M^T \implies U = Q_B U_M \in \mathbb{R}^{m \times r}, \quad V^T = V_M^T Q_A^T \in \mathbb{R}^{r \times n}$$
yielding $\Delta W = U \Sigma V^T$ exactly up to machine precision with singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r \ge 0$.

For SeqFT increments $\delta W_t = \gamma_c B_c A_c - \gamma_p B_p A_p$, the identical algorithm runs on the stacked rank-$2r$ factors:
$$\tilde{B} = \begin{bmatrix} \gamma_c B_c & -\gamma_p B_p \end{bmatrix} \in \mathbb{R}^{m \times 2r}, \qquad \tilde{A} = \begin{bmatrix} A_c \\ A_p \end{bmatrix} \in \mathbb{R}^{2r \times n}, \qquad \delta W_t = \tilde{B} \tilde{A}$$

---

## 3. Spectral Diagnostics & Cross-Task Subspace Geometry

Let singular energy weights be $p_i = \frac{\sigma_i^2}{\sum_{k=1}^r \sigma_k^2}$ (for nonzero $\Delta W$).

| Metric | Definition | Range & Interpretation |
|---|---|---|
| **SIR** | $\min\!\big(\frac{\sigma_1}{\max(\sigma_r, 10^{-8})},\, 10^8\big)$ | $1$: balanced; $10^8$: rank collapse |
| **Spectral Entropy** ($H$) | $-\sum_{i=1}^r p_i \log p_i$ | $[0, \log r]$; higher = more uniform |
| **Shannon Effective Rank** ($r_{\text{eff}}$) | $\exp(H)$ | $[1, r]$; effective active dimensions |
| **Rényi-2 Concentration ($\text{SCI}$)** | $\sum_{i=1}^r p_i^2$ | $[1/r, 1]$; $1/r$ = uniform, $1$ = rank-1 |
| **Rényi-2 Effective Rank** ($r_{\text{eff},2}$) | $1 / \text{SCI}$ | $[1, r]$; inverse participation ratio |
| **Top-$k$ Energy** ($E_k$) | $\sum_{i=1}^k p_i$ | $[k/r, 1]$; dominant mode concentration |

**Cross-Task Subspace Geometry** between task $s$ and task $t$ (evaluated on $\delta W_s, \delta W_t$):
- **Output Subspace Overlap ($U$):** $\operatorname{Overlap}_U(s, t) = \frac{1}{r}\| U_s^T U_t \|_F^2 \in [0, 1]$
- **Input Subspace Overlap ($V$):** $\operatorname{Overlap}_V(s, t) = \frac{1}{r}\| V_s^T V_t \|_F^2 \in [0, 1]$
- **Dominant Mode Alignment:** $\cos^2 \theta_1^{(U)} = (u_{s,1}^T u_{t,1})^2$ and $\cos^2 \theta_1^{(V)} = (v_{s,1}^T v_{t,1})^2$
- **Principal Angles & Grassmann Distance:** $\theta_i = \arccos(\sigma_i(U_s^T U_t))$, $d_G(U_s, U_t) = \sqrt{\sum_{i=1}^r \theta_i^2}$

**Centered Kernel Alignment (CKA)** on held-out task probe activations $X \in \mathbb{R}^{N \times d}$ (centered $\tilde{X} = X - \bar{X}$):
$$\operatorname{CKA}_{\text{lin}}(X_{\text{after } j}, X_{\text{after } t}) = \frac{\|\tilde{X}_j^T \tilde{X}_t\|_F^2}{\|\tilde{X}_j^T \tilde{X}_j\|_F \, \|\tilde{X}_t^T \tilde{X}_t\|_F} \in [0, 1]$$

---

## 4. Spectral Balancing Interventions (Phase 3)

### 4.1 Differentiable Rényi-2 Spectral Regularizer (`spectral_reg`)

Computing gradients through `svd(B A)` suffers from $\frac{1}{\sigma_i^2 - \sigma_j^2}$ singularities whenever singular values coalesce (including at $B=0$ initialization or near equilibrium). Instead, define the $r \times r$ Gram product:
$$G_B = B^T B \in \mathbb{R}^{r \times r}, \qquad G_A = A A^T \in \mathbb{R}^{r \times r}, \qquad M = G_B G_A$$
Notice that the eigenvalues of $M$ equal $\{\sigma_i^2(BA)\}_{i=1}^r$, because $\operatorname{spec}(G_B G_A) = \operatorname{spec}(B A A^T B^T) \setminus \{0\}$. Therefore:
$$\operatorname{tr}(M) = \sum_{i=1}^r \sigma_i^2, \qquad \operatorname{tr}(M^2) = \sum_{i=1}^r \sigma_i^4$$
We define the per-layer spectral balance penalty (with $\epsilon = 10^{-4}$):
$$\ell_{\text{spec}}(B, A) = \frac{\operatorname{tr}(M^2) - \frac{1}{r}\operatorname{tr}(M)^2}{\operatorname{tr}(M)^2 + \epsilon^2}$$
**Key mathematical properties:**
1. **Non-negativity & Exact Optimality:** By Cauchy-Schwarz, $r \sum_{i=1}^r \sigma_i^4 \ge (\sum_{i=1}^r \sigma_i^2)^2$, so $\ell_{\text{spec}} \ge 0$, with $\ell_{\text{spec}} = 0$ iff $\sigma_1 = \dots = \sigma_r$ (or $B=0$).
2. **Scale Invariance:** Multiplying $B A$ by $c > 0$ preserves $\ell_{\text{spec}}$ (in the regime $\operatorname{tr}(M) \gg \epsilon$), equalizing directional energy without shrinking update norm.
3. **Smoothness at $B=0$:** Near $B=0$, the numerator scales as $\mathcal{O}(\|B\|^4)$ while the denominator approaches $\epsilon^2 > 0$, giving zero gradient at initialization and no division-by-zero blowup.
4. **Complexity:** $\mathcal{O}(r^2(m + n) + r^3)$ per layer with zero eigendecomposition.

The combined Phase 3 training objective is:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{task}} + \mathcal{L}_{\text{O-LoRA}} + \lambda_{\text{spec}} \cdot \frac{1}{|L_{\text{target}}|} \sum_{l \in L_{\text{target}}} \ell_{\text{spec}}(B_l, A_l)$$

### 4.2 Discrete Rank-$r$ SVD Equalization (`post_equalize`)

Given rank-$r$ SVD $B A = U \operatorname{diag}(\sigma_1, \dots, \sigma_r) V^T$ with $\|\Delta W\|_F / \gamma = \sqrt{\sum \sigma_i^2}$, define target uniform singular value $\bar{\sigma} = \frac{1}{\sqrt{r}}\sqrt{\sum_{i=1}^r \sigma_i^2}$ and blended spectrum:
$$\sigma_i^{\text{new}} = \eta \Big((1 - \alpha_{\text{blend}})\sigma_i + \alpha_{\text{blend}} \bar{\sigma}\Big), \qquad \eta = \frac{\|\sigma\|_2}{\|(1 - \alpha_{\text{blend}})\sigma + \alpha_{\text{blend}}\bar{\sigma}\|_2}$$
and refactor symmetrically into exact rank-$r$ factors:
$$B_{\text{new}} = U \operatorname{diag}\!\big(\sqrt{\sigma^{\text{new}}}\big) \in \mathbb{R}^{m \times r}, \qquad A_{\text{new}} = \operatorname{diag}\!\big(\sqrt{\sigma^{\text{new}}}\big) V^T \in \mathbb{R}^{r \times n}$$
When applied mid-training, AdamW running moments on modified $(A, B)$ are cleared (`reset_optimizer_state=True`) to avoid basis mismatch.

---

## 5. Continual Learning & Statistical Evaluation Metrics

Given accuracy matrix $A \in \mathbb{R}^{T \times T}$ where $a_{i, j}$ is held-out accuracy on task $j$ after training through task $i$ ($0 \le i, j < T$):

- **Average Accuracy (AA):** $\frac{1}{T} \sum_{j=0}^{T-1} a_{T-1, j}$
- **Backward Transfer (BWT):** $\frac{1}{T-1} \sum_{j=0}^{T-2} (a_{T-1, j} - a_{j, j})$
- **Forward Transfer (FWT):** $\frac{1}{T-1} \sum_{j=1}^{T-1} (a_{j-1, j} - a_{0, j}^{\text{zs}})$
- **Plasticity Gap:** $\text{PG}_j = a_j^{\text{oracle}} - a_{j, j}$ (separates underfitting from forgetting)
- **Pairwise Interference ($j < t$):** $F_{j \to t} = a_{t-1, j} - a_{t, j}$

Hypothesis tests in Phase 2 pool all pairwise observations $\{(j, t, F_{j \to t})\}$ across methods, task orderings, and random seeds, evaluating Spearman rank correlation $\rho$ (with two-sided $p$-values) and standardized multi-metric OLS regression $R^2$ over $\{\text{SCI}, H, \operatorname{Overlap}_V, \operatorname{Overlap}_U, \cos^2 \theta_1^{(V)}\}$.
