\appendix

\section{Proofs for Evidence Coverage}
\label{app:evidence-coverage}

This appendix provides the proof details for the layer-wise evidence coverage objective used in the method section.
The goal is to analyze the local subset-selection objective at the pruning layer, not to prove an end-to-end hard-pruning loss bound for the full VLM.

\subsection{Assumptions and Definitions}

At pruning layer $\ell$, let the visual token index set be

$$
\mathcal{N}=\{1,\ldots,n\}.
$$

The evidence coverage objective is

$$
F_\ell(S)
=
\sum_{i\in S}\rho_i
+
\lambda
\sum_{j=1}^{n}w_j\max_{i\in S}M_{ji},
\qquad
S\subseteq\mathcal{N}.
$$

We assume:

1. $\rho_i\ge 0$ for all $i\in\mathcal{N}$;
2. $M_{ji}\ge 0$ for all $j,i\in\mathcal{N}$;
3. $w_j\ge 0$ and $\sum_{j=1}^{n}w_j=1$;
4. $\lambda\ge 0$;
5. $\max_{i\in\varnothing}M_{ji}=0$.

These assumptions only concern the local selection utilities.
They do not require hard pruning to be differentiable, do not assume independent visual tokens, and do not impose a probabilistic model on the subsequent transformer layers.
The default construction used in the method satisfies these assumptions: $a_i$ is the head-averaged attention from question/text positions to visual token $i$, $r_i$ is the leave-one background-normalized query response, $\rho_i=\operatorname{softplus}(r_i/\eta)$, $w_j=\exp(r_j/\tau)/\sum_u\exp(r_u/\tau)$, and $M_{ji}$ is the visual-to-visual attention from token $j$ to token $i$.
Thus $\rho_i\ge0$, $w_j\ge0$, $\sum_jw_j=1$, and $M_{ji}\ge0$ hold by construction.
If a variant constructs $M$ from a signed similarity, it must apply a non-negative transform before the monotonicity and submodularity results below apply.

\subsection{Monotonicity}

\textbf{Proposition 1.}
Under the assumptions above, $F_\ell(S)$ is monotone: for any

$$
A\subseteq B\subseteq\mathcal{N},
$$

we have

$$
F_\ell(A)\le F_\ell(B).
$$

\textbf{Proof.}
Since $A\subseteq B$ and $\rho_i\ge0$,

$$
\sum_{i\in A}\rho_i\le \sum_{i\in B}\rho_i.
$$

For any fixed $j$, enlarging the maximization set from $A$ to $B$ cannot decrease the maximum:

$$
\max_{i\in A}M_{ji}\le \max_{i\in B}M_{ji}.
$$

Multiplying by $w_j\ge0$ and $\lambda\ge0$, summing over $j$, and adding the relevance term yields

$$
F_\ell(A)\le F_\ell(B).
$$

\subsection{Submodularity}

\textbf{Proposition 2.}
Under the assumptions above, $F_\ell(S)$ is submodular: for any

$$
A\subseteq B\subseteq\mathcal{N},
\qquad
x\in\mathcal{N}\setminus B,
$$

we have

$$
F_\ell(A\cup\{x\})-F_\ell(A)
\ge
F_\ell(B\cup\{x\})-F_\ell(B).
$$

\textbf{Proof.}
Let

$$
\Delta(x\mid S)=F_\ell(S\cup\{x\})-F_\ell(S)
$$

be the marginal gain.
The direct relevance term contributes $\rho_x$ regardless of $S$.
For the coverage term, define

$$
m_j(S)=\max_{i\in S}M_{ji}.
$$

Adding $x$ gives the incremental coverage

$$
m_j(S\cup\{x\})-m_j(S)
=
\left[M_{jx}-m_j(S)\right]_+.
$$

Since $A\subseteq B$, we have $m_j(A)\le m_j(B)$.
For any fixed $u$, the function $z\mapsto [u-z]_+$ is non-increasing in $z$, hence

$$
\left[M_{jx}-m_j(A)\right]_+
\ge
\left[M_{jx}-m_j(B)\right]_+.
$$

Multiplying by $w_j\ge0$, summing over $j$, multiplying by $\lambda\ge0$, and adding the same relevance gain $\rho_x$ yields

$$
\Delta(x\mid A)\ge \Delta(x\mid B).
$$

Thus $F_\ell$ is submodular.

\subsection{Exact Greedy Approximation}

\textbf{Theorem 1.}
Let

$$
S^\star=\operatorname*{arg\,max}_{|S|\le K}F_\ell(S)
$$

be the optimal evidence coverage set.
Let $S_g$ be the set returned by exact greedy marginal selection after $K$ steps.
Then

$$
F_\ell(S_g)\ge (1-1/e)F_\ell(S^\star).
$$

\textbf{Proof.}
Let $S_t$ be the greedy set after $t$ steps and let

$$
\mathrm{OPT}=F_\ell(S^\star).
$$

By monotonicity,

$$
F_\ell(S^\star)\le F_\ell(S_t\cup S^\star).
$$

By submodularity, adding elements of $S^\star\setminus S_t$ to $S_t$ gives total gain no larger than the sum of their marginal gains at $S_t$:

$$
F_\ell(S_t\cup S^\star)-F_\ell(S_t)
\le
\sum_{x\in S^\star\setminus S_t}\Delta(x\mid S_t).
$$

Therefore,

$$
\mathrm{OPT}-F_\ell(S_t)
\le
\sum_{x\in S^\star\setminus S_t}\Delta(x\mid S_t).
$$

Since $|S^\star|\le K$, at least one candidate has marginal gain at least

$$
\frac{\mathrm{OPT}-F_\ell(S_t)}{K}.
$$

The exact greedy step selects the maximum marginal gain, so

$$
F_\ell(S_{t+1})-F_\ell(S_t)
\ge
\frac{\mathrm{OPT}-F_\ell(S_t)}{K}.
$$

Let

$$
G_t=\mathrm{OPT}-F_\ell(S_t).
$$

Then

$$
G_{t+1}\le \left(1-\frac{1}{K}\right)G_t.
$$

After $K$ steps,

$$
G_K\le \left(1-\frac{1}{K}\right)^K\mathrm{OPT}\le e^{-1}\mathrm{OPT}.
$$

Thus

$$
F_\ell(S_g)=F_\ell(S_K)\ge (1-1/e)\mathrm{OPT}.
$$

\subsection{Conditional Approximate Greedy Bound}

Suppose an approximate selection rule chooses $\hat i_t$ at step $t$ such that

$$
\Delta(\hat i_t\mid S_{t-1})
\ge
\max_{i\notin S_{t-1}}\Delta(i\mid S_{t-1})
-
\varepsilon_t.
$$

Then the same recursion gives

$$
F_\ell(\hat S_K)
\ge
(1-1/e)F_\ell(S^\star)
-
\sum_{t=1}^{K}\varepsilon_t.
$$

This result is included for completeness and is conditional.
It does not prove that a specific MMR-style rule has small $\varepsilon_t$.
Therefore, the exact greedy rule carries the formal approximation guarantee, while the efficient MMR-style implementation must be tested empirically through ablation.

\subsection{Boundaries}

The analysis above does not claim:

1. a differentiable relaxation of hard token deletion;
2. a bound on final logit loss, cross-entropy, or VQA accuracy;
3. a counterfactual intervention or a true causal effect of a token on the final answer;
4. a guarantee for the MMR-style efficient surrogate unless its approximation error is bounded;
5. a complete model of cross-layer token evolution after pruning.

The theory supports a local selection principle: exact greedy selection is principled for the question-conditioned evidence coverage objective.
The effect of this local objective on end-to-end LVLM behavior is an empirical question addressed by the evaluation protocol.
