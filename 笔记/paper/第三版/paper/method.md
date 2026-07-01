\section{Method}

\subsection{Overview}

We propose an evidence coverage pruning framework for efficient vision-language inference.
The method is designed around one principle: under a fixed token budget, the retained visual tokens should form a compact evidence subset for the current question rather than a list of independently salient patches.
Given the hidden visual tokens at a pruning layer, the framework first estimates direct query-token relevance, then uses this relevance to guide token-token structural coverage, and finally selects a low-redundancy subset through a coarse-to-fine pruning process.

The section is organized as follows.
Section~\ref{sec:evidence-objective} formulates visual token pruning as question-conditioned evidence coverage.
Section~\ref{sec:coverage-greedy} presents the exact greedy optimizer and its discrete optimization property.
Section~\ref{sec:efficient-implementation} describes the efficient scoring and redundancy-aware selection used in practice.
Section~\ref{sec:background-normalization} introduces background-normalized evidence scores.
Section~\ref{sec:coarse-to-fine} describes the coarse-to-fine layer-wise pruning strategy.
Section~\ref{sec:complexity} summarizes complexity, implementation variants, and the scope of the theory.

\subsection{Visual Token Pruning as Evidence Coverage}
\label{sec:evidence-objective}

Consider a VLM that performs visual token pruning at layer $\ell$.
Let the visual token representations before pruning be

$$
H_\ell=\{h_i\}_{i=1}^{n},\qquad h_i\in\mathbb{R}^d,
$$

where $n$ is the number of visual tokens.
Given a token budget $K\ll n$, pruning selects a subset

$$
S\subseteq \{1,\ldots,n\},\qquad |S|\le K.
$$

Most existing pruning methods reduce this problem to independent token ranking:

$$
S=\operatorname{TopK}_{i}(s_i),
$$

where $s_i$ is an importance score derived from attention, feature norm, similarity, or another proxy.
This ranking view is efficient, but it does not explicitly ask whether the selected set covers the evidence needed by the current question.
It may spend the budget on multiple similar high-response patches while missing lower-response contextual tokens that support OCR, relations, counting, or local attributes.

We instead define a question-conditioned evidence coverage objective with explicit non-negative utilities.
Let $A_\ell$ denote the head-averaged attention matrix at the pruning layer, let $\mathcal{I}$ be the visual-token positions, and let $\mathcal{T}_Q$ be the question/text positions available before pruning.
For the $i$-th visual token, the default raw query-conditioned response is

$$
a_i=\frac{1}{|\mathcal{T}_Q|}
\sum_{q\in\mathcal{T}_Q} A_\ell(q,i).
$$

If an implementation exposes only one query row for pruning, $\mathcal{T}_Q$ contains that row.
To reduce shared image-level saliency and scale effects, we compute a leave-one background-normalized response

$$
r_i
=
a_i-\frac{1}{n-1}\sum_{u\ne i}a_u.
$$

The signed value $r_i$ measures how much token $i$ stands out relative to the other visual tokens in the same image.
Because the monotone coverage objective requires non-negative direct relevance, the default implementation maps this signed response through a monotone non-negative calibration:

$$
\rho_i=\phi(r_i),
\qquad
\phi(r)=\operatorname{softplus}(r/\eta),
$$

where $\eta$ is the mean absolute value of $\{r_i\}_{i=1}^{n}$ plus a small numerical constant.
This choice preserves the ordering induced by $r_i$ while avoiding a hard zeroing of below-average tokens.
Let

$$
M_{ji}\ge 0
$$

denote the structural support provided by token $h_i$ to token $h_j$.
By default, $M$ is the visual-to-visual block of $A_\ell$:

$$
M_{ji}=A_\ell(j,i),\qquad j,i\in\mathcal{I},
$$

which is non-negative by construction.
We use this attention block as a non-negative structural proxy, not as a causal, symmetric, or ground-truth spatial relation; in implementation, the self-diagonal is excluded from redundancy computation and causal-mask effects are handled by using the available attention entries at the pruning layer.
If a variant uses cosine similarity instead, it must use a non-negative transform such as $\max(\operatorname{cos}(h_j,h_i),0)$ or $(\operatorname{cos}(h_j,h_i)+1)/2$; otherwise the monotone submodular analysis does not apply.

To make structural support question-conditioned, we weight each visual token according to the signed background-normalized response:

$$
w_j=\frac{\exp(r_j/\tau)}
{\sum_{u=1}^{n}\exp(r_u/\tau)},
$$

where $\tau>0$ is a temperature, set to $\tau=1$ unless otherwise specified.
A token with larger $w_j$ is more likely to represent candidate evidence for the current question, and therefore its surrounding visual support receives more weight during subset construction.

We define the layer-wise evidence coverage objective as

$$
F_\ell(S)
=
\sum_{i\in S}\rho_i
+
\lambda
\sum_{j=1}^{n} w_j \max_{i\in S}M_{ji},
$$

where $\lambda\ge 0$ balances direct relevance and structural coverage, and $\max_{i\in S}M_{ji}=0$ when $S=\varnothing$.
The first term preserves tokens directly aligned with the question.
The second term encourages the retained set to cover attention-derived support for question-relevant tokens.
The maximum operation is important: once a support pattern is already covered by one retained token under the proxy matrix $M$, selecting another similar token gives little additional coverage in the exact objective.
Thus, the exact objective is designed to discourage redundant selections and favor complementary visual evidence.

The ideal evidence-aware selection problem is

$$
S^\star
=
\operatorname*{arg\,max}_{S\subseteq\{1,\ldots,n\},\, |S|\le K}
F_\ell(S).
$$

This objective is a local proxy defined at the pruning layer.
It is not claimed to be exactly equivalent to the final hard-pruning loss of the full VLM.
Its role is to provide a principled and computable selection criterion that captures the paper's central design goal: retain question-conditioned evidence coverage under a token budget.

\subsection{Exact Greedy Evidence Coverage}
\label{sec:coverage-greedy}

The evidence coverage objective has a useful discrete optimization structure.
Under the non-negativity conditions $\rho_i\ge0$, $M_{ji}\ge0$, $w_j\ge0$, and $\lambda\ge0$, $F_\ell(S)$ is monotone and submodular.
Monotonicity follows because adding a token cannot decrease either direct relevance or non-negative coverage.
Submodularity follows from diminishing returns: the more visual structure has already been covered by the current set, the smaller the additional coverage contributed by a new token.

The exact greedy optimizer selects the token with the largest marginal gain:

$$
i_t
=
\operatorname*{arg\,max}_{i\notin S_{t-1}}
\Delta(i\mid S_{t-1}),
$$

where

$$
\Delta(i\mid S)
=
F_\ell(S\cup\{i\})-F_\ell(S).
$$

By expanding $F_\ell$, the marginal gain has the closed form

$$
\Delta(i\mid S)
=
\rho_i
+
\lambda
\sum_{j=1}^{n}w_j
\left[
M_{ji}-\max_{u\in S}M_{ju}
\right]_+,
$$

where $[x]_+=\max(x,0)$.
This formula makes the evidence coverage behavior explicit.
A new token receives direct relevance reward through $\rho_i$, but its structural reward depends only on the support not already covered by $S$.
If a token is similar to already selected evidence, its marginal structural gain is reduced.
If a token has moderate direct relevance but covers an uncovered visual context around question-relevant tokens, it can still obtain a positive marginal gain.

\textbf{Algorithm 1: Exact evidence greedy.}
The exact optimizer initializes $S_0=\varnothing$ and $m_j(S_0)=0$ for all visual tokens $j$.
At step $t$, it computes $\Delta(i\mid S_{t-1})$ for every unselected token $i$, selects the token $i_t$ with the largest marginal gain, updates $S_t=S_{t-1}\cup\{i_t\}$, and refreshes each coverage state by $m_j(S_t)=\max\{m_j(S_{t-1}),M_{ji_t}\}$.
After $K$ steps, it returns $S_g=S_K$.
This procedure is the algorithm analyzed by the submodular guarantee below.

Let $S_g$ be the set selected by this exact greedy procedure after $K$ steps.
By the standard result for monotone submodular maximization under a cardinality constraint,

$$
F_\ell(S_g)\ge (1-1/e)F_\ell(S^\star).
$$

This guarantee is deliberately local: it applies to the evidence coverage objective at the pruning layer and to exact greedy marginal selection.
It should not be read as an end-to-end guarantee on final VQA accuracy or hard-pruning loss.
Those quantities are evaluated empirically.

\subsection{Efficient Scoring and Redundancy-Aware Selection}
\label{sec:efficient-implementation}

Computing the exact greedy marginal gain at every selection step requires maintaining the coverage state for all visual tokens.
For efficient inference, we use a lightweight approximation that separates initial evidence scoring from redundancy-aware selection.
When $S=\varnothing$, the exact marginal gain reduces to

$$
\Delta(i\mid \varnothing)
=
\rho_i
+
\lambda
\sum_{j=1}^{n}w_jM_{ji}.
$$

We therefore define a single-token evidence score

$$
s_i=\rho_i+\lambda c_i,
\qquad
c_i=\sum_{j=1}^{n}w_jM_{ji}.
$$

The score $s_i$ approximates the initial marginal utility of token $i$.
The term $\rho_i$ captures direct query-token evidence relevance, while $c_i$ captures query-guided token-token structural support.
This decomposition also clarifies why the method can retain tokens that are not directly high-response: a token with small $\rho_i$ can still be valuable if it strongly supports high-weight question-relevant tokens through $M_{ji}$.

To approximate the diminishing-return effect of the coverage objective without explicitly updating all coverage states, we apply an MMR-style redundancy penalty during selection:

$$
i_t
=
\operatorname*{arg\,max}_{i\notin S_{t-1}}
\left[
s_i
-
\gamma
\max_{u\in S_{t-1}}\operatorname{sim}(h_i,h_u)
\right],
$$

where $\gamma\ge0$ controls redundancy suppression.
The similarity penalty is an empirical surrogate for the coverage term

$$
\sum_{j=1}^{n}w_j
\left[
M_{ji}-\max_{u\in S_{t-1}}M_{ju}
\right]_+.
$$

It reduces the chance of repeatedly selecting visually similar tokens, but this surrogate rule is not covered by the exact greedy approximation theorem.
In the default implementation, $\operatorname{sim}(h_i,h_u)$ is clipped cosine similarity, $\max(\operatorname{cos}(h_i,h_u),0)$.
If an implementation uses exact marginal gains, it directly enjoys the submodular greedy guarantee above.
If it uses the efficient MMR-style rule, the theoretical guarantee becomes conditional on the approximation error of the surrogate, and this paper does not prove that the MMR approximation error is small.
The evaluation protocol therefore compares exact greedy, MMR-style selection, and vanilla top-$K$ selection to test the practical value of the efficient rule.

\textbf{Algorithm 2: Efficient evidence surrogate.}
The efficient rule first computes $r_i$, $\rho_i$, $w_i$, and $c_i$ for all visual tokens, then forms $s_i=\rho_i+\lambda c_i$.
It initializes $S_0=\varnothing$.
At step $t$, it selects the unselected token maximizing $s_i-\gamma\max_{u\in S_{t-1}}\operatorname{sim}(h_i,h_u)$, with the redundancy term set to zero when $S_{t-1}$ is empty.
After $K$ steps, it returns the selected set.
This rule is the deployed low-cost surrogate; its role is to approximate the evidence coverage principle under inference constraints, not to replace the exact greedy theorem.

\subsection{Background-Normalized Evidence Responses}
\label{sec:background-normalization}

Raw query-derived responses may contain shared background effects caused by visual saliency, structural aggregation, or layer-wise scale variation.
We use background normalization as a score calibration mechanism before constructing $\rho_i$ and the query-guided weights $w_j$.
For a raw query response $a_i$, define the image-level mean

$$
\bar a=\frac{1}{n}\sum_{j=1}^{n}a_j.
$$

A centered response is

$$
r_i=a_i-\bar a.
$$

The leave-one version is

$$
r_i^{\mathrm{loo}}
=
a_i-\frac{1}{n-1}\sum_{j\ne i}a_j
=
\frac{n}{n-1}(a_i-\bar a).
$$

Thus, leave-one background subtraction is a positive rescaling of mean centering and does not change the ordering within a single branch.
Its role is not to prove a causal effect of a token on the final answer.
Instead, it removes shared additive offsets and stabilizes the scale of responses before combining query relevance and structural support.

To satisfy the non-negativity required by the coverage objective, we map the normalized response into a non-negative relevance score:

$$
\rho_i=\phi(r_i),
$$

where the default calibration is $\phi(r)=\operatorname{softplus}(r/\eta)$.
This default keeps below-background tokens at small but non-zero direct relevance, rather than destructively truncating them.
ReLU, min-shift normalization, or naturally non-negative attention responses are treated as implementation variants.
If a variant gives $\rho_i=0$, the token is not permanently excluded: it can still be selected through the structural coverage term if it provides strong support for high-weight question-relevant tokens.
Similarly, the structural matrix $M$ is constructed as a non-negative support matrix, using attention weights or non-negative similarity transformations.
This makes the assumptions used by the submodular analysis explicit and aligned with the implementation.

\subsection{Coarse-to-Fine Layer-Wise Pruning}
\label{sec:coarse-to-fine}

The coverage formulation is local to a pruning layer, but visual token importance can evolve across layers.
To reduce premature hard decisions, we apply pruning in a coarse-to-fine manner.
At an early pruning layer $\ell_1$, the method keeps a relatively large candidate set to remove clearly irrelevant visual tokens while maintaining high recall of possible evidence.
The retained tokens then continue through subsequent transformer layers, where their representations are re-contextualized in a cleaner visual context.
At a later layer $\ell_2>\ell_1$, the method re-estimates evidence scores and performs a finer selection under the final token budget.
Unless otherwise specified, the second stage is placed two layers after the first stage.
For an original visual-token length $n$ and final budget $K$, the first-stage candidate budget is

$$
K_1=\left\lceil \sqrt{nK}\right\rceil,
$$

and the second-stage budget is $K_2=K$.
This two-stage design is not a theoretical proof of cross-layer optimality.
Rather, it is an engineering mechanism that addresses the myopic nature of layer-wise selection.
The first stage reduces computation without aggressively committing to a tiny subset, while the second stage allows token-token relations to be updated before final pruning.
The evaluation protocol includes comparisons among single-stage pruning, two-stage pruning, different pruning layers, and different stage gaps.

Overall, the proposed method is a practical implementation of the evidence coverage principle.
The theory justifies the local discrete objective and exact greedy optimizer; the efficient scoring, MMR-style redundancy control, background normalization, and coarse-to-fine scheduling are implementation choices designed to approximate this objective under realistic inference constraints.

\subsection{Complexity, Variants, and Scope}
\label{sec:complexity}

The exact greedy optimizer provides the cleanest connection to the evidence coverage objective, but it requires updating the coverage state for all candidate tokens during each selection step.
For an image with $n$ visual tokens and budget $K$, exact marginal selection requires maintaining terms of the form

$$
\max_{u\in S}M_{ju},\qquad j=1,\ldots,n,
$$

and evaluating candidate gains across the remaining tokens.
With a precomputed support matrix $M$, a straightforward implementation costs $O(Kn^2)$ because each of the $K$ steps evaluates coverage gains for up to $n$ candidates over $n$ covered objects.
Maintaining the current coverage vector $m_j(S)=\max_{u\in S}M_{ju}$ reduces repeated state construction but still leaves exact greedy heavier than a single ranking pass.
This is feasible for analysis and ablation, but it can add overhead during deployment.
The efficient implementation therefore uses the initial evidence score $s_i=\rho_i+\lambda c_i$ and an MMR-style redundancy penalty, which avoids explicitly updating all coverage values at every step.
This design keeps the method training-free and compatible with existing LVLM inference code.

The evaluation separates three variants.
The exact greedy variant tests whether the proposed evidence coverage objective itself is useful.
The efficient MMR-style variant tests whether the objective can be approximated with acceptable runtime overhead.
Vanilla top-$K$ selection tests whether the benefit comes from evidence scoring alone or from redundancy-aware subset construction.
These variants are important because the theoretical approximation guarantee applies to exact greedy selection over $F_\ell(S)$, while the deployed MMR-style rule is an empirical surrogate.

The theory in this section has a deliberately limited scope.
It does not assume that hard pruning is differentiable with respect to a continuous mask, and it does not provide a bound on final cross-entropy loss, answer logit margin, or VQA accuracy.
It also does not model the complete cross-layer evolution of token representations after pruning.
Instead, it formalizes a local decision principle at the pruning layer: retain a compact, question-conditioned, low-redundancy evidence subset.
The connection between this local principle and end-to-end performance is tested through accuracy-efficiency curves, module ablations, retained-token visualizations, and evidence-alignment analyses.

\subsection{Appendix Roadmap}

The full proof of monotonicity, submodularity, the exact greedy approximation guarantee, and the conditional approximate greedy guarantee is provided in the appendix.
The appendix also states the boundaries of the theory: it does not assume differentiability of hard pruning, does not require independent visual tokens, does not claim a true causal effect on final logits, and does not guarantee final accuracy directly.
These boundaries are intentional, since the paper uses the theory to define and analyze a local evidence selection principle, while the evaluation protocol tests its end-to-end effect.
