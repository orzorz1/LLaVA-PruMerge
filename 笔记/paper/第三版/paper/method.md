\section{Method}

We formulate visual token pruning as coverage subset selection on a question-conditioned evidence graph.
The method consists of three components that form a single logical chain.
Section~\ref{sec:evidence-graph} constructs the evidence graph from the pruning-layer attention and calibrates its node signal, separating question-specific evidence from the common-mode baseline (Proposition~\ref{prop:invariance}).
Section~\ref{sec:structural-centrality} calibrates the edge weights with the same operator, suppresses attention-sink artifacts, and aggregates the calibrated support into a question-guided structural centrality (Proposition~\ref{prop:commute}).
Section~\ref{sec:coverage-selection} defines a monotone submodular evidence coverage objective on the calibrated signals (Proposition~\ref{prop:submodular}) and analyzes a spectrum of selection rules, from top-$K$ ranking, which is exactly optimal for the modular relaxation (Proposition~\ref{prop:modular}), to exact greedy selection with the $(1-1/e)$ approximation guarantee (Theorem~\ref{thm:greedy}).
All proofs are given in the appendix.
Every quantity used below is read from the attention weights already computed by the forward pass at the pruning layer; the method introduces no additional parameters and no extra forward computation.

\subsection{Question-Conditioned Evidence Graph}
\label{sec:evidence-graph}

\textbf{Problem setup.}
Consider a VLM that performs visual token pruning at layer $\ell$ of the language model.
Let the visual token hidden states before pruning be
$$
H_\ell=\{h_i\}_{i=1}^{n},\qquad h_i\in\mathbb{R}^{d},
$$
where $n$ is the number of visual tokens and $d$ is the hidden dimension.
The text tokens of the current question occupy the position set $\mathcal{T}_Q$.
Given a budget $K\ll n$, pruning selects a retained set
$$
S\subseteq\{1,\ldots,n\},\qquad |S|\le K,
$$
and all visual tokens outside $S$ are removed from subsequent layers.

Most existing methods reduce this problem to independent ranking, $S=\operatorname{TopK}_i(s_i)$, where $s_i$ is a per-token importance score.
This reduction discards a key fact: the transformer at layer $\ell$ has already computed the pairwise relations among all tokens---the attention matrix is itself a graph.
Independent ranking reads only a one-dimensional marginal of this graph (the per-node question response) and throws away the entire relational structure, which produces the two systematic failures discussed in the introduction: redundancy among retained tokens, and loss of low-response tokens that structurally support the key evidence.

\textbf{Graph construction.}
We organize the pruning-layer information into an evidence graph
$$
\mathcal{G}_\ell=(\mathcal{V},\mathbf{W},a),
$$
whose three components are all read from the head-averaged attention $A_\ell$, where $A_\ell(p,q)$ denotes the attention weight from query position $p$ to key position $q$.

The node set $\mathcal{V}=\{1,\dots,n\}$ contains all visual tokens.

The node signal records the raw question-to-token response,
$$
a_i=\sum_{q\in\mathcal{T}_Q}A_\ell(q,i),
$$
i.e., the total attention that all question tokens allocate to visual token $i$.

The edge weights are the symmetrized visual-to-visual attention block,
$$
\mathbf{W}_{ji}=\tfrac12\big(A_\ell(j,i)+A_\ell(i,j)\big),\qquad i,j\in\mathcal{V},
$$
which measures the structural association strength between tokens $i$ and $j$.
The symmetrization is grounded in an architectural fact rather than a modeling convenience: in a causal decoder, visual tokens are flattened in raster order and constrained by the causal mask, so for any pair $i<j$ only $A_\ell(j,i)$ is computed while $A_\ell(i,j)$ is identically zero.
Each pair of patches is thus measured in exactly one direction, and that direction is determined by the arbitrary flattening convention rather than by any spatial semantics.
Symmetrization mirrors the single measured direction to the masked side, recovering the fact that spatial structural association between patches carries no intrinsic direction, and simultaneously corrects the positional artifact that earlier raster positions are attended by more queries.
We note that none of the formal results below requires the symmetry of the support matrix; only non-negativity is used.
The framework therefore instantiates directly with a directed support matrix in architectures that apply bidirectional attention to image tokens.

Finally, $a$ and $\mathbf{W}$ are taken from disjoint sub-blocks of the same attention tensor: $a$ from the text-query rows (how the question looks at the image) and $\mathbf{W}$ from the visual-query rows (how the image relates internally).
They are computed by different query vectors and measure two different relations, while sharing one forward pass, which is what makes the entire construction free of extra computation.

\subsection{Common-Mode Calibration and Structural Centrality}
\label{sec:structural-centrality}

\textbf{Calibrating the node signal.}
The raw response $a$ cannot serve directly as evidence strength, because it mixes a question-specific component with a component shared by the whole image: image-level saliency and systematic attention-allocation biases (e.g., the global baseline inflated by attention sinks) raise all responses simultaneously and carry no information about which token matters for the current question.
Decomposing $a$ into its mean component and its contrastive component,
$$
a=\bar a\,\mathbf{1}+(a-\bar a\,\mathbf{1}),\qquad \bar a=\frac1n\sum_{u=1}^n a_u,
$$
where $\mathbf{1}$ is the all-ones vector, we refer to the first term as the \emph{common-mode} component and the second as the \emph{differential} component that carries the question-specific evidence.
We define the common-mode calibration
$$
r_i=a_i-\frac{1}{n-1}\sum_{u\ne i}a_u,
$$
i.e., each token's response minus the average response of the remaining $n-1$ tokens.
This operator admits an exact algebraic characterization.

\newtheorem{proposition}{Proposition}
\begin{proposition}[Common-mode invariance]
\label{prop:invariance}
$r=\frac{n}{n-1}\big(I-\frac1n\mathbf{1}\mathbf{1}^{\!\top}\big)a$, i.e., $r$ is (up to a positive constant) the orthogonal projection of $a$ onto the zero-mean subspace.
Consequently, for any constant $\beta$, $r(a+\beta\mathbf{1})=r(a)$: the calibrated signal is exactly invariant to any common-mode drift of the baseline.
\end{proposition}

The calibrated signal is then standardized within the image and lifted to the two non-negative quantities used by the coverage objective:
$$
\sigma_r=\frac1n\sum_{u=1}^n|r_u|+\epsilon,
\qquad
z_i=\frac{r_i}{\sigma_r},
\qquad
\rho_i=\operatorname{softplus}(z_i),
\qquad
w_j=\frac{\exp(z_j)}{\sum_{u=1}^n\exp(z_u)},
$$
where $\sigma_r$ is the mean absolute magnitude of the calibrated signal (an image-adaptive scale), $\epsilon>0$ prevents division by zero, and $\operatorname{softplus}(x)=\log(1+e^{x})$ is a monotone non-negative map.
Here $\rho_i\ge0$ is the \emph{direct evidence strength} of token $i$, and $w$ is the \emph{coverage-demand distribution} ($w_j\ge0$, $\sum_j w_j=1$) that specifies which parts of the graph the current question needs to cover.
Because softmax is scale-sensitive, $\sigma_r$ acts as an adaptive temperature: $w$ sharpens when evidence concentrates on few tokens and flattens for global questions.

\textbf{Calibrating the edges.}
A token can be necessary not because of its own response but because it supports other key tokens.
To quantify this, we apply the same row-wise calibration to the edge weights, followed by the non-negative lift:
$$
M_{ji}=\operatorname{softplus}\Big(\mathbf{W}_{ji}-\frac{1}{n-1}\sum_{u\ne i}\mathbf{W}_{ju}\Big),
$$
where $M_{ji}\ge0$ is the \emph{net structural support} that token $i$ provides to position $j$.
The row-wise centering acts as a soft threshold that distinguishes two connection patterns.
Attention-sink rows---tokens that receive indiscriminately high attention from all positions because softmax must allocate its budget somewhere---fall to near zero after subtracting the row mean and are flattened by the softplus.
Selective structural support---rows that are strong only toward a few positions---remains significantly above the row mean and is preserved.
A single operator thus separates ``uniformly high'' from ``selectively high''.

\textbf{Question-guided structural centrality.}
Weighting the calibrated support by the coverage demand yields, for every candidate token, a scalar summary of how much it supports the question-attended regions:
$$
c_i=\sum_{j=1}^{n}w_j\,M_{ji}.
$$
The order of the two factors expresses ``locate, then cover'': $w$ specifies where the question is looking, and $M$ answers whether candidate $i$ provides above-common-mode support there.
Graph-theoretically, $c_i$ is the weighted degree centrality of node $i$ on the question-weighted graph, equivalently the readout at node $i$ of a one-step graph diffusion with source distribution $w$.
Its computation admits an exact simplification.

\begin{proposition}[Calibration-aggregation commutativity]
\label{prop:commute}
The common-mode calibration is a linear operator; hence row-wise calibrating $\mathbf{W}$ and then aggregating with $w$ equals aggregating first and then calibrating the resulting $n$-dimensional vector once (before the non-negative lift).
\end{proposition}

The latter form calibrates a single $n$-vector instead of an $n\times n$ matrix and is the formula used in our implementation; Proposition~\ref{prop:commute} certifies that this efficiency is an identity, not an approximation.

Combining the two pathways, the per-token score is
$$
Y_i=\rho_i+\lambda\,c_i,
$$
where $\lambda\ge0$ balances direct evidence against structural support.
In an OCR example, salient character patches score through $\rho$, while the adjacent stroke patches---low direct response but indispensable context---score through $c$: the support-loss failure is repaired at the scoring level.

\subsection{Evidence Coverage Objective and Budgeted Selection}
\label{sec:coverage-selection}

\textbf{The coverage objective.}
Per-token scores, however accurate, cannot express set-level interactions: if two high-score tokens cover the same region, the second should contribute less.
We therefore price the retained set directly with the \emph{evidence coverage objective}
$$
F(S)=\sum_{i\in S}\rho_i
+\lambda\sum_{j=1}^{n}w_j\max_{i\in S}M_{ji},
$$
with the convention $\max_{i\in\varnothing}M_{ji}=0$.
The first term accumulates the direct evidence carried by the set.
The second term is a facility-location coverage: the coverage of position $j$ is determined by the single strongest supporter within $S$, weighted by how much the question cares about $j$.
The maximum operator is the crux.
Once a region is covered by some retained token, adding a similar token barely increases the maximum, so its marginal gain vanishes---redundancy is automatically discounted.
Conversely, a token that is the unique supporter of an uncovered high-demand region enjoys a large marginal gain even if its own score is moderate---support is automatically preserved.
The two failures of independent ranking are eliminated by one operator, at the objective level rather than by post-hoc heuristics.
The ideal evidence coverage subset is
$$
S^\star=\operatorname*{arg\,max}_{|S|\le K}F(S).
$$

\begin{proposition}[Monotone submodularity]
\label{prop:submodular}
If $\rho_i\ge0$, $M_{ji}\ge0$, $w_j\ge0$, and $\lambda\ge0$, then $F$ is monotone non-decreasing and submodular: for any $A\subseteq B$ and $x\notin B$, $F(A\cup\{x\})-F(A)\ge F(B\cup\{x\})-F(B)$.
\end{proposition}

The premises of Proposition~\ref{prop:submodular} are exactly the non-negativity conditions guaranteed by construction through the calibration chain of Section~\ref{sec:structural-centrality}; no additional assumption is imposed at selection time.

\textbf{A spectrum of selection rules.}
Maximizing a submodular function under a cardinality constraint is NP-hard, so we analyze a spectrum of three selection rules that share the same calibrated signals $(\rho,w,M)$ and differ only in how deeply they process the set-level coupling.

\emph{Tier 1: top-$K$ on the modular relaxation.}
Ignoring the coverage coupling reduces the objective to the modular function $G(S)=\sum_{i\in S}Y_i$, for which ranking is not a heuristic but an exact optimizer.

\begin{proposition}[Modular optimality]
\label{prop:modular}
Under $|S|\le K$, the set of the $K$ largest $Y_i$ is a global maximizer of $G$.
\end{proposition}

Proposition~\ref{prop:modular} gives the deployed ranking rule a precise theoretical identity: top-$K$ is exactly optimal for its own, simpler target; what it does not model is the redundancy discount of the coverage term.

\emph{Tier 2: MMR surrogate.}
An intermediate rule approximates the coverage discount by feature similarity, selecting at step $t$
$$
i_t=\operatorname*{arg\,max}_{i\notin S_{t-1}}
\Big[\,Y_i-\gamma\max_{u\in S_{t-1}}\operatorname{sim}(h_i,h_u)\Big],
$$
where $\operatorname{sim}(\cdot,\cdot)$ is the cosine similarity of hidden states clipped at zero and $\gamma\ge0$ controls the redundancy penalty.
This rule retains the similar-then-discount mechanism at $O(n)$ update cost per step, but its stepwise objective is not the marginal gain of $F$, so it does not inherit the guarantee below.

\emph{Tier 3: exact greedy.}
The standard greedy algorithm starts from $S_0=\varnothing$ and adds at each step the token with the largest true marginal gain, which has the closed form
$$
\Delta(i\mid S)=\rho_i+\lambda\sum_{j=1}^{n}w_j\big[M_{ji}-m_j(S)\big]_+,
\qquad
m_j(S)=\max_{u\in S}M_{ju},
$$
where $[x]_+=\max(x,0)$ and $m_j(S)$ is the current coverage level of position $j$.
A candidate is rewarded only for its contribution to the not-yet-covered demand.
The implementation maintains the coverage vector $m\in\mathbb{R}^n$, computes $\Delta$ for all candidates in vectorized form, selects the maximizer $i_t$, and updates $m_j\leftarrow\max(m_j,M_{j,i_t})$.
Note that $\Delta(i\mid\varnothing)=Y_i$: greedy's first step coincides with the top-scored token, and the tiers diverge only from the second token onward.

\newtheorem{theorem}{Theorem}
\begin{theorem}[Greedy approximation guarantee]
\label{thm:greedy}
For the non-negative, monotone, submodular $F$ with $F(\varnothing)=0$, the $K$-step greedy output $S_K$ satisfies
$$
F(S_K)\ \ge\ \Big(1-\frac{1}{e}\Big)\max_{|S|\le K}F(S).
$$
\end{theorem}

\textbf{Complexity.}
Each greedy round costs $O(n^2)$ and there are $K$ rounds, totaling $O(n^2K)$.
For $n=576$ and $K=144$ this is about $5\times10^{7}$ multiply-adds, below $5\%$ of a single attention layer's forward computation at the pruning layer ($n^2d\approx1.4\times10^{9}$).
Exact greedy is therefore a deployable option rather than an analysis-only construct.

\textbf{Layer-wise deployment.}
The coverage formulation is local to one pruning layer, while token importance evolves across layers.
To avoid premature hard decisions, we deploy the selection in a coarse-to-fine manner: an early layer $\ell_1$ retains a high-recall candidate set of size $K_1=\lceil\sqrt{nK}\rceil$ to remove clearly irrelevant tokens; the survivors are re-contextualized through subsequent layers; a later layer $\ell_2$ re-estimates the calibrated signals and performs the final selection under budget $K$.

\textbf{Scope of the guarantees.}
Each formal result above is attributed to the exact object it describes: Proposition~\ref{prop:invariance} to the calibration operator, Proposition~\ref{prop:commute} to the implementation identity, Proposition~\ref{prop:submodular} and Theorem~\ref{thm:greedy} to the coverage objective and its exact greedy optimizer, and Proposition~\ref{prop:modular} to the modular relaxation optimized by top-$K$.
None of these results is claimed to bound end-to-end answer accuracy; the relation between the pruning-layer proxy and downstream performance is established empirically.
The three tiers share one set of signals and form a natural ablation axis---opening the set-level coupling step by step from top-$K$ through MMR to exact greedy measures the empirical value of the coverage mechanism.
