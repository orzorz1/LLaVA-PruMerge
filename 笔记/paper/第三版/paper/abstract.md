\begin{abstract}
Large vision-language models process visual inputs as dense token sequences, which substantially increases inference cost when images are high-resolution or when multiple visual inputs are provided.
Recent visual token pruning methods reduce this cost by ranking image tokens with heuristic importance scores, such as attention magnitude, text-visual relevance, feature similarity, or redundancy measures.
However, ranking tokens independently can confuse visually salient but task-irrelevant regions with the compact set of evidence needed to answer the current question.
We argue that visual token pruning should be treated as question-conditioned evidence subset construction rather than saliency ranking.
To this end, we propose an evidence coverage token pruning framework that combines direct query-token relevance with query-guided token-token structural support.
The resulting exact coverage objective favors tokens that either directly align with the question or provide complementary visual context for question-relevant evidence, while assigning diminishing returns to redundant selections.
We further use background-normalized responses to calibrate query-derived relevance and query-guided coverage weights, and approximate the coverage objective with a coarse-to-fine efficient pruning strategy.
Theoretically, we show that the exact evidence coverage objective is monotone submodular, so exact greedy selection admits the standard approximation guarantee under a fixed token budget; we explicitly distinguish this local coverage guarantee from the MMR-style efficient surrogate and from any end-to-end hard-pruning loss guarantee.
The evaluation is designed to test accuracy-efficiency trade-offs, module ablations, and retained-evidence behavior on standard vision-language benchmarks, assessing whether evidence coverage provides a stronger pruning criterion than saliency-oriented token ranking.
\end{abstract}
