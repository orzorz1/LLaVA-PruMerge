\begin{abstract}
In this paper, we propose an efficient visual token pruning approach for vision-language models to mitigate their heavy computational overhead by eliminating redundant visual information.
While existing token pruning methods typically rely on heuristic metrics, such as attention magnitude or feature norms, for token ranking, they frequently confound visually salient yet task-irrelevant regions with truly essential information.
To address this limitation, we formulate visual token pruning as progressive counterfactual selection, which decouples cross-modal relevance from intra-modal redundancy for more reliable selection.
To be specific, we develop a coarse-to-fine selection framework that first evaluates cross-modal semantic correlation. 
By leveraging query-to-token counterfactual reasoning, our method identifies interest regions at a coarse granularity. 
Within these regions, we then perform fine-grained token-to-token interaction to evaluate intra-modal redundancy, thereby pruning redundant patches while preserving visual context. 
Furthermore, a differential background subtraction mechanism is incorporated to suppress spurious token responses induced by task-irrelevant visual saliency and language priors.
Extensive experiments on three benchmark datasets, including VQAv2, GQA, and TextVQA, demonstrate that our method achieves superior performance over state-of-the-arts under identical token budgets. Notably, on VQAv2, our approach retains only 10\% of the visual tokens while preserving 93.3\% of the unpruned performance.
\end{abstract}

