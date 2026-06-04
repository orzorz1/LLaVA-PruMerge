\section{Introduction}

Large vision-language models (LVLMs) extend the capabilities of large language models (LLMs) to multimodal tasks by converting visual inputs into visual tokens that can be processed by the language model. With modality alignment and visual instruction tuning, this paradigm effectively reuses the language understanding and reasoning capabilities of pretrained LLMs without training a multimodal model from scratch. However, representing visual content as dense token sequences inevitably increases the input length processed by the language model. For high-resolution images, multi-image inputs, and video inputs, the visual token sequence can grow rapidly, substantially increasing inference cost. Crucially, recent studies have shown that long visual token sequences are not uniformly useful, as many tokens carry overlapping visual information or contribute little to the current reasoning process~\cite{chen2024fastv,shang2024llavaprumerge,zhang2025sparsevlm,kim2025dart}. This redundancy suggests that the full visual token sequence is not always necessary for many multimodal reasoning instances, making visual token reduction a direct route to efficient LVLM inference.

Recent visual token pruning methods reduce this cost by assigning an importance score to each visual token and preserving top-ranked tokens. 
FastV~\cite{chen2024fastv} prunes image tokens according to attention after early language-model layers, LLaVA-PruMerge~\cite{shang2024llavaprumerge} combines sparse CLS-to-patch attention with token merging, and SparseVLM~\cite{zhang2025sparsevlm} introduces text-guided progressive sparsification. 
Other methods refine the scoring or selection criterion with attention distribution fitting, visual-aware costs, positional-bias analysis, or duplication-aware selection~\cite{li2025fitprune,zhang2025topv,chen2025vispruner,kim2025dart}. 
These methods show that visual tokens contain substantial redundancy and can be reduced with limited performance degradation. 
However, they still largely rely on proxy signals such as attention magnitude, feature similarity, spatial prior, text-visual relevance, or pairwise redundancy, implicitly assuming that highly scored tokens are the tokens that should be retained.

We argue that this assumption is unreliable for multimodal reasoning: saliency is not necessarily evidence. 
A token may receive a high response because it corresponds to a visually dominant or frequently attended image region, while being irrelevant to the current question. 
Conversely, tokens corresponding to small objects, OCR regions, local attributes, counting cues, or spatial relations may be weak under generic saliency scores but become useful when combined with other visual cues. 
Moreover, token scores can be inflated by language priors, object co-occurrence, background prominence, or structural aggregation, causing pruning methods to preserve visually salient but weakly relevant tokens rather than answer-supporting evidence. 
Thus, the key challenge is not simply to keep the most salient visual tokens, but to construct a compact visual evidence subset that supports answering the given question.

To this end, we reformulate visual token pruning as question-conditioned evidence subset construction. 
Instead of asking which visual tokens look important under a proxy score, we ask which tokens provide evidence for the current question under a fixed token budget. 
We estimate token necessity from two complementary perspectives. 
Task-level necessity models query-to-token interaction, promoting tokens that are directly aligned with the question semantics even when they are not visually dominant. 
Structural necessity models token-to-token interaction, preserving tokens that form coherent visual context with candidate evidence and support relational or compositional reasoning. 
Together, these two views allow pruning to consider both direct question relevance and contextual evidence support.

We further design the selection process to avoid three common failure modes of proxy-based pruning. 
First, we use background-subtracted scoring to reduce spurious importance induced by visual prominence, structural aggregation, or language priors, so that token scores better reflect relative evidence contribution rather than raw response strength. 
Second, we introduce redundancy-aware selection because ranking and subset construction are different objectives: independent top-\(k\) selection may spend the budget on many similar tokens, whereas a compact evidence subset should prefer complementary visual cues. 
Third, we adopt a coarse-to-fine pruning strategy to mitigate premature hard selection. 
The first stage removes obviously irrelevant tokens with high recall, and the second stage refines the evidence subset after the remaining tokens have been re-contextualized in a cleaner visual context. 
This design enables moderately scored but complementary evidence tokens to be retained over redundant high-score tokens.

The contributions of this work are summarized as follows. 
First, we identify the limitation of proxy-based visual token pruning and formulate LVLM token reduction as question-conditioned evidence subset construction. 
Second, we propose a necessity-aware pruning framework that combines task-level query-token relevance, structural token-token support, and background-subtracted scoring to reduce spurious token importance. 
Third, we introduce redundancy-aware and coarse-to-fine token selection to build compact visual evidence subsets under fixed token budgets. 
Finally, we evaluate the proposed method on multiple LVLM benchmarks and analyze its accuracy-efficiency trade-off, ablation effects, and retained-token behavior.
