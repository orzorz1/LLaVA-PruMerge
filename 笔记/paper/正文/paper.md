# Title

Evidence-Aware Visual Token Pruning for Efficient Vision-Language Models
Visual Token Pruning as Evidence Selection for Efficient Large Vision-Language Models

# Abstract

Large vision-language models (VLMs) process a large number of visual tokens, many of which are redundant for a given question and introduce unnecessary computation during inference. 
Existing visual token pruning methods typically rank tokens with a single proxy score, such as attention magnitude or feature norm, which often preserves visually salient regions rather than evidence necessary for answering. 
We argue that visual token pruning should be formulated as evidence selection: a token should be retained because it is necessary for answering, not merely because it is visually prominent. 
Based on this insight, we propose an evidence-aware visual token pruning method that estimates token necessity from two complementary perspectives: query-conditioned relevance captures tokens directly required by the question, while token-to-token structural support preserves context needed to form a coherent evidence chain. 
We further apply differential background subtraction to suppress spurious importance in both query-conditioned relevance and token-to-token structural support. 
Experiments on multiple benchmarks show that, under the same compression ratio, our method outperforms strong pruning baselines, demonstrating that evidence-aware token selection is a more effective objective than saliency-oriented pruning.


In this paper, we propose an evidence-aware visual token pruning framework for efficient large vision-language models, which aims at mitigating the heavy computational burden by discarding redundant visual information.
Existing methods typically rely on a single coarse proxy including attention magnitude or the norm of features for token ranking, making it difficult to distinguish task-essential evidence from visually salient but irrelevant regions. 
To address this, our method formulates the pruning task as an evidence selection problem, ensuring that tokens are retained based on evidential contributions to the response rather than superficial visual saliency. 
Specifically, our approach quantifies token importance through a dual-path synergy, including query-conditioned relevance to capture task-essential tokens and token-to-token structural support to maintain the contextual integrity of the underlying evidence chains. 
Furthermore, we incorporate a differential background subtraction mechanism to suppress task-irrelevant noise.  
We conduct extensive experiments on benchmarks, and experimental results validate that our method outperforms state-of-the-art pruning baselines. 


In this paper, we propose a visual token pruning framework for efficient large vision-language models, which aims at mitigating the heavy computational burden by discarding redundant visual information. Existing token pruning methods typically rely on a coarse proxy metric including attention magnitude or the norm of features for token ranking, making it difficult to distinguish task-essential evidence from visually salient but irrelevant regions. To address this issue, we formulates the visual token pruning task as an evidence selection problem, ensuring that tokens are retained based on evidential contributions to the response rather than superficial visual saliency. 
Specifically, our method quantifies token importance through a dual-path formulation, including query-conditioned relevance to capture task-essential tokens and token-to-token interaction to capture tokens consistently attended by other visual tokens.
Furthermore, we incorporate a differential background subtraction mechanism to suppress task-irrelevant noise.  
We evaluate our method on multiple benchmarks, including VQAv2, GQA, and TextVQA, where it consistently outperforms state-of-the-art pruning baselines under the same token budget. On VQAv2, our method uses only 10\% of the visual tokens while preserving 93.3\% of the unpruned performance.

to capture tokens repeatedly highlighted by visual-token interactions



oken-to-token structural support to retain tokens whose contextual associations exceed scene-level expectations, thereby preserving evidence chains rather than structurally prominent patches.

oken-to-token attention to keep tokens that receive more inter-token attention than they would without the query, filtering out tokens that are always heavily attended regardless of the question.


query-conditioned relevance to locate question-relevant targets, and token-to-token association to further retain the regions related to those targets.