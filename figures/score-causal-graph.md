# Score-Level Token Causal Graph

This diagram follows the v3 token-level graph structure. The terminal target is the pruning/evidence score, not the answer.

```mermaid
flowchart LR
    Q["Q<br/>问题"] --> H["h_i^ell<br/>上下文化目标 token"]
    Vm["V_-i<br/>其余视觉 tokens"] --> H

    Q --> Sq["S_i^q<br/>问题相关响应"]
    H --> Sq

    Vm --> Cv["C_i^v<br/>结构支持响应"]
    H --> Cv

    Sq --> Rho["rho_i<br/>直接证据相关性"]
    Cv --> M["M_ji 或 c_i<br/>结构覆盖支持"]

    Rho --> Y["Y_i^score<br/>最终剪枝评分"]
    M --> Y
```
