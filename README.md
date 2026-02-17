# microGPT Study Notes

Studying [Karpathy's microGPT](https://karpathy.github.io/2026/02/12/microgpt/) — a 200-line, dependency-free GPT implementation in pure Python.

## What I Learned

- **Autograd from scratch**: How `Value` class implements automatic differentiation via computation graphs and the chain rule
- **Transformer internals**: Token/position embeddings → Multi-Head Attention → MLP → Output logits, traced with concrete numbers
- **Q, K, V differentiation**: They start identical but naturally diverge through structural asymmetry in the computation graph
- **Attention as weighted mixing**: `q·k → softmax → Σ(weight×v)` is just "find relevant tokens, then mix their information"
- **Multi-Head Attention**: Splitting dimensions across heads creates multiple independent "perspectives" on the same data
- **Residual connections**: Gradient highways that enable deep network training
- **KV Cache**: Why k and v grow during inference while q stays fixed — the root cause of context length limits
- **Training vs Inference**: Training changes parameters (backward); inference only computes q, k, v with fixed parameters
- **Backward propagation**: Topological sort → reverse traversal → chain rule, updating all 4,785 parameters
- **Scaling to modern GPT**: RoPE, GQA/MQA, SwiGLU, Mixed Precision, RLHF, and more

## Structure

This repo is an [Obsidian](https://obsidian.md/) vault with interlinked notes.

```
00-microGPT-학습노트.md    ← Map of Content (start here)
microgpt.py                ← Original 200-line source code by @karpathy
chapters/                  ← Chapter-by-chapter walkthrough
  01-Autograd.md
  02-Transformer.md
  03-Training-Loop.md
  04-Inference.md
deep-dives/                ← Deep dives from Q&A sessions
  QKV-분화.md
  Attention-계산과정.md
  변수-차원-총정리.md
  KV-Cache.md
  RoPE.md
  MQA-GQA.md
  Mixed-Precision.md
  ... and more
quiz/                      ← Self-assessment quizzes
  추론-퀴즈.md
```

## Source

- Blog post: https://karpathy.github.io/2026/02/12/microgpt/
- Original code: https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95

## Notes

All notes are written in Korean. The study was conducted as an interactive Q&A session, building understanding incrementally from basics to modern GPT improvements.
