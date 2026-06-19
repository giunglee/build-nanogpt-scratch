# build-nanogpt-from-scratch

A from-scratch PyTorch implementation of GPT-2, following Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) and nanoGPT build sequence. The goal is to understand how a language model works end to end — attention, residuals, initialization, training — by implementing it myself.

**Author:** Giung Lee · Senior MLE (ex-TikTok) · [LinkedIn](https://www.linkedin.com/in/giunglee/)

---

## Why this repo

Large-scale recommendation systems taught me how to ship ML in production. This project is the complementary side: sitting with Karpathy's lectures and building a GPT-class model from the ground up — tensor shapes, forward passes, and training dynamics included.

It starts as a minimal GPT-2 and grows toward single-GPU training, distributed training (DDP), and evaluation on real data.

---

## What I'm building toward

- **GPT-2 architecture** — causal multi-head attention, LayerNorm, MLP, residual blocks, weight tying
- **Training loop** — AdamW, learning-rate schedule, gradient clipping
- **Scale** — multi-GPU DDP on cloud compute
- **Data & eval** — FineWeb tokenization pipeline, HellaSwag evaluation

---

## Architecture
tokens [B, T] → token + position embeddings [B, T, C] → transformer blocks (× L) → language model head logits [B, T, vocab_size]

---

## Background
Senior MLE with 9+ years across production ML and full-stack engineering. At TikTok, worked on large-scale recommendation: multi-task ranking, long-sequence modeling, graph signals, MMoE/MMCN, and uplift modeling — batch/stream pipelines and serving included.

---

## Getting started
```bash
git clone https://github.com/giunglee/build-nanogpt-from-scratch.git
cd build-nanogpt-from-scratch
# once dependencies are set up
uv run python sanity_check.py
```

---

## References
- [Karpathy — Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html)
- [Karpathy — nanoGPT](https://github.com/karpathy/nanoGPT)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [GPT-2: Language Models are Unsupervised Multitask Learners](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)