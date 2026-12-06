# Knowledge base

The skills in this folder are distilled from the sources below. To let the agent consult the full texts, place your own copies in this folder (as `.txt` or `.pdf`). The orchestrator is instructed to open the mapped chapter for deep or contested questions and to name the chapter it used.

## Sources

| Short name | Work |
|---|---|
| ESL | Hastie, Tibshirani, Friedman, *The Elements of Statistical Learning*, 2nd ed. |
| UDL | Prince, *Understanding Deep Learning* |
| HOML | Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd ed. |
| DDIA | Kleppmann, *Designing Data-Intensive Applications* |
| ResNet | He, Zhang, Ren, Sun, *Deep Residual Learning for Image Recognition* (CVPR 2016) |
| Transformer | Vaswani et al., *Attention Is All You Need* (NIPS 2017) |
| BERT | Devlin, Chang, Lee, Toutanova, *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* (NAACL 2019) |

## Topic map

| Topic | Where to read | Skill |
|---|---|---|
| Project workflow, framing, test sets | HOML ch. 1–2, Appendix A | data-profiling, validation-design |
| Bias, variance, cross-validation, bootstrap | ESL ch. 7; UDL ch. 8 | validation-design |
| Curse of dimensionality | ESL ch. 2.5 | feature-engineering |
| Missing data | ESL ch. 9.6 | data-profiling, feature-engineering |
| Linear models, ridge, lasso | ESL ch. 3–4 | classical-modeling |
| Splines, kernels, additive models | ESL ch. 5–6, 9 | classical-modeling |
| Trees, boosting, random forests, ensembles | ESL ch. 9–10, 15–16; HOML ch. 6–7 | classical-modeling |
| Importance and partial dependence | ESL ch. 10.13, 15.3 | model-diagnostics, exploratory-analysis |
| SVMs, nearest neighbours | ESL ch. 12–13; HOML ch. 5 | classical-modeling |
| Clustering, PCA, unsupervised methods | ESL ch. 14; HOML ch. 8–9 | classical-modeling, exploratory-analysis |
| High-dimensional problems | ESL ch. 18 | classical-modeling |
| Loss functions | UDL ch. 5 | deep-learning |
| Optimization, backpropagation, initialization | UDL ch. 6–7; HOML ch. 10–11 | deep-learning |
| Regularization in deep networks | UDL ch. 9 | deep-learning |
| Convolutional and residual networks | UDL ch. 10–11; ResNet; HOML ch. 14 | deep-learning |
| Transformers and language models | UDL ch. 12; Transformer; BERT; HOML ch. 16 | deep-learning |
| Graph networks | UDL ch. 13 | deep-learning |
| Generative models (GAN, flows, VAE, diffusion) | UDL ch. 14–18; HOML ch. 17 | deep-learning |
| Reinforcement learning | UDL ch. 19; HOML ch. 18 | deep-learning |
| Why deep learning works; ethics | UDL ch. 20–21 | deep-learning, insight-reporting |
| Reliability, scalability, maintainability | DDIA ch. 1 | data-pipelines |
| Data models, storage, encoding | DDIA ch. 2–4 | data-pipelines |
| Replication, partitioning, transactions, consistency | DDIA ch. 5–9 | data-pipelines |
| Batch and stream processing | DDIA ch. 10–11 | data-pipelines |

## Coverage note

The skills were written from a full read of the three papers and the available HOML preview (contents, chapter 1, start of chapter 2), and from the tables of contents plus selected sections and chapter summaries of ESL, UDL and DDIA. Topics in the map that have no dedicated section in a skill (graph networks, generative models, reinforcement learning, transactions and consensus) are pointers for reading, not distilled guidance.

Skill files are stored under `.agents/skills/<skill-name>/SKILL.md`.
