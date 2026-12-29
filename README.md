# SafeSpeech AI — Multi-Label Toxic Comment Detection

An end-to-end NLP & Deep Learning project comparing **classical machine learning**, **neural networks**, **recurrent deep learning**, and **transformer fine-tuning** for multi-label toxicity classification (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`).

---

## Project Overview

Online moderation requires detecting multiple overlapping forms of abusive language accurately while remaining robust to noise (URLs, IP addresses, repeated characters, obfuscated spellings). This notebook implements a reproducible 5-fold pipeline that works seamlessly on the full Jigsaw dataset or falls back to a built-in smoke-test sample for quick verification.

---

## Pipeline Architecture

1. **Environment & Reproducibility** — Hardware detection (CPU/CUDA), library versions, and deterministic random seeding.
2. **Data Loading & Preprocessing** — Regex cleaning preserving toxicity signals (`URL`, `IPADDR`, elongated character normalization) and `MultilabelStratifiedKFold` 5-fold splitting.
3. **Exploratory Data Analysis** — Length quantiles, duplicate & cross-fold leakage checks, label prevalence per fold, correlation heatmap, and word-count distribution.
4. **Baseline ML** — Combined Word (1–2) & Character (3–5) TF-IDF n-grams + One-vs-Rest Logistic Regression (`class_weight='balanced'`).
5. **Neural Network (PyTorch MLP)** — `TruncatedSVD` dimensionality reduction + MLP with BatchNorm, ReLU, Dropout, and `BCEWithLogitsLoss`.
6. **Deep Learning (BiGRU)** — Custom tokenization/vocabulary + Bidirectional GRU with concatenated average and max pooling and gradient clipping.
7. **Transformer Fine-Tuning** — `distilbert-base-uncased` multi-label classification via HuggingFace `Trainer` (with optional mixed-precision `fp16` on GPU).
8. **Comparison & Inference** — Side-by-side metric comparison (`Macro ROC-AUC`, `Micro F1@0.5`, `Hamming Loss`) and an interactive `predict_toxicity()` helper.

---

## Repository Structure

```text
├── SafeSpeech_AI_Pro.ipynb   # Main end-to-end Colab/Jupyter notebook
├── README.md                 # Project documentation
└── data/                     # Local parquet fold splits (generated at runtime)
