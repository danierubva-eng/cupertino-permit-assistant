
***

# Cupertino Permit Compliance Assistant: Edge-ML with LittleBit-2 & E-Means

A hybrid RAG agent for municipal zoning compliance that runs **Samsung’s LittleBit-2 sub-1-bit quantization** and **Meta’s e-means hierarchical retrieval** entirely on a free-tier NVIDIA T4 GPU (15 GB VRAM).

This project demonstrates that state-of-the-art legal compliance agents can be deployed on consumer-grade and edge hardware without sacrificing architectural sophistication.

## Architecture Overview

```
User Query → Deterministic Math Engine → Meta E-Means Retrieval → LittleBit-2 Synthesizer → Audit Report
                  (Python)              (Hierarchical FAISS)      (0.5-bit Qwen2.5-0.5B)
```

| Component | Technology | Purpose |
|---|---|---|
| **Foundation Model** | Qwen2.5-0.5B-Instruct | Base LLM for structured report synthesis |
| **Quantization** | Samsung LittleBit-2 (ICML 2026) | Sub-1-bit compression via Joint-ITQ + binary latent factorization |
| **Retrieval** | Meta E-Means (FAISS 1.16.0) | EMA-based hierarchical clustering for precedent routing |
| **Training** | Knowledge Distillation (KD) | Dense FP16 teacher → sub-1-bit student with KL + L2L-MSE loss |
| **Hardware Target** | NVIDIA T4 (15 GB VRAM) | Free Colab / Kaggle compatible |

## Key Technical Achievements

- **Sub-1-Bit QAT on Consumer Hardware**: Successfully ran Samsung's LittleBit-2 Quantization-Aware Training with Joint-ITQ initialization on a single T4 GPU at `eff_bit=0.5`, using only **5.92 GB peak VRAM** during training.
- **Official Meta E-Means Integration**: First known integration of `faiss.contrib.e_means.NumpyEmeans` (shipped in FAISS 1.16.0, Nov 2026) for hierarchical legal document retrieval, replacing traditional flat k-means indexing.
- **T4-Safe Training Pipeline**: Custom `KDTrainer` subclass with FP32 MSE loss override to bypass bf16 autocast incompatibility on T4 GPUs, combined with Adafactor optimizer and gradient checkpointing.
- **Real Municipal Data**: Trained on 1,200 real California zoning ordinance sections (streamed from [LOCUS-v1](https://huggingface.co/datasets/LocalLaws/LOCUS-v1)) and Cupertino Planning Commission reports — no synthetic data.

## Project Structure

```
├── notebooks/
│   └── cupertino_compliance_agent.ipynb   # Complete Colab/Kaggle notebook
├── artifacts/                             # Generated during notebook execution
│   ├── precedent_chunks.json              # Chunked Cupertino planning documents
│   ├── ca_zoning_qat_texts.json           # Streamed CA zoning corpus
│   ├── emeans_model.npz                   # Trained e-means centroids + labels
│   ├── cluster_*.faiss                    # Per-cluster FAISS indices
│   ├── cluster_meta.json                  # Cluster → document mapping
│   └── littlebit2_qat_*/                  # Trained LittleBit-2 checkpoint
│       ├── model.safetensors
│       ├── littlebit_config.json
│       └── tokenizer files
├── requirements.txt
└── README.md
```

## Quick Start

### Prerequisites
- Google Colab (free T4) or Kaggle Notebooks (free dual-T4)
- Hugging Face account with access token

### Setup
1. Open the notebook in [Google Colab](https://colab.research.google.com/) or [Kaggle](https://www.kaggle.com/notebooks)
2. Add your HF token as a secret named `HF_TOKEN`
3. Run cells sequentially — each cell is self-contained with verification checkpoints

### Notebook Cells
| Cell | Phase | Description | Runtime |
|------|-------|-------------|---------|
| 1 | Setup | Install pinned deps + clone LittleBit repo | ~2 min |
| 2 | Preflight | GPU check + version validation + import smoke test | ~5 sec |
| 3 | Data | Stream LOCUS-v1 + scrape Cupertino PDFs | ~3 min |
| 4 | Data+ | General Plan PDF ingestion (optional booster) | ~1 min |
| 5 | Retrieval | Meta e-means clustering + FAISS index build | ~2 min |
| 6 | QAT | LittleBit-2 training (Joint-ITQ + KD) | ~60 min |
| 7 | Eval | Load checkpoint + perplexity + end-to-end inference | ~2 min |

## Pinned Dependencies

These versions are **required** for compatibility with Samsung's LittleBit repository:

```
transformers==4.51.3      # LittleBit requires 4.51.x (newer versions break internals)
datasets==3.4.1
faiss-cpu==1.16.0         # First release shipping Meta's e-means
accelerate>=1.6.0
pymupdf                   # PDF text extraction
pytorch-optimizer>=3.5.0  # Adafactor support
```

>  **Do not upgrade transformers beyond 4.51.x.** Samsung's LittleBit codebase pins this version explicitly. Newer releases change model internals and will break the quantization patch.

##  VRAM Budget (T4 15 GB)

| Component | VRAM | Notes |
|-----------|------|-------|
| Student weights (0.5-bit) | 0.53 GB | LittleBit-2 binary factorization |
| Teacher weights (FP16) | 3.00 GB | Dense model for knowledge distillation |
| Optimizer states | 0.80 GB | Adafactor (factored second moments) |
| Activations | 1.80 GB | Gradient checkpointing enabled |
| E-Means buffer | 0.50 GB | Centroids + FAISS partitions |
| **Total Peak** | **~6.63 GB** | **~8.4 GB headroom** |

##  Training Metrics

| Metric | Value |
|--------|-------|
| Trainable parameters | 156.5M / 292.6M (53.5%) |
| Effective batch size | 16 (1 × 16 accumulation) |
| Training steps | 600 |
| Final training loss | 13,742 (KL + 10× L2L-MSE) |
| Peak VRAM during training | 4.46 GB |
| Training time | ~60 minutes on T4 |

## How LittleBit-2 Works

LittleBit-2 compresses LLMs below 1 bit per weight by:

1. **Latent Factorization**: Each dense weight matrix W is decomposed into low-rank binary factors: `W ≈ α · sign(U) · β · sign(Vᵀ) · γ`
2. **Joint-ITQ Initialization**: Before QAT, applies Iterative Quantization rotation to align SVD-derived latent factors with the binary hypercube, maximizing geometric margin and minimizing quantization error
3. **SmoothSign STE**: Uses smooth sign function with straight-through estimator for gradient flow through binary operations during training
4. **Residual Factorization**: Optional secondary binary factors capture approximation error from the primary decomposition

The result: a model that operates at **0.5 bits per weight** while retaining the original architecture at inference time.

## Data Sources

| Dataset | Source | Usage |
|---------|--------|-------|
| LOCUS-v1 | [LocalLaws/LOCUS-v1](https://huggingface.co/datasets/LocalLaws/LOCUS-v1) | 1,200 CA zoning sections for QAT (streamed) |
| City Council Docs | [alex2awesome/city-council-gpt3-silver-standard-summaries](https://huggingface.co/datasets/alex2awesome/city-council-gpt3-silver-standard-summaries) | Cupertino precedent corpus (streamed) |
| Planning Commission PDFs | [cupertino.gov](https://www.cupertino.gov/) + Legistar | Direct PDF scraping for case precedents |
| Cupertino General Plan | [cupertino.gov/gp](https://www.cupertino.gov/Your-City/Departments/Community-Development/Planning/General-Plan/General-Plan-Community-Vision) | Policy documents (Ch. 3, Appendix F) |

## Licenses

| Component | License |
|-----------|---------|
| LittleBit-2 | CC BY-NC 4.0 (Samsung Labs) |
| LOCUS-v1 | CC BY-NC 4.0 |
| Qwen2.5-0.5B-Instruct | Apache 2.0 |
| FAISS / E-Means | MIT (Meta) |
| This project | MIT |

> LittleBit-2 and LOCUS-v1 are licensed **CC BY-NC 4.0** (non-commercial). This project is intended for research and educational purposes.

## References

- Lee, B., & Kim, Y. (2026). *LittleBit-2: Maximizing the Spectral Energy Gain in Sub-1-Bit LLMs via Latent Geometry Alignment*. ICML 2026.
- Lee, B., Kim, D., You, Y., & Kim, Y. (2025). *LittleBit: Ultra Low-Bit Quantization via Latent Factorization*. NeurIPS 2025.
- Bessa, S., et al. (2026). *E-Means: Outperforming K-Means in One-Tenth the Epochs*. arXiv:2611.09501.
- Peskoff, D., et al. (2026). *Freeing the Law with LOCUS: A Local Ordinance Corpus for the United States*. arXiv:2606.19334.

## Contributing

Issues and PRs welcome. Key areas for improvement:
- Port deterministic math engine (`resolve_envelope.py`) from rule graph to production
- Extend e-means indexing to full Cupertino Title 19 codebase
- Add Gradio chat interface for interactive compliance checking
- Ablation studies comparing eff_bit={0.3, 0.5, 1.0} recovery curves
