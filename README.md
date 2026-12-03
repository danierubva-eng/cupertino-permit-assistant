# Cupertino Permit Compliance Assistant: Edge-ML with LittleBit-2, Deletion Tuning and E-Means

A hybrid Retrieval-Augmented Generation (RAG) agent for municipal zoning compliance that runs Samsung's LittleBit-2 sub-1-bit quantization and Meta's e-means hierarchical retrieval entirely on a free-tier NVIDIA T4 GPU (15 GB VRAM).

This project demonstrates that state-of-the-art legal compliance agents can be deployed on consumer-grade and edge hardware without sacrificing architectural sophistication. It combines deterministic rule-checking, hierarchical vector retrieval, and extreme model compression to generate structured zoning audit reports.

## Architecture Overview

```text
User Query --> Deterministic Math Engine --> Meta E-Means Retrieval --> LittleBit-2 Synthesizer --> Audit Report
                  (Python)                (Hierarchical FAISS)        (Sub-1-bit Qwen2.5)
```

| Component | Technology | Purpose |
|---|---|---|
| **Foundation Model** | Qwen2.5 (0.5B / 1.5B Instruct) | Base LLM for structured report synthesis and instruction following. |
| **Quantization** | Samsung LittleBit-2 (ICML 2026) | Sub-1-bit compression via Joint-ITQ and binary latent factorization. |
| **Retrieval** | Meta E-Means (FAISS 1.16.0) | EMA-based hierarchical clustering for rapid precedent routing. |
| **Training** | Knowledge Distillation + Deletion Tuning | Dense FP16 teacher to sub-1-bit student with KL, L2L-MSE, and unlearning objectives. |
| **Hardware Target** | NVIDIA T4 (15 GB VRAM) | Optimized for free Colab and Kaggle notebook environments. |

## Key Technical Achievements

*   **Sub-1-Bit QAT on Consumer Hardware:** Successfully executed Samsung's LittleBit-2 Quantization-Aware Training with Joint-ITQ initialization on a single T4 GPU. Utilized `eff_bit=1.0` (and tested `0.5`) while maintaining a peak VRAM footprint of under 6 GB during training.
*   **Official Meta E-Means Integration:** Implemented `faiss.contrib.e_means.NumpyEmeans` (shipped in FAISS 1.16.0) for hierarchical legal document retrieval, replacing traditional flat k-means indexing to improve cluster assignment speed and precedent relevance.
*   **T4-Safe Training Pipeline:** Engineered a custom `KDTrainer` subclass with an FP32 MSE loss override to bypass bf16 autocast incompatibilities on T4 GPUs. Combined with the Adafactor optimizer and gradient checkpointing to strictly manage memory.
*   **Robust Custom Model Loading:** Resolved critical Hugging Face `meta` device initialization errors. Implemented a custom loading sequence that materializes uninitialized tensors on the CPU via `to_empty()` before applying the LittleBit patch and loading packed binary weights, ensuring stable GPU transfer.
*   **Joint Deletion Tuning Formulation:** Designed a theoretical and practical framework for machine unlearning during QAT. The objective combines Reverse Kullback-Leibler (RKL) divergence to forget hallucinated or outdated municipal codes, Forward KL (FKL) to retain valid reasoning, and sensitivity-guided noisy regularization to maintain unlearning efficacy post-quantization.
*   **Real Municipal Data Pipeline:** Trained exclusively on real California zoning ordinance sections streamed from the LOCUS-v1 dataset and chunked Cupertino Planning Commission reports, avoiding synthetic data generation.

## Project Structure

```text
├── notebooks/
│   └── cupertino_compliance_agent.ipynb   # Complete Colab/Kaggle execution notebook
├── artifacts/                             # Generated dynamically during notebook execution
│   ├── precedent_chunks.json              # Chunked Cupertino planning documents
│   ├── ca_zoning_qat_texts.json           # Streamed CA zoning corpus
│   ├── emeans_model.npz                   # Trained e-means centroids and labels
│   ├── cluster_*.faiss                    # Per-cluster FAISS indices
│   ├── cluster_meta.json                  # Cluster to document mapping
│   └── littlebit2_qat_*/                  # Trained LittleBit-2 checkpoints
│       ├── model.safetensors
│       ├── littlebit_config.json
│       └── tokenizer files
├── requirements.txt
└── README.md
```

## Setup and Execution

### Prerequisites
*   Google Colab (free T4) or Kaggle Notebooks (free dual-T4).
*   Hugging Face account with an access token (configured as a secret).

### Environment Configuration
This project requires strict version pinning due to the internal dependencies of the Samsung LittleBit repository and the base images of cloud notebook providers.

**Critical Dependency Pins:**
```text
transformers==4.51.3      # LittleBit requires 4.51.x; newer versions break internal model patches.
datasets==3.4.1
faiss-cpu==1.16.0         # First release shipping Meta's e-means.
accelerate==1.6.0
pymupdf                   # PDF text extraction.
pytorch-optimizer>=3.5.0  # Adafactor support.
```

**Kaggle/Colab Path Override:**
Cloud providers often pre-install newer versions of `transformers` that shadow pip installations. The notebook includes a setup cell that installs dependencies to an isolated directory and prepends it to `sys.path` to enforce the correct versions.

### Notebook Execution Flow

| Cell | Phase | Description | Estimated Runtime |
|---|---|---|---|
| 1 | Setup | Install pinned dependencies, apply path overrides, clone LittleBit repository. | ~2 min |
| 2 | Preflight | GPU verification, version validation, and import smoke tests. | ~5 sec |
| 3 | Data | Stream LOCUS-v1 dataset, filter for CA zoning, and chunk text. | ~3 min |
| 4 | Data+ | (Optional) Ingest and chunk local Cupertino General Plan PDFs. | ~1 min |
| 5 | Retrieval | Embed chunks, run Meta e-means clustering, and build FAISS indices. | ~2 min |
| 6 | QAT | Load dense teacher, apply LittleBit-2 patch with Joint-ITQ, and run KD + Deletion Tuning. | ~60 min |
| 7 | Eval | Load quantized checkpoint (handling meta-tensor materialization), evaluate perplexity, and run end-to-end inference. | ~2 min |

## VRAM Budget and Optimization (T4 15 GB)

Fitting a dense teacher, a quantized student, optimizer states, and activation gradients into 15 GB requires aggressive memory management.

| Component | Estimated VRAM | Optimization Strategy |
|---|---|---|
| Student Weights (Sub-1-bit) | ~0.53 GB | LittleBit-2 binary latent factorization. |
| Teacher Weights (FP16) | ~3.00 GB | Dense model loaded for knowledge distillation (frozen). |
| Optimizer States | ~0.80 GB | Adafactor (factorizes second-moment matrices to O(R+C)). |
| Activations | ~1.80 GB | Gradient checkpointing enabled (trades 20% compute for 60% memory). |
| E-Means / FAISS Buffer | ~0.50 GB | Centroids and partition indices. |
| **Total Peak** | **~6.63 GB** | **Leaves ~8.4 GB headroom for sequence processing.** |

## Training Metrics (Expected)

| Metric | Value |
|---|---|
| Trainable Parameters | ~53% of total (Latent factors and scales) |
| Effective Batch Size | 16 (Batch size 1 x 16 gradient accumulation steps) |
| Training Steps | 200 - 600 |
| Final Training Loss | KL Divergence + 10x L2L-MSE + Deletion Penalty |
| Peak VRAM During Training | ~4.5 GB - 5.9 GB |

## Technical Deep Dive

### How LittleBit-2 Works
LittleBit-2 compresses LLMs below 1 bit per weight through a multi-stage process:
1.  **Latent Factorization:** Each dense weight matrix $W$ is decomposed into low-rank binary factors: $W \approx \alpha \cdot \text{sign}(U) \cdot \beta \cdot \text{sign}(V^T) \cdot \gamma$.
2.  **Joint-ITQ Initialization:** Before QAT, Iterative Quantization rotation is applied to align SVD-derived latent factors with the binary hypercube. This maximizes the geometric margin and minimizes quantization error, preventing the "spiky" singular vectors that degrade standard binarization.
3.  **SmoothSign STE:** Uses a smooth sign function with a straight-through estimator to allow gradient flow through binary operations during the backward pass.
4.  **Residual Factorization:** Optional secondary binary factors capture the approximation error from the primary decomposition.

### Deletion Tuning Objective
To prevent the model from hallucinating outdated zoning codes or non-existent legal precedents, a joint unlearning objective is applied during QAT:
*   **Forget Loss (Reverse KL):** Mode-seeking divergence that heavily penalizes the model for assigning high probability to tokens in the "forget set" (fabricated or outdated legal text).
*   **Retain Loss (Forward KL):** Aligns the student model with the initial dense teacher to preserve general legal reasoning and formatting capabilities.
*   **Sensitivity-Guided Regularization:** Applies targeted noise to the most sensitive weight channels (identified via the diagonal empirical Fisher information) to ensure the unlearning signal survives the perturbations introduced by sub-1-bit weight rounding.

## Data Sources

| Dataset | Source | Usage |
|---|---|---|
| LOCUS-v1 | [LocalLaws/LOCUS-v1](https://huggingface.co/datasets/LocalLaws/LOCUS-v1) | 1,200+ CA zoning sections for QAT (streamed). |
| City Council Docs | [alex2awesome/city-council-gpt3-silver-standard-summaries](https://huggingface.co/datasets/alex2awesome/city-council-gpt3-silver-standard-summaries) | Cupertino precedent corpus (streamed). |
| Planning Commission PDFs | [cupertino.gov](https://www.cupertino.gov/) + Legistar | Direct PDF scraping for case precedents. |
| Cupertino General Plan | [cupertino.gov/gp](https://www.cupertino.gov/Your-City/Departments/Community-Development/Planning/General-Plan/General-Plan-Community-Vision) | Policy documents (Ch. 3, Appendix F). |

## Licenses

| Component | License |
|---|---|
| LittleBit-2 | CC BY-NC 4.0 (Samsung Labs) |
| LOCUS-v1 | CC BY-NC 4.0 |
| Qwen2.5-Instruct | Apache 2.0 |
| FAISS / E-Means | MIT (Meta) |
| This Project | MIT |

*Note: LittleBit-2 and LOCUS-v1 are licensed under CC BY-NC 4.0 (non-commercial). This project is intended strictly for research, educational, and portfolio demonstration purposes.*

## References

*   Lee, B., & Kim, Y. (2026). *LittleBit-2: Maximizing the Spectral Energy Gain in Sub-1-Bit LLMs via Latent Geometry Alignment*. ICML 2026.
*   Lee, B., Kim, D., You, Y., & Kim, Y. (2025). *LittleBit: Ultra Low-Bit Quantization via Latent Factorization*. NeurIPS 2025.
*   Bessa, S., et al. (2026). *E-Means: Outperforming K-Means in One-Tenth the Epochs*. arXiv:2611.09501.
*   Peskoff, D., et al. (2026). *Freeing the Law with LOCUS: A Local Ordinance Corpus for the United States*. arXiv:2606.19334.

## Future Work and Contributing

Issues and pull requests are welcome. Key areas for ongoing development include:
*   Porting the deterministic math engine (`resolve_envelope.py`) from a rule graph to a production-ready Python module.
*   Extending the e-means indexing to cover the complete Cupertino Title 19 municipal codebase.
*   Implementing a Gradio-based chat interface for interactive, multi-turn compliance checking.
*   Conducting formal ablation studies comparing `eff_bit` recovery curves (0.3, 0.5, 1.0) against standard 4-bit QLoRA baselines.
*   Empirical validation of the Deletion Tuning objective using a curated dataset of known hallucinated legal precedents.
