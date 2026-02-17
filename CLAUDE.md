# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Educational project demonstrating how to fine-tune the EmbeddingGemma 300M embedding model using Unsloth and LoRA, optimized for NVIDIA DGX Spark (GB10 GPU, 128GB unified memory). The example domain is medical text retrieval using the MIRIAD dataset.

## Repository Structure

- **`EmbeddingGemma_(300M).ipynb`** — The executable training notebook. Contains the full pipeline: model loading, LoRA configuration, data preparation, baseline evaluation, training, post-training evaluation, inference, and model export.
- **`FINE TUNING WITH UNSLOTH OSS.md`** — Comprehensive 13-section reference guide covering foundations, architecture, LoRA theory, parameter explanations, loss functions, evaluation metrics, deployment, troubleshooting, and glossary.

## Running the Notebook

The notebook runs on either Google Colab (free Tesla T4) or locally on DGX Spark. It auto-detects the environment and adjusts installation accordingly.

**Dependencies** (installed by the notebook's first cell):
- `unsloth`, `transformers==4.56.2`, `trl==0.22.2`, `sentence-transformers`, `datasets`, `peft`

**DGX Spark compatibility**: The notebook disables `torch.compile` via `torch._disable_dynamo()` to work around a known issue with the GB10 GPU.

## Training Pipeline

1. Load `unsloth/embeddinggemma-300m` via `FastSentenceTransformer`
2. Apply LoRA adapters (r=32, alpha=64, 7 target modules — q/k/v/o_proj + gate/up/down_proj, yielding 4.14% trainable params)
3. Stream 10K training + 2K eval samples from MIRIAD medical QA dataset
4. Evaluate baseline with `InformationRetrievalEvaluator` (accuracy@1 starts ~5.95%)
5. Train with `MultipleNegativesRankingLoss` (batch size 64, gradient accumulation 2, LR 2e-5, bfloat16, 30 demo steps)
6. Post-training evaluation shows accuracy@1 ~88.3%
7. Export in multiple formats: LoRA adapters, merged 16-bit, 4-bit quantized, GGUF, or push to HuggingFace Hub

## Key Technical Details

- **Model**: EmbeddingGemma 300M (~316M params, 768 hidden dim, 24 layers, mean pooling)
- **LoRA scaling**: alpha/r = 64/32 = 2.0; dropout=0; bias="none"
- **Loss**: `MultipleNegativesRankingLoss` with `scale=20.0` and `NO_DUPLICATES` batch sampling
- **Asymmetric embeddings**: Different prompt prefixes for queries vs documents (handled by sentence-transformers)
- **Memory**: ~11.3GB peak on T4; fits comfortably in DGX Spark's 128GB unified memory

## Adapting for Other Domains

To use a different dataset, provide query/passage text pairs and update the dataset loading cell. The loss function, LoRA config, and training hyperparameters can be adjusted — see the reference guide's parameter deep-dive and loss function decision tree for guidance.
