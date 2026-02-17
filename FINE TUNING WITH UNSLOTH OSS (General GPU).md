# Fine-Tuning Embedding Models with Unsloth OSS

## The Complete, No-Shortcuts Guide — General GPU Edition

This document dissects the `EmbeddingGemma_(300M)_General_GPU.ipynb` notebook line by line and builds an entire mental model around it. By the end, you will understand every parameter, every decision, and every tradeoff involved in producing a production-quality fine-tuned embedding model.

This version of the guide is written for users running on **Google Colab**, **consumer NVIDIA GPUs** (RTX 3000/4000/5000 series), or **datacenter GPUs** (A100, H100, L40S, etc.) — everything *except* the DGX Spark. For the DGX Spark edition, see the companion guide.

---

## Table of Contents

1. [Foundations: What You Need to Know First](#1-foundations-what-you-need-to-know-first)
2. [The Architecture: What Is EmbeddingGemma 300M?](#2-the-architecture-what-is-embeddinggemma-300m)
3. [LoRA: How We Train Without Training Everything](#3-lora-how-we-train-without-training-everything)
4. [The Notebook Dissected: Every Cell Explained](#4-the-notebook-dissected-every-cell-explained)
5. [Parameters Deep Dive: Every Knob and What It Does](#5-parameters-deep-dive-every-knob-and-what-it-does)
6. [Training Data: How to Get It, Format It, Prepare It](#6-training-data-how-to-get-it-format-it-prepare-it)
7. [Loss Functions: The Complete Catalog](#7-loss-functions-the-complete-catalog)
8. [Training: What Happens Under the Hood](#8-training-what-happens-under-the-hood)
9. [Evaluation Metrics: Understanding the Numbers](#9-evaluation-metrics-understanding-the-numbers)
10. [Saving and Deployment: Every Export Option](#10-saving-and-deployment-every-export-option)
11. [Production Considerations](#11-production-considerations)
12. [Troubleshooting Common Issues](#12-troubleshooting-common-issues)
13. [Glossary](#13-glossary)

---

## 1. Foundations: What You Need to Know First

### What Is an Embedding Model?

An embedding model converts text into a fixed-length vector of numbers (called an "embedding"). For example, the sentence "The patient has chest pain" might become a vector of 768 floating-point numbers like `[0.23, -0.87, 0.45, ...]`.

The critical property: **semantically similar texts produce similar vectors**. "The patient has chest pain" and "Chest discomfort reported" will have vectors that are close together in 768-dimensional space, while "The weather is sunny" will be far away.

This is useful for:
- **Semantic search**: Find documents relevant to a query without keyword matching.
- **Retrieval-Augmented Generation (RAG)**: Feed relevant context to an LLM.
- **Clustering**: Group similar documents automatically.
- **Classification**: Use embeddings as features for downstream classifiers.
- **Duplicate detection**: Find near-duplicate content.

### What Is Fine-Tuning?

A pre-trained model like EmbeddingGemma 300M has been trained on massive general-purpose data. It understands language broadly but not your specific domain. Fine-tuning takes this pre-trained model and continues training it on your data so it learns domain-specific patterns.

Think of it like this: the pre-trained model is a medical student who has read every textbook. Fine-tuning is their residency, where they learn the specific patterns of your hospital's patient population.

### What Is Unsloth?

Unsloth is an open-source library that makes fine-tuning faster and more memory-efficient. It achieves this through:

1. **Custom CUDA kernels** for LoRA parameter updates that fuse matrix multiplications.
2. **Smart gradient checkpointing** that offloads activations to CPU pinned memory.
3. **Automatic torch.compile integration** for encoder models (up to 6x speedup).
4. **Optimized attention** via Flash Attention 2 or SDPA (Scaled Dot-Product Attention).
5. **Memory-efficient saving** with intelligent RAM management during model export.

Without Unsloth, fine-tuning EmbeddingGemma 300M would use more GPU memory and take roughly 2-3x longer.

### Choosing Your GPU

Any NVIDIA GPU with CUDA support can run this notebook. Here's what to expect:

| GPU | VRAM | Compute Capability | bfloat16 | Batch Size Guidance |
|-----|------|--------------------|----------|---------------------|
| **T4** (Colab free) | 15 GB | 7.5 | No (use fp16) | 32–64 |
| **L4** (Colab paid) | 24 GB | 8.9 | Yes | 64–128 |
| **A100** (Colab paid / cloud) | 40 or 80 GB | 8.0 | Yes | 128–256 |
| **RTX 3060** | 12 GB | 8.6 | Yes | 16–32 |
| **RTX 3090 / 3090 Ti** | 24 GB | 8.6 | Yes | 64–128 |
| **RTX 4060 Ti** | 16 GB | 8.9 | Yes | 32–64 |
| **RTX 4070 Ti Super** | 16 GB | 8.9 | Yes | 32–64 |
| **RTX 4080 / 4080 Super** | 16 GB | 8.9 | Yes | 32–64 |
| **RTX 4090** | 24 GB | 8.9 | Yes | 64–128 |
| **RTX 5090** | 32 GB | 12.0 | Yes | 128–256 |
| **H100** (cloud) | 80 GB | 9.0 | Yes | 256+ |

**Key thresholds:**
- **Compute capability >= 8.0** (Ampere and later): supports bfloat16. Training is more numerically stable.
- **Compute capability 7.x** (Turing — T4, RTX 2000 series): bfloat16 not supported. The notebook falls back to float16, which works fine for this model.
- **12 GB VRAM minimum**: EmbeddingGemma 300M fits in ~3.5 GB; you need headroom for activations, gradients, and optimizer states. Reduce batch size or use 4-bit loading on 8 GB cards.

**Google Colab** is the easiest way to get started — the free tier gives you a T4 GPU with 15 GB VRAM, which is enough for the full notebook with batch_size=64.

### Installing PyTorch for Your CUDA Version

**On Google Colab:** PyTorch comes pre-installed with the correct CUDA version. Skip this section.

**On a local machine or cloud VM:** You must install a PyTorch build that matches your system's CUDA toolkit. Installing the wrong version is the #1 cause of "CUDA not found" errors.

#### Step 1: Check Your CUDA Version

```bash
nvidia-smi
```

Look for the "CUDA Version" in the top-right corner of the output. This is the **driver-supported** CUDA version (the maximum your driver supports).

```bash
nvcc --version
```

This shows the **toolkit** version if you installed the CUDA toolkit separately. If `nvcc` is not found, you either don't have the toolkit installed or only have the driver.

#### Step 2: Install PyTorch

Choose the command that matches your CUDA version. The PyTorch CUDA version must be **less than or equal to** your driver's CUDA version.

**CUDA 11.8** (older setups, some cloud VMs):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**CUDA 12.1** (common on Ubuntu 22.04 with recent drivers):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**CUDA 12.4** (newer driver installations):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

**CUDA 12.6** (very recent drivers, PyTorch 2.6+):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

#### Step 3: Verify the Installation

```python
import torch
print(torch.__version__)          # e.g., "2.5.1+cu124"
print(torch.cuda.is_available())  # Must be True
print(torch.cuda.get_device_name(0))  # e.g., "NVIDIA GeForce RTX 4090"
print(torch.cuda.get_device_capability(0))  # e.g., (8, 9) = compute capability 8.9
```

If `torch.cuda.is_available()` returns `False`, you installed the CPU-only build. Reinstall using one of the commands above.

#### Common PyTorch Installation Mistakes

| Symptom | Cause | Fix |
|---------|-------|-----|
| `torch.cuda.is_available()` is `False` | Installed CPU-only PyTorch (default `pip install torch`) | Reinstall with `--index-url` pointing to the correct CUDA wheel |
| `RuntimeError: CUDA error: no kernel image is available` | PyTorch was built for a different GPU architecture | Install a newer PyTorch version that supports your GPU's compute capability |
| `ImportError: libcudart.so.XX.X: cannot open shared object file` | CUDA toolkit not installed or version mismatch | Install the CUDA toolkit matching your PyTorch build, or use the `--index-url` wheel which bundles CUDA runtime |
| `torch.version.cuda` is `None` | CPU build masquerading as CUDA | Uninstall (`pip uninstall torch`) and reinstall with the correct `--index-url` |

#### Do I Need the Full CUDA Toolkit?

**Usually no.** The PyTorch wheels from `download.pytorch.org/whl/cuXXX` bundle the CUDA runtime libraries they need. You only need the full NVIDIA CUDA Toolkit (`apt install nvidia-cuda-toolkit` or the `.run` installer from NVIDIA) if:
- You want to compile custom CUDA extensions.
- You need `nvcc` for other projects.
- Triton needs to compile kernels (Triton bundles its own CUDA dependencies as of v3.0+, so this is rare).

The NVIDIA driver alone is sufficient for running PyTorch with CUDA.

---

## 2. The Architecture: What Is EmbeddingGemma 300M?

### Model Specifications

| Property | Value |
|----------|-------|
| **Architecture** | Gemma 3 (bidirectional encoder) |
| **Parameters** | ~316 million |
| **Hidden Dimension** | 768 |
| **Transformer Layers** | 24 |
| **Attention Heads** | 3 (Grouped Query Attention with 1 KV head) |
| **Head Dimension** | 256 |
| **MLP Intermediate Size** | 1,152 |
| **Vocabulary Size** | 262,144 tokens |
| **Max Position Embeddings** | 2,048 tokens |
| **Attention Type** | Bidirectional (not causal) |
| **Position Encoding** | Rotary Position Embeddings (RoPE) |
| **Output Embedding Dimension** | 768 |

### How It Differs from a Generative Model

A generative model like Gemma 3 uses **causal (unidirectional) attention**: each token can only attend to tokens before it. This enables next-token prediction for text generation.

EmbeddingGemma uses **bidirectional attention**: each token attends to ALL other tokens, both before and after it. This produces richer representations because every token has full context of the entire input. The critical config flag is:

```json
"use_bidirectional_attention": true
```

Because of this, EmbeddingGemma cannot generate text. It only produces embeddings.

### The Layer Structure

Each of the 24 transformer layers contains:

1. **RMSNorm** (Root Mean Square Layer Normalization)
2. **Self-Attention** with:
   - `q_proj`: Query projection (768 -> 768, split into 3 heads of 256 each)
   - `k_proj`: Key projection (768 -> 256, 1 KV head)
   - `v_proj`: Value projection (768 -> 256, 1 KV head)
   - Per-head RMSNorm on queries and keys
   - RoPE (Rotary Position Embeddings)
   - `o_proj`: Output projection (768 -> 768)
3. **RMSNorm**
4. **MLP (Feed-Forward Network)** using SwiGLU:
   - `gate_proj`: 768 -> 1,152 (gating mechanism)
   - `up_proj`: 768 -> 1,152 (value pathway)
   - Element-wise multiply: `GELU(gate_proj(x)) * up_proj(x)`
   - `down_proj`: 1,152 -> 768 (project back)

### Hybrid Attention Pattern

EmbeddingGemma uses a **hybrid sliding window + full attention** pattern:
- **20 layers** use sliding window attention (window size = 512 tokens)
- **4 layers** (at positions 5, 11, 17, 23) use full global attention

This means most layers only attend to nearby tokens (efficient), while every 6th layer attends to all tokens (captures long-range dependencies).

### How Embeddings Are Produced

The model itself outputs per-token hidden states of shape `(batch_size, sequence_length, 768)`. To get a single embedding vector per input, a **pooling** step is applied:

**Mean Pooling** (default for EmbeddingGemma):
1. Multiply each token embedding by its attention mask (zero out padding tokens).
2. Sum all token embeddings.
3. Divide by the number of non-padding tokens.

Result: one vector of dimension 768 per input text.

Other pooling options include `cls` (first token only), `max` (element-wise maximum), and `lasttoken` (last non-padding token).

---

## 3. LoRA: How We Train Without Training Everything

### The Problem

EmbeddingGemma 300M has ~316 million parameters. Training all of them requires:
- Storing all parameters in memory (in float32 for optimizer states).
- Computing gradients for all parameters.
- Maintaining optimizer states (Adam stores 2 additional tensors per parameter).

This would require roughly 10-15x the model size in GPU memory.

### The LoRA Solution

**LoRA (Low-Rank Adaptation)** freezes the original model weights and injects small trainable matrices alongside them.

For any weight matrix `W` of shape `(out_features, in_features)`:

```
Original:  output = W @ input
With LoRA: output = W @ input + (B @ A) @ input * scaling
```

Where:
- `A` has shape `(r, in_features)` — the "down-projection"
- `B` has shape `(out_features, r)` — the "up-projection"
- `r` is the **rank** — a small number like 8, 16, 32, or 64
- `scaling = lora_alpha / r`

### The Math, Concretely

In the notebook, we use `r=32` on a projection like `q_proj` which is `(768, 768)`:
- Original `q_proj`: 768 x 768 = 589,824 parameters (frozen)
- LoRA `A`: 32 x 768 = 24,576 parameters (trainable)
- LoRA `B`: 768 x 32 = 24,576 parameters (trainable)
- Total trainable per module: 49,152 parameters

That is 49,152 / 589,824 = **8.3%** of the original layer's parameters.

### Why It Works

The key insight from the LoRA paper is that the weight updates during fine-tuning are **low-rank** — they live in a much smaller subspace than the full parameter space. By constraining the update to rank `r`, we capture the essential adaptation while dramatically reducing memory and compute.

### Initialization

- `A` is initialized with a random Gaussian distribution (Kaiming uniform).
- `B` is initialized to **zero**.

This means at the start of training, the LoRA update is zero (`B @ A = 0`), and the model behaves exactly like the pre-trained model. Training gradually moves the LoRA update away from zero.

### Target Modules Explained

The notebook targets 7 modules in each layer:

| Module | Role | Why Target It |
|--------|------|---------------|
| `q_proj` | Query projection in attention | Controls what the model "asks" about each token |
| `k_proj` | Key projection in attention | Controls what the model "advertises" about each token |
| `v_proj` | Value projection in attention | Controls what information is retrieved during attention |
| `o_proj` | Output projection in attention | Controls how attention outputs are mixed |
| `gate_proj` | Gating in MLP | Controls which features are activated |
| `up_proj` | Up-projection in MLP | Expands features for processing |
| `down_proj` | Down-projection in MLP | Compresses features back |

Targeting all 7 means we adapt both the attention mechanism (how tokens relate to each other) and the feed-forward network (how individual token representations are transformed). This yields the notebook's reported **4.14% trainable parameters** (13,074,432 out of 315,937,536).

### The Scaling Factor

```python
scaling = lora_alpha / r
```

With `lora_alpha=64` and `r=32`: `scaling = 64 / 32 = 2.0`

This means the LoRA update is multiplied by 2.0 before being added to the original output. A common heuristic is to set `lora_alpha = 2 * r`.

- **Higher scaling** = stronger adaptation, risk of instability.
- **Lower scaling** = gentler adaptation, may need more training steps.

---

## 4. The Notebook Dissected: Every Cell Explained

### Cell 1: Installation

```python
%%capture
import os, re
if "COLAB_" not in "".join(os.environ.keys()):
    !pip install unsloth
else:
    # Colab-specific installation with version-matched xformers
    ...
!pip install transformers==4.56.2
!pip install --no-deps trl==0.22.2
```

**What this does:**
- `%%capture` suppresses all output (pip install is noisy).
- Detects if running on Google Colab vs. local/other environment.
- On Colab: installs exact version-matched packages to avoid conflicts. Colab has a specific PyTorch version pre-installed, so `xformers` must match.
- On local: installs unsloth which pulls its dependencies.
- Pins `transformers==4.56.2` for compatibility.
- Installs `trl==0.22.2` with `--no-deps` to avoid dependency conflicts.

**For local machines:** Before running the notebook, install CUDA-enabled PyTorch first:
```bash
# Replace cu124 with your CUDA version (cu118, cu121, cu124, cu126)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```
See [Section 1](#1-foundations-what-you-need-to-know-first) for how to determine your CUDA version.

### Cell 2: Load the Model

```python
from unsloth import FastSentenceTransformer

model = FastSentenceTransformer.from_pretrained(
    model_name = "unsloth/embeddinggemma-300m",
    max_seq_length = 1024,
    full_finetuning = False,
)
```

**What `from_pretrained` does internally:**

1. **Downloads the model** from Hugging Face Hub (cached at `~/.cache/huggingface/`).
2. **Detects your GPU** and selects the optimal dtype:
   - CUDA compute capability >= 8 (Ampere+): uses `bfloat16`
   - Older GPUs (T4, RTX 2000 series): uses `float16`
3. **Identifies the model as a "fast encoder"** (Gemma-based), enabling the torch.compile optimization path.
4. **Wraps the model** in a SentenceTransformer pipeline: Transformer -> Pooling -> (optional) Normalize.
5. **Defers torch.compile** — compilation is applied later only if training is long enough to justify the compilation overhead.

**Parameter: `model_name`**

The format `"unsloth/embeddinggemma-300m"` means:
- `unsloth` = Hugging Face organization that hosts optimized model variants.
- `embeddinggemma-300m` = the specific model.

You can use any Hugging Face model ID or a local path to a model directory.

**Parameter: `max_seq_length = 1024`**

This sets the maximum number of tokens the model will process. Inputs longer than 1024 tokens are truncated. The model natively supports up to 2048, but 1024 is chosen here for memory efficiency.

**Tradeoff:**
- Higher = can process longer documents, more memory usage, slower.
- Lower = faster, less memory, but truncates long texts.

For most embedding tasks, 512-1024 is sufficient. Retrieval of long documents may benefit from 2048.

**If you have limited VRAM (< 16 GB):** Consider reducing to `max_seq_length=512` to save memory.

**Parameter: `full_finetuning = False`**

This means we will use LoRA (adapter-based training) instead of training all parameters.

- `False` (LoRA): ~4% of parameters trainable. Requires much less memory. Default choice.
- `True` (full fine-tuning): 100% of parameters trainable. Requires ~10-15x more memory. Cannot use 4-bit or 8-bit quantization. Use only when you have ample GPU memory and need maximum adaptation.

### Cell 3: Apply LoRA Adapters

```python
model = FastSentenceTransformer.get_peft_model(
    model,
    r = 32,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = 64,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
    use_rslora = False,
    loftq_config = None,
    task_type = "FEATURE_EXTRACTION"
)
```

This is where LoRA adapters are inserted into the model. Each parameter is explained in detail in [Section 5](#5-parameters-deep-dive-every-knob-and-what-it-does).

After this call, the model reports:
```
Trainable parameters = 13,074,432 of 315,937,536 (4.14% trained)
```

### Cell 4: Load Training Data

```python
from datasets import load_dataset, Dataset

stream_train = list(load_dataset("tomaarsen/miriad-4.4M-split",
    split="train", streaming=True).take(10000))
stream_eval = list(load_dataset("tomaarsen/miriad-4.4M-split",
    split="eval", streaming=True).take(2000))

train_dataset = Dataset.from_generator(lambda: (yield from stream_train))
eval_dataset = Dataset.from_generator(lambda: (yield from stream_eval))
```

**What this does:**
1. Loads the MIRIAD dataset (4.4M medical question-answer pairs) in **streaming mode** — this avoids downloading the entire 4.4M rows.
2. Takes only 10,000 training samples and 2,000 evaluation samples.
3. Converts from streaming iterables to in-memory `Dataset` objects (required by the trainer).

**The dataset format** has two columns:
- `question`: A medical question derived from biomedical literature.
- `passage_text`: The corresponding relevant passage.

This is a **(anchor, positive)** pair format — exactly what `MultipleNegativesRankingLoss` expects.

### Cell 5: Set Up Evaluation

```python
queries = dict(enumerate(eval_dataset["question"]))
corpus = dict(enumerate(list(eval_dataset["passage_text"]) + train_dataset["passage_text"][:2000]))
relevant_docs = {idx: [idx] for idx in queries}

evaluator = InformationRetrievalEvaluator(
    queries=queries,
    corpus=corpus,
    relevant_docs=relevant_docs,
    show_progress_bar=False,
    batch_size=64,
)
```

**What this does:**
1. Creates a dictionary of 2,000 queries (the eval questions).
2. Creates a corpus of 4,000 documents (2,000 eval passages + 2,000 train passages). The extra train passages act as "distractors" — irrelevant documents the model must not retrieve.
3. `relevant_docs` maps each query index to its correct passage index. Since the first 2,000 corpus entries correspond 1:1 with the queries, `{0: [0], 1: [1], ...}`.
4. Creates an evaluator that will encode all queries and corpus documents, compute similarities, rank documents for each query, and calculate retrieval metrics.

### Cell 6: Baseline Evaluation

```python
with torch.autocast(device_type="cuda", dtype=model.dtype,
                    enabled=model.dtype != torch.float16):
    print(evaluator(model))
```

**What this does:**
- `torch.autocast` enables automatic mixed precision (uses lower precision for speed without sacrificing accuracy).
- Runs the evaluator on the **untrained** model to establish a baseline.
- The notebook shows a baseline `cosine_accuracy@1` of **0.0595** (5.95%) — essentially random for this domain-specific task.

### Cell 7: Configure Training

```python
from sentence_transformers import (
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    losses
)
from sentence_transformers.training_args import BatchSamplers
from unsloth import is_bf16_supported

loss = losses.MultipleNegativesRankingLoss(model)

trainer = SentenceTransformerTrainer(
    model = model,
    train_dataset = train_dataset,
    eval_dataset = eval_dataset,
    loss = loss,
    args = SentenceTransformerTrainingArguments(
        max_steps = 30,
        per_device_train_batch_size = 64,
        per_device_eval_batch_size = 64,
        gradient_accumulation_steps = 2,
        learning_rate = 2e-5,
        logging_steps = 5,
        warmup_ratio = 0.03,
        prompts = {
          "question": model.prompts["query"],
          "passage_text": model.prompts["document"],
        },
        report_to = "none",
        eval_strategy = "steps",
        eval_steps = 5,
        bf16 = is_bf16_supported(),
        output_dir = "output",
        lr_scheduler_type = "linear",
        batch_sampler = BatchSamplers.NO_DUPLICATES,
    ),
    evaluator = evaluator,
)
```

Every parameter is explained in detail in [Section 5](#5-parameters-deep-dive-every-knob-and-what-it-does).

**Note on batch size:** The default `per_device_train_batch_size=64` works on a T4 (15 GB). If you have a GPU with less VRAM (e.g., RTX 3060 12 GB), reduce to 32 and increase `gradient_accumulation_steps` to 4 to maintain the same effective batch size.

### Cell 8: Train

```python
trainer_stats = trainer.train()
```

This runs the training loop. Unsloth's `torch.compile` integration automatically compiles the forward pass into optimized Triton kernels for faster execution. On standard NVIDIA GPUs (T4, A100, RTX 3000/4000/5000), this works out of the box.

What happens each step:
1. Data is batched (64 samples per batch, no duplicates within a batch).
2. Each sample is tokenized with its prompt prepended.
3. The model encodes all texts in the batch.
4. `MultipleNegativesRankingLoss` computes similarities and cross-entropy loss.
5. Backpropagation computes gradients for the LoRA parameters only.
6. The optimizer (AdamW) updates the LoRA parameters.
7. Every 5 steps, the evaluator runs on the eval set.
8. After 30 steps, training stops.

### Cell 9: Post-Training Evaluation

```python
with torch.autocast(device_type="cuda", dtype=model.dtype,
                    enabled=model.dtype != torch.float16):
    print(evaluator(model))
```

The notebook shows `cosine_accuracy@1` improved from 0.0595 to **0.883** — a massive improvement in just 30 steps. This demonstrates how quickly domain-specific fine-tuning adapts the model.

### Cell 10: Inference

```python
query = "Patient presents with sharp chest pain that improves when leaning forward."
candidates = [
    "Acute Pericarditis often involves pleuritic chest pain...",
    "Myocardial Infarction typically presents with...",
    "Pneumothorax is characterized by...",
    "Gastroesophageal Reflux Disease (GERD) causes..."
]

query_emb = model.encode(query, convert_to_tensor=True)
candidate_embs = model.encode(candidates, convert_to_tensor=True)
similarities = model.similarity(query_emb, candidate_embs)
```

This shows how to use the trained model for real-world retrieval. The model correctly ranks "Acute Pericarditis" highest (0.7012 similarity) because the training data taught it to match medical queries with relevant passages.

### Cell 11: Save

```python
model.save_pretrained("embeddinggemma_lora")
model.tokenizer.save_pretrained("embeddinggemma_lora")
```

Saves only the LoRA adapter weights (a few MB) plus the tokenizer. To use this model later, you load the base model and then apply the adapters. See [Section 10](#10-saving-and-deployment-every-export-option) for all saving options.

---

## 5. Parameters Deep Dive: Every Knob and What It Does

### LoRA Parameters (get_peft_model)

#### `r = 32` (Rank)

The dimensionality of the LoRA bottleneck. This is the single most important LoRA hyperparameter.

| Rank | Trainable Params (approx) | Use Case |
|------|--------------------------|----------|
| 8 | ~3.3M | Quick experiments, simple adaptations |
| 16 | ~6.5M | Good default for most tasks |
| 32 | ~13M | Stronger adaptation, complex domains |
| 64 | ~26M | Maximum adaptation before full fine-tuning |
| 128 | ~52M | Approaching full fine-tuning territory |

**How to choose:** Start with 16. If your evaluation metrics plateau and you have more GPU memory, increase to 32 or 64. If you are memory-constrained (e.g., 12 GB GPU), use 8. Diminishing returns typically set in above 64.

#### `lora_alpha = 64` (Scaling Factor)

Controls the magnitude of the LoRA update via `scaling = lora_alpha / r`.

**Rules of thumb:**
- `lora_alpha = 2 * r` is a common starting point (scaling = 2.0).
- `lora_alpha = r` gives scaling = 1.0 (more conservative).
- Higher alpha = stronger adaptation signal, may need lower learning rate.
- Lower alpha = gentler adaptation, may need more training steps.

#### `lora_dropout = 0` (Dropout)

Dropout applied to the input before the LoRA `A` matrix. Values of 0.05-0.1 can help prevent overfitting on small datasets.

**When to use non-zero dropout:**
- Small training datasets (< 1,000 samples).
- You observe the training loss decreasing but eval metrics getting worse (overfitting).
- Not needed for large datasets; the notebook uses 0 because 10,000 samples is sufficient.

**Note:** Unsloth optimizes the `dropout=0` case, so using 0 is faster.

#### `bias = "none"`

Controls which bias terms are trainable:
- `"none"` (recommended): No bias terms are trained. Fastest and most memory-efficient.
- `"all"`: All bias terms in LoRA layers are trained.
- `"lora_only"`: Only bias terms in LoRA matrices are trained.

In practice, bias terms have minimal impact on fine-tuning quality.

#### `use_gradient_checkpointing = "unsloth"`

Gradient checkpointing trades compute for memory by not storing intermediate activations during the forward pass, recomputing them during backpropagation.

Three options:
- `False`: No checkpointing. Fastest but uses the most memory. Use this if you have ample VRAM (e.g., A100 80 GB).
- `True`: Standard PyTorch gradient checkpointing. Saves intermediate activations in GPU memory, recomputes during backward.
- `"unsloth"`: Smart gradient checkpointing that **offloads activations to CPU pinned memory** with non-blocking transfers. For sequences >= 512 tokens, this uses ~30% less GPU memory than standard checkpointing. For sequences < 512, it automatically falls back to standard `True`.

**Recommendation:** Always use `"unsloth"` unless you have abundant GPU memory and want maximum speed.

#### `random_state = 3407`

Random seed for reproducibility. The number 3407 is Unsloth's default. Any integer works. Set this to reproduce exact training results.

#### `use_rslora = False` (Rank-Stabilized LoRA)

Changes the scaling formula:
- Standard: `scaling = lora_alpha / r`
- RSLoRA: `scaling = lora_alpha / sqrt(r)`

RSLoRA provides more consistent behavior across different rank values. If you plan to experiment with multiple rank values, set this to `True` for more predictable comparisons.

#### `loftq_config = None` (LoftQ Initialization)

LoftQ (Low-Rank Quantization) is an advanced initialization strategy for LoRA on quantized models:

1. Quantizes the base model weights to 4-bit.
2. Computes the quantization error (residual).
3. Decomposes the residual into LoRA A and B matrices using SVD.
4. This gives the LoRA matrices a head start — they begin closer to compensating for quantization error.

**When to use:** Only when loading a model in 4-bit (`load_in_4bit=True`). The notebook loads in 16-bit, so `None` is correct.

```python
# Example if using 4-bit:
from peft import LoftQConfig
loftq_config = LoftQConfig(loftq_bits=4, loftq_iter=1)
```

#### `task_type = "FEATURE_EXTRACTION"`

Tells PEFT how the model will be used:
- `"FEATURE_EXTRACTION"`: Returns hidden states / embeddings. No language modeling head. Used for embedding models.
- `"CAUSAL_LM"`: For generative language models (GPT, Llama, etc.).
- `"SEQ_CLS"`: For classification tasks.
- `"SEQ_2_SEQ_LM"`: For encoder-decoder models (T5, BART).

For embedding models, always use `"FEATURE_EXTRACTION"`.

### Training Arguments (SentenceTransformerTrainingArguments)

#### `max_steps = 30`

The total number of optimizer steps. Each step processes one batch (after gradient accumulation).

**How to choose:**
- For a quick demonstration: 30-50 steps.
- For a proper training run: set `num_train_epochs=1` (or more) instead and remove `max_steps`.
- One epoch = one full pass through all training data.
- More steps = more learning, but diminishing returns and risk of overfitting.

With 10,000 samples, batch_size=64, gradient_accumulation=2:
- Effective batch size = 64 * 2 = 128 samples per step.
- Steps per epoch = 10,000 / 128 ≈ 78 steps.
- So 30 steps = about 38% of one epoch.

#### `per_device_train_batch_size = 64`

Number of samples processed in parallel on each GPU per forward pass.

**Tradeoffs:**
- Larger batch = more in-batch negatives (better for contrastive learning), more GPU memory.
- Smaller batch = less memory, fewer negatives, potentially worse contrastive loss.
- For `MultipleNegativesRankingLoss`, **batch size directly affects training quality** because other samples in the batch serve as negative examples.

**Per-GPU recommendations:**

| GPU (VRAM) | Recommended Batch Size |
|------------|----------------------|
| 12 GB (RTX 3060) | 16–32 |
| 15 GB (T4) | 32–64 |
| 16 GB (RTX 4070/4080) | 32–64 |
| 24 GB (RTX 3090/4090, L4) | 64–128 |
| 40-80 GB (A100, H100) | 128–256 |

If you run out of memory, reduce this and increase `gradient_accumulation_steps`.

#### `gradient_accumulation_steps = 2`

Simulates larger batch sizes without more memory. Gradients are accumulated over this many forward passes before one optimizer step.

- Effective batch size = `per_device_train_batch_size * gradient_accumulation_steps * num_gpus`
- In the notebook: 64 * 2 * 1 = **128 effective batch size**.

**Important nuance for contrastive learning:** Gradient accumulation does NOT increase the number of in-batch negatives. Each forward pass of 64 samples produces 64 negative examples. The 128 effective batch size is for gradient smoothing only. If you need more negatives, use `CachedMultipleNegativesRankingLoss` which gathers gradients across accumulation steps.

#### `learning_rate = 2e-5`

The maximum learning rate for the optimizer.

**Guidelines for LoRA fine-tuning:**
- `1e-5` to `5e-5` is the typical range.
- `2e-5` is a safe default.
- Lower learning rates need more steps. Higher learning rates converge faster but may be unstable.
- If training loss oscillates wildly, reduce the learning rate.
- If training loss barely moves after many steps, increase it.

#### `warmup_ratio = 0.03`

Fraction of total training steps spent linearly increasing the learning rate from 0 to the target.

With 30 steps: 30 * 0.03 = ~1 warmup step.

**Why warmup matters:** LoRA matrices start at zero. Large learning rate on random gradients in the first few steps can destabilize training. Warmup gradually increases the learning rate so early updates are gentle.

**Recommendation:** 0.03-0.1 for short runs, 0.01-0.03 for long runs.

#### `lr_scheduler_type = "linear"`

How the learning rate changes after warmup:
- `"linear"`: Linearly decays from max to 0. Simple and effective.
- `"cosine"`: Cosine decay. Smoother, often slightly better for longer runs.
- `"constant"`: No decay. Useful for very short runs.
- `"constant_with_warmup"`: Warmup then constant.

For short runs (< 100 steps), `"linear"` or `"constant"` are fine. For longer runs, `"cosine"` is often preferred.

#### `prompts = {...}`

Maps dataset columns to model-specific prompt prefixes:

```python
prompts = {
    "question": model.prompts["query"],
    "passage_text": model.prompts["document"],
}
```

EmbeddingGemma has built-in prompt templates. The `"query"` prompt is prepended to questions, and the `"document"` prompt is prepended to passages during tokenization. This helps the model distinguish between queries and documents.

**How prompts work internally:**
1. Before tokenization, the prompt string is prepended to the text: `prompt + text`.
2. The model processes the combined string.
3. The pooling layer may optionally exclude prompt tokens from the embedding calculation.

**Without prompts:** The model treats all inputs identically.
**With prompts:** The model can produce different embeddings for the same text depending on whether it's being used as a query or a document. This asymmetric embedding is beneficial for retrieval tasks.

#### `batch_sampler = BatchSamplers.NO_DUPLICATES`

Controls how samples are grouped into batches.

`NO_DUPLICATES` ensures that no two samples in the same batch share any column values. The algorithm:
1. Shuffles all sample indices.
2. For each batch, iterates through remaining samples.
3. For each candidate sample, checks if any of its text values already appear in the batch.
4. If no conflict, adds it. If conflict, skips it.

**Why this matters:** With `MultipleNegativesRankingLoss`, every other sample in the batch is used as a negative example. If two samples share the same passage (because they're duplicate anchors), the model would learn that identical texts are dissimilar — which is wrong. `NO_DUPLICATES` prevents this.

#### `eval_strategy = "steps"` and `eval_steps = 5`

Run evaluation every 5 training steps. Alternatives:
- `"epoch"`: Evaluate at the end of each epoch.
- `"no"`: No evaluation during training.

Frequent evaluation helps you monitor for overfitting or convergence, but slows down training. For the notebook's 30-step run, evaluating every 5 steps gives 6 evaluation checkpoints.

#### `bf16 = is_bf16_supported()`

Enables bfloat16 mixed precision training if the GPU supports it (compute capability >= 8).

**bfloat16 vs. float16:**
- `bfloat16`: Same range as float32, less precision. More numerically stable for training.
- `float16`: More precision, but much smaller range. Can cause NaN/overflow during training.

Always prefer bfloat16 when available. On a T4 (compute capability 7.5), `is_bf16_supported()` returns `False` and training falls back to float16, which works fine for this model. On an RTX 3090 or newer, bfloat16 is used automatically.

#### `report_to = "none"`

Disables logging to external services. Options:
- `"none"`: No external logging.
- `"wandb"`: Log to Weights & Biases (popular for experiment tracking).
- `"tensorboard"`: Log to TensorBoard.

For production training, using Weights & Biases or similar is strongly recommended for tracking experiments.

---

## 6. Training Data: How to Get It, Format It, Prepare It

### Dataset Formats for Embedding Models

Sentence-transformers accepts several dataset structures. The format determines which loss function you can use.

#### Format 1: Positive Pairs (Used in the Notebook)

Two columns: an anchor text and a positive (relevant) text.

```python
{
    "question": "What causes chest pain?",
    "passage_text": "Chest pain can be caused by..."
}
```

**Compatible losses:** `MultipleNegativesRankingLoss`, `CachedMultipleNegativesRankingLoss`, `MultipleNegativesSymmetricRankingLoss`

This is the most common and often most effective format. Negative examples are sampled from other items in the batch (in-batch negatives).

#### Format 2: Triplets

Three columns: anchor, positive, and one explicit negative.

```python
{
    "anchor": "What causes chest pain?",
    "positive": "Chest pain can be caused by...",
    "negative": "The weather forecast shows sunny skies."
}
```

**Compatible losses:** `TripletLoss`, `MultipleNegativesRankingLoss` (treats the third column as an additional hard negative)

#### Format 3: Pairs with Scores

Two text columns and a float similarity score.

```python
{
    "sentence1": "The cat sat on the mat.",
    "sentence2": "A cat is sitting on a mat.",
    "score": 0.92
}
```

**Compatible losses:** `CosineSimilarityLoss`, `CoSENTLoss`, `AnglELoss`

#### Format 4: Pairs with Binary Labels

Two text columns and a 0/1 label.

```python
{
    "sentence1": "The cat sat on the mat.",
    "sentence2": "A cat is sitting on a mat.",
    "label": 1  # 1 = similar, 0 = dissimilar
}
```

**Compatible losses:** `ContrastiveLoss`, `OnlineContrastiveLoss`

#### Format 5: Single Text with Class Labels

One text column and a class label (for batch-mining losses).

```python
{
    "text": "The cat sat on the mat.",
    "label": 3  # Class ID
}
```

**Compatible losses:** `BatchHardTripletLoss`, `BatchSemiHardTripletLoss`, `BatchAllTripletLoss`

### Where to Find Training Data

#### Public Datasets on Hugging Face

Search https://huggingface.co/datasets with filters for your domain. Key embedding training datasets:

| Dataset | Size | Description |
|---------|------|-------------|
| `sentence-transformers/all-nli` | 557K | NLI pairs (anchor, entailment, contradiction) |
| `sentence-transformers/msmarco-distilbert-base-v4` | 500K | Web search query-passage pairs |
| `tomaarsen/miriad-4.4M-split` | 4.4M | Medical question-passage pairs (used in notebook) |
| `BeIR/*` | Varies | Benchmark datasets for information retrieval |
| `mteb/*` | Varies | Massive Text Embedding Benchmark datasets |

#### Synthetic Data Generation

If you lack labeled data, you can generate it with an LLM:

1. **From your documents:** Feed documents to an LLM and ask it to generate questions that the document answers.
2. **Query augmentation:** Take existing queries and ask an LLM to rephrase them.
3. **Hard negative mining:** Use a pre-trained embedding model to find near-miss passages, then have humans verify.

Example prompt for synthetic data:
```
Given this document, generate 5 diverse questions that this document answers.
The questions should vary in specificity and phrasing.

Document: {your_document}
```

#### Building Your Own Dataset

1. Start with your domain documents (PDFs, knowledge base articles, etc.).
2. Generate or collect queries (search logs, user questions, synthetic generation).
3. Pair each query with its correct document(s).
4. Format as a Hugging Face Dataset:

```python
from datasets import Dataset

data = {
    "query": ["What is X?", "How do I Y?", ...],
    "document": ["X is defined as...", "To Y, follow these steps...", ...]
}
dataset = Dataset.from_dict(data)
```

### Data Quality Matters More Than Quantity

Key principles:
1. **Clean pairs**: Every query must actually match its paired document.
2. **Diverse queries**: Avoid repeating the same question phrased slightly differently.
3. **Representative distribution**: Training data should match the types of queries you expect in production.
4. **Hard negatives help**: If you include explicit negatives, they should be plausible but incorrect (not random text). A negative about "heart disease" for a query about "lung disease" is more valuable than a negative about "cooking recipes".
5. **Deduplication**: Remove exact and near-duplicate pairs. `NO_DUPLICATES` batch sampling helps, but deduplication before training is better.

### How Much Data Do You Need?

| Data Size | Expected Outcome |
|-----------|-----------------|
| 100-1,000 pairs | Minimal domain adaptation. May help with specialized terminology. |
| 1,000-10,000 pairs | Good domain adaptation for focused domains. |
| 10,000-100,000 pairs | Strong domain adaptation. Diminishing returns past this for most tasks. |
| 100,000+ pairs | Useful for very broad domains or significant distribution shifts. |

The notebook uses 10,000 samples and achieves a jump from 5.95% to 88.3% accuracy@1. This demonstrates that even moderate amounts of high-quality domain data produce dramatic improvements.

---

## 7. Loss Functions: The Complete Catalog

### Choosing the Right Loss Function

```
Do you have (anchor, positive) pairs?
  YES -> MultipleNegativesRankingLoss (start here)
         - Need bigger effective batch? -> CachedMultipleNegativesRankingLoss
         - Symmetric task? -> MultipleNegativesSymmetricRankingLoss
         - Have false negative problems? -> GISTEmbedLoss

Do you have similarity scores?
  YES -> CoSENTLoss (recommended over CosineSimilarityLoss)

Do you have binary similar/dissimilar labels?
  YES -> OnlineContrastiveLoss

Do you have explicit (anchor, positive, negative) triplets?
  YES -> MultipleNegativesRankingLoss (still the best default)
         or TripletLoss (if you want explicit margin control)

Do you have class labels?
  YES -> BatchHardTripletLoss

Do you have a teacher model?
  YES -> DistillKLDivLoss (ranking preservation)
         or MSELoss (embedding distillation)

Do you only have unlabeled text?
  YES -> DenoisingAutoEncoderLoss
```

### Primary Loss Functions (Detailed)

#### MultipleNegativesRankingLoss (Used in the Notebook)

**How it works:**
1. Take a batch of N (anchor, positive) pairs.
2. Encode all anchors: get N anchor embeddings.
3. Encode all positives: get N positive embeddings.
4. Compute an N x N similarity matrix between all anchors and all positives.
5. The correct positive for anchor `i` is at index `i` (the diagonal).
6. Apply cross-entropy loss: for each anchor, the model should assign the highest probability to its correct positive.

**Why it is effective:** Every positive in the batch serves as a negative for all other anchors. With batch_size=64, each anchor has 1 positive and 63 negatives. No manual negative mining needed.

**Parameters:**
- `scale = 20.0`: Multiplied by similarity scores before softmax. Equivalent to temperature = 1/20 = 0.05. Higher scale = sharper probability distribution = harder training signal.
- `similarity_fct = cos_sim`: Distance function. Cosine similarity is standard.

```python
loss = losses.MultipleNegativesRankingLoss(model, scale=20.0)
```

#### CachedMultipleNegativesRankingLoss

Same as above but uses the **GradCache** algorithm to decouple embedding computation from loss computation. This allows you to use very large effective batch sizes (512, 1024, or more) with the same GPU memory as a small batch.

**Key parameter:** `mini_batch_size = 32` — controls GPU memory by processing embeddings in chunks.

**Tradeoff:** 2-2.4x slower than the non-cached version. Use only when you need batch sizes > 256 and GPU memory is the bottleneck (especially relevant on 12-16 GB consumer GPUs).

```python
loss = losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=32)
```

#### CoSENTLoss

For datasets with continuous similarity scores. Uses a ranking-based objective:

For all pairs (i,j) and (k,l) in a batch where `score(i,j) > score(k,l)`:
`loss = log(1 + exp(similarity(k,l) - similarity(i,j)))`

This encourages the model to preserve the ordering of similarity scores.

```python
loss = losses.CoSENTLoss(model)
```

#### GISTEmbedLoss

Uses a **guide model** (a separate, usually larger embedding model) to identify and filter out false negatives from in-batch negatives. This is important when your corpus has many semantically similar documents — a random in-batch negative might actually be relevant to the anchor.

```python
from sentence_transformers import SentenceTransformer
guide_model = SentenceTransformer("all-MiniLM-L6-v2")
loss = losses.GISTEmbedLoss(model, guide=guide_model)
```

### Meta-Losses (Wrappers)

#### MatryoshkaLoss

Wraps any loss function and trains the model at multiple embedding dimensions simultaneously:

```python
loss = losses.MatryoshkaLoss(
    model,
    losses.MultipleNegativesRankingLoss(model),
    matryoshka_dims=[768, 512, 256, 128, 64]
)
```

After training, you can truncate embeddings to any of the specified dimensions (e.g., use only the first 256 values instead of 768) with graceful degradation. This is useful when you need to trade off embedding storage space vs. quality.

#### AdaptiveLayerLoss

Wraps any loss and trains the model to produce good embeddings from intermediate layers, not just the final layer:

```python
loss = losses.AdaptiveLayerLoss(
    model,
    losses.MultipleNegativesRankingLoss(model),
    n_layers_per_step=1
)
```

After training, you can use fewer transformer layers for faster inference with controlled quality degradation.

---

## 8. Training: What Happens Under the Hood

### The Training Loop, Step by Step

For each training step:

**1. Data Loading**
- The `NoDuplicatesBatchSampler` selects 64 non-overlapping samples.
- The `SentenceTransformerDataCollator` prepends prompts to each text:
  - Questions get the query prompt: `query_prompt + question_text`
  - Passages get the document prompt: `document_prompt + passage_text`
- Texts are tokenized (converted to token IDs, attention masks).

**2. Forward Pass**
- Token IDs pass through the embedding layer (262,144 vocab -> 768 dim).
- Through all 24 transformer layers (with LoRA adapters active).
- Mean pooling reduces `(batch, seq_len, 768)` to `(batch, 768)`.
- Result: 64 query embeddings and 64 document embeddings, each 768-dimensional.

**3. Loss Computation (MultipleNegativesRankingLoss)**
- Compute 64x64 cosine similarity matrix.
- Multiply by `scale=20.0`.
- Apply softmax row-wise (each query's similarities become a probability distribution).
- Compute cross-entropy loss against the target (diagonal = correct positive).
- The loss tells the model: "for query `i`, assign highest probability to positive `i`, not any other positive."

**4. Backward Pass**
- Gradients flow back through the loss, through pooling, through all 24 layers.
- Because of gradient checkpointing, intermediate activations are recomputed during backprop.
- Only the LoRA A and B matrices receive gradient updates (base model is frozen).

**5. Gradient Accumulation**
- With `gradient_accumulation_steps=2`, steps 4 above repeats for a second mini-batch.
- Gradients from both mini-batches are summed.

**6. Optimizer Step**
- AdamW updates the LoRA parameters using the accumulated gradients.
- The learning rate scheduler adjusts the learning rate.

**7. Logging and Evaluation**
- Every 5 steps, the evaluator runs: encodes all queries and corpus, ranks results, computes metrics.

### What Unsloth Optimizes

1. **LoRA Forward Pass**: Fused CUDA kernels combine the `dropout -> A -> B -> scale` operations for SwiGLU patterns.
2. **Gradient Checkpointing**: Instead of storing activations in GPU memory, they are asynchronously copied to CPU pinned memory via CUDA streams, then copied back during the backward pass.
3. **torch.compile**: Compiles the forward pass into optimized Triton kernels, reducing Python overhead and enabling kernel fusion. This works automatically on standard NVIDIA GPUs (T4, A100, RTX 3000/4000/5000 series).

### Memory Breakdown

Here is what to expect on common GPU configurations:

| GPU | VRAM | Model + LoRA | Training Peak | Headroom |
|-----|------|-------------|---------------|----------|
| **T4** (Colab free) | 15 GB | ~7.7 GB | ~11.3 GB | Tight — batch 64 works, 128 may OOM |
| **L4** (Colab paid) | 24 GB | ~3.4 GB | ~7 GB | Comfortable — batch 128 fits |
| **RTX 3060** | 12 GB | ~3.4 GB | ~8 GB | Tight — batch 32, use gradient checkpointing |
| **RTX 3090/4090** | 24 GB | ~3.4 GB | ~7 GB | Comfortable — batch 128 fits |
| **A100 40 GB** | 40 GB | ~3.4 GB | ~7 GB | Abundant — batch 256+ or longer sequences |
| **A100 80 GB / H100** | 80 GB | ~3.4 GB | ~7 GB | Massive — batch 512+ feasible |

**Why does the T4 show higher "Model + LoRA" than others?** The T4 uses float16 (not bfloat16) and has less efficient memory allocation. Ampere+ GPUs benefit from better memory management.

If you hit OOM, reduce `per_device_train_batch_size` first, then `max_seq_length`.

---

## 9. Evaluation Metrics: Understanding the Numbers

### The Metrics Explained

The `InformationRetrievalEvaluator` computes these metrics:

#### Accuracy@k

**Question:** "Is at least one correct document in the top-k retrieved results?"

- `accuracy@1 = 0.883`: For 88.3% of queries, the correct passage was ranked #1.
- `accuracy@3 = 0.9555`: For 95.55% of queries, the correct passage was in the top 3.
- `accuracy@10 = 0.9795`: For 97.95% of queries, the correct passage was in the top 10.

**This is the most intuitive metric.** If your search system shows 10 results, accuracy@10 tells you how often the user will see the correct answer.

#### Precision@k

**Question:** "What fraction of the top-k results are relevant?"

- `precision@1 = 0.883`: Same as accuracy@1 when each query has exactly 1 relevant document.
- `precision@3 = 0.3185`: On average, 1 out of 3 top results is relevant (makes sense — there's only 1 relevant doc per query).

#### Recall@k

**Question:** "What fraction of all relevant documents were found in the top-k?"

With 1 relevant document per query, recall@k equals accuracy@k.

#### MRR@k (Mean Reciprocal Rank)

**Question:** "How high is the correct document ranked, on average?"

- `MRR@10 = 0.9204`: The reciprocal rank is 1/position_of_first_correct_doc.
  - If correct doc is #1: reciprocal rank = 1.0
  - If correct doc is #2: reciprocal rank = 0.5
  - If correct doc is #3: reciprocal rank = 0.333
  - If not in top 10: reciprocal rank = 0.0
  - Average across all queries = MRR

An MRR of 0.92 means the correct document is typically ranked very close to #1.

#### NDCG@k (Normalized Discounted Cumulative Gain)

**Question:** "How well are the results ordered, accounting for position?"

NDCG penalizes relevant documents that appear lower in the ranking. A perfect ranking (all relevant documents at the top) gives NDCG = 1.0.

- `NDCG@10 = 0.935`: Very close to perfect ranking.

#### MAP@k (Mean Average Precision)

**Question:** "Across all relevant documents, how precise is the ranking?"

For each relevant document found, compute precision at that rank, then average.

- `MAP@100 = 0.9213`: High average precision across the full ranking.

### Which Metric to Optimize?

For most retrieval applications:
- **Primary metric:** NDCG@10 (captures ranking quality).
- **Secondary metric:** Accuracy@1 or MRR@10 (captures top-result quality).
- **Sanity check:** Accuracy@10 (should be very high — if it's low, the model is fundamentally not working).

### Interpreting the Notebook's Results

| Metric | Before Training | After Training | Improvement |
|--------|----------------|----------------|-------------|
| accuracy@1 | 0.0595 | 0.883 | +1,384% |
| accuracy@10 | 0.749 | 0.9795 | +31% |
| NDCG@10 | 0.433 | 0.935 | +116% |
| MRR@10 | 0.329 | 0.920 | +180% |

The pre-trained model was essentially performing randomly on this medical domain (5.95% accuracy@1). After just 30 steps of fine-tuning on medical data, it became highly accurate (88.3%). This demonstrates the power of domain-specific fine-tuning.

---

## 10. Saving and Deployment: Every Export Option

### Option 1: LoRA Adapters Only (Smallest, Most Flexible)

```python
model.save_pretrained("embeddinggemma_lora")
model.tokenizer.save_pretrained("embeddinggemma_lora")
```

**Output:** ~50-100 MB (just the adapter weights + tokenizer)
**Pros:** Smallest files. Can swap adapters at runtime. Easy to version control.
**Cons:** Requires loading the base model + adapter separately for inference.

**Loading for inference:**
```python
from unsloth import FastSentenceTransformer
model = FastSentenceTransformer.from_pretrained("embeddinggemma_lora")
```

### Option 2: Merged 16-bit (Full Model, No Adapter Separation)

```python
model.save_pretrained_merged(
    "embeddinggemma_finetune_16bit",
    tokenizer=model.tokenizer,
    save_method="merged_16bit"
)
```

**Output:** ~600 MB (full model weights in float16)
**What happens:** LoRA weights are mathematically merged into the base weights: `W_merged = W_base + (B @ A) * scaling`. The result is a single model with no adapter overhead.
**Pros:** Standard model format. No LoRA loading overhead at inference. Required for GGUF conversion.
**Cons:** Larger files. Cannot separate the adapter later.

### Option 3: Merged 4-bit

```python
model.save_pretrained_merged(
    "embeddinggemma_finetune_4bit",
    tokenizer=model.tokenizer,
    save_method="merged_4bit_forced"
)
```

**Output:** ~150-200 MB (4-bit quantized weights)
**Warning:** Causes accuracy loss. Use only as a final step for memory-constrained inference. Do NOT convert to GGUF from 4-bit merged (double quantization).

### Option 4: GGUF (For llama.cpp, Ollama, LM Studio)

```python
model.save_pretrained_gguf("embeddinggemma_finetune")
```

**Output:** Single `.gguf` file
**Default quantization:** `q8_0` (8-bit)

**Available quantization methods:**

| Method | Quality | Size | Speed | Recommendation |
|--------|---------|------|-------|----------------|
| `f16` | Lossless | Large | Slow | Reference only |
| `bf16` | Lossless | Large | Slow | Reference only |
| `q8_0` | Near-lossless | Medium | Fast | Good default |
| `q6_k` | Excellent | Smaller | Faster | Quality-focused |
| **`q5_k_m`** | Very good | Small | Fast | **Recommended balance** |
| **`q4_k_m`** | Good | Smallest | Fastest | **Recommended for production** |
| `q4_k_s` | Good | Smallest | Fastest | Slightly less quality than q4_k_m |
| `q3_k_m` | Acceptable | Tiny | Fastest | Quality-constrained environments |
| `q2_k` | Degraded | Tiniest | Fastest | Not recommended for embeddings |

**Multiple quantizations at once:**
```python
model.push_to_hub_gguf(
    "username/embeddinggemma_finetune",
    quantization_method=["q4_k_m", "q8_0", "q5_k_m"],
    token="YOUR_HF_TOKEN",
)
```

### Option 5: Push to Hugging Face Hub

```python
# LoRA adapters only
model.push_to_hub("username/embeddinggemma_lora", token="YOUR_HF_TOKEN")

# Merged model
model.push_to_hub_merged(
    "username/embeddinggemma_16bit",
    tokenizer=model.tokenizer,
    save_method="merged_16bit",
    token="YOUR_HF_TOKEN"
)

# GGUF
model.push_to_hub_gguf(
    "username/embeddinggemma_gguf",
    quantization_method="q4_k_m",
    token="YOUR_HF_TOKEN"
)
```

### Choosing the Right Export Format

| Deployment Target | Recommended Format |
|-------------------|--------------------|
| Python inference (same machine) | LoRA adapters or merged 16-bit |
| Python inference (production server) | Merged 16-bit |
| llama.cpp / Ollama / LM Studio | GGUF q4_k_m or q5_k_m |
| Sharing on Hugging Face | Merged 16-bit + GGUF |
| Continued fine-tuning | LoRA adapters |
| Mobile / edge devices | GGUF q4_k_m or q3_k_m |

---

## 11. Production Considerations

### 1. Evaluation Beyond Training Metrics

The notebook's evaluator uses a synthetic setup (eval passages as relevant docs). For production, you need:

- **Held-out test set**: Data the model never saw during training or hyperparameter selection.
- **Domain-specific benchmarks**: If you're building a medical retrieval system, test on medical QA benchmarks.
- **Human evaluation**: Have domain experts rate retrieval quality on real queries.
- **A/B testing**: Compare your fine-tuned model against the baseline in production with real users.

### 2. Data Contamination

Ensure your test set has no overlap with your training set. Even partial overlap (same document, different question) can inflate metrics.

### 3. Embedding Dimensionality vs. Storage

768-dimensional float32 embeddings require 3,072 bytes per document. At scale:
- 1 million documents: ~2.9 GB
- 100 million documents: ~286 GB

**Strategies to reduce:**
- Use `MatryoshkaLoss` during training, then truncate to 256 or 128 dimensions.
- Quantize embeddings to int8 (4x reduction) or binary (32x reduction).
- Use approximate nearest neighbor search (FAISS, Annoy, ScaNN).

### 4. Inference Optimization

- **Batch your queries**: Encoding one query at a time is wasteful. Batch 32-128 queries.
- **Pre-compute corpus embeddings**: Encode your entire corpus offline and store in a vector database.
- **Use ONNX or TensorRT**: Export to ONNX for faster inference outside Python.
- **GPU inference**: Keep the model on GPU for production. CPU inference is 10-50x slower.

### 5. When to Retrain

- When your domain shifts (new terminology, new document types).
- When you collect significantly more training data (2x or more).
- When evaluation metrics on fresh data degrade.
- When you change the retrieval task (e.g., from question-answering to document-to-document similarity).

### 6. Hyperparameter Search Checklist

For production models, don't use the notebook defaults blindly. Sweep these parameters:

| Parameter | Values to Try | Priority |
|-----------|--------------|----------|
| `r` (LoRA rank) | 8, 16, 32, 64 | High |
| `learning_rate` | 1e-5, 2e-5, 5e-5 | High |
| `per_device_train_batch_size` | 32, 64, 128 | High |
| `num_train_epochs` | 1, 3, 5 | High |
| `max_seq_length` | 256, 512, 1024 | Medium |
| `lora_alpha` | r, 2*r | Medium |
| `warmup_ratio` | 0.01, 0.03, 0.1 | Low |
| `lr_scheduler_type` | linear, cosine | Low |
| `lora_dropout` | 0, 0.05, 0.1 | Low |
| Loss function | MNRL, CachedMNRL, CoSENT | Medium |

Use your evaluation metric (NDCG@10 or accuracy@1 on a validation set) to select the best combination.

### 7. Full Fine-Tuning vs. LoRA

Consider full fine-tuning (`full_finetuning=True`) when:
- You have >50,000 high-quality training pairs.
- LoRA at rank 64 still underperforms.
- You have ample GPU memory (10x the model size).
- Your target domain is very different from the pre-training data.

LoRA is preferred when:
- You have limited data (< 50,000 pairs).
- You need fast iteration (LoRA trains faster and uses less memory).
- You want to maintain multiple domain-specific adapters on one base model.
- Memory is constrained.

---

## 12. Troubleshooting Common Issues

### `NotImplementedError: Unsloth cannot find any torch accelerator`

**Cause:** CPU-only PyTorch build installed. This is the most common setup issue.
**Fix:** Install CUDA-enabled PyTorch matching your CUDA toolkit version:
```bash
# Check your CUDA version first:
nvidia-smi  # Look for "CUDA Version" in top-right

# Then install the matching PyTorch wheel:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118  # CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121  # CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124  # CUDA 12.4
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126  # CUDA 12.6
```
Verify with:
```python
import torch
print(torch.cuda.is_available())  # Should be True
```

### `RuntimeError: CUDA error: no kernel image is available for execution on the device`

**Cause:** Your PyTorch version was compiled for a different GPU architecture than what you have. This commonly happens with very old or very new GPUs.
**Fix:** Install the latest PyTorch version which supports the widest range of GPU architectures:
```bash
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### `OutOfMemoryError` (GPU memory)

**Fixes (in order of preference):**
1. Reduce `per_device_train_batch_size` (e.g., 64 -> 32 -> 16).
2. Increase `gradient_accumulation_steps` to maintain effective batch size.
3. Reduce `max_seq_length` (e.g., 1024 -> 512).
4. Use `use_gradient_checkpointing = "unsloth"`.
5. Use `load_in_4bit=True` in `from_pretrained`.
6. Reduce LoRA rank `r`.

**Quick reference for common GPUs:**

| GPU | Max Comfortable Batch Size |
|-----|---------------------------|
| T4 (15 GB) | 64 |
| RTX 3060 (12 GB) | 32 |
| RTX 3090/4090 (24 GB) | 128 |
| A100 (40 GB) | 256 |
| A100 (80 GB) | 512 |

### Training loss is NaN or exploding

**Fixes:**
1. Reduce `learning_rate` (try 1e-5 or 5e-6).
2. Increase `warmup_ratio` (try 0.1).
3. Check your data for empty strings or extremely long texts.
4. Ensure `bf16=True` (not `fp16=True`) if your GPU supports bfloat16 (compute capability >= 8).
5. On T4 or older GPUs where bfloat16 is unavailable, float16 is fine for this model — but check for data issues first.

### Training loss decreases but eval metrics get worse (overfitting)

**Fixes:**
1. Reduce `num_train_epochs` or `max_steps`.
2. Increase `lora_dropout` (try 0.05 or 0.1).
3. Reduce LoRA rank `r`.
4. Add more training data.
5. Use early stopping (monitor eval metric, stop when it stops improving).

### `ModuleNotFoundError: No module named 'sentence_transformers'`

**Fix:**
```bash
pip install sentence-transformers
```

### Model produces identical embeddings for different inputs

**Cause:** Model is in eval mode with gradient checkpointing active, or training collapsed.
**Fix:** Ensure model is in eval mode for inference: `model.eval()`. If training collapsed, reduce learning rate and check data quality.

### Colab session disconnects during training

**Cause:** Google Colab has idle timeouts and session time limits (especially on the free tier).
**Fixes:**
1. Save checkpoints frequently: set `save_steps=10` in training arguments.
2. Use `trainer.train(resume_from_checkpoint=True)` to resume after reconnecting.
3. Consider Colab Pro for longer session limits.
4. For long training runs, use a local GPU or cloud VM instead.

---

## 13. Glossary

| Term | Definition |
|------|-----------|
| **Adapter** | Small trainable module inserted into a frozen pre-trained model (e.g., LoRA) |
| **Attention** | Mechanism that lets each token "look at" other tokens to gather context |
| **bfloat16** | 16-bit floating point format with same exponent range as float32, used for stable training |
| **Bidirectional** | Attention that looks at all tokens (past and future), not just past tokens |
| **Causal** | Attention that only looks at past tokens, used in generative models |
| **Compute Capability** | NVIDIA's version number for GPU features; determines which PyTorch features are available (e.g., bfloat16 requires >= 8.0) |
| **Contrastive Learning** | Training approach that brings similar items closer and pushes dissimilar items apart |
| **Cosine Similarity** | Measure of angle between two vectors; 1.0 = identical direction, 0 = perpendicular, -1 = opposite |
| **CUDA** | NVIDIA's parallel computing platform; PyTorch must be installed with matching CUDA version |
| **Embedding** | Fixed-length vector representation of text |
| **Epoch** | One complete pass through all training data |
| **GGUF** | File format for quantized models used by llama.cpp and Ollama |
| **Gradient Accumulation** | Summing gradients over multiple mini-batches before updating weights |
| **Gradient Checkpointing** | Trading compute for memory by recomputing activations during backpropagation |
| **GQA (Grouped Query Attention)** | Attention variant with fewer key-value heads than query heads, reducing memory |
| **In-batch Negatives** | Using other samples in the same batch as negative examples for contrastive learning |
| **LoRA** | Low-Rank Adaptation — fine-tuning method that trains small rank-decomposed matrices alongside frozen weights |
| **Mean Pooling** | Averaging all token embeddings (excluding padding) to get one vector per input |
| **MLP** | Multi-Layer Perceptron — the feed-forward network in each transformer layer |
| **NDCG** | Normalized Discounted Cumulative Gain — ranking quality metric |
| **PEFT** | Parameter-Efficient Fine-Tuning — umbrella term for methods like LoRA |
| **Quantization** | Reducing numerical precision of model weights (e.g., float16 to int4) to save memory and increase speed |
| **Rank (r)** | Dimensionality of the LoRA bottleneck; controls capacity vs. efficiency tradeoff |
| **RMSNorm** | Root Mean Square Normalization — layer normalization variant used in modern transformers |
| **RoPE** | Rotary Position Embeddings — method to encode token positions in attention |
| **Scaling** | Multiplier applied to LoRA updates: `lora_alpha / r` |
| **SDPA** | Scaled Dot-Product Attention — PyTorch's optimized attention implementation |
| **Sliding Window Attention** | Attention limited to a fixed window of nearby tokens for efficiency |
| **SwiGLU** | Gated activation function: `GELU(gate(x)) * value(x)`, used in modern MLPs |
| **torch.compile** | PyTorch's JIT compiler that converts Python code to optimized Triton/CUDA kernels |
| **VRAM** | Video RAM — the GPU's dedicated memory; determines max batch size and model size |
| **Warmup** | Gradually increasing learning rate from 0 during early training steps |

---

## Quick Reference: The Minimum Viable Training Script

For those who want to start training immediately with sensible defaults:

```python
# 1. Install (run once)
# First install CUDA-enabled PyTorch:
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# Then install unsloth:
#   pip install unsloth sentence-transformers

# 2. Load model
from unsloth import FastSentenceTransformer

model = FastSentenceTransformer.from_pretrained(
    model_name="unsloth/embeddinggemma-300m",
    max_seq_length=512,
    full_finetuning=False,
)

# 3. Add LoRA
model = FastSentenceTransformer.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=32,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
    task_type="FEATURE_EXTRACTION",
)

# 4. Load YOUR data (must have two text columns)
from datasets import load_dataset
dataset = load_dataset("your-dataset-here", split="train")

# 5. Train
from sentence_transformers import (
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    losses,
)
from sentence_transformers.training_args import BatchSamplers
from unsloth import is_bf16_supported

loss = losses.MultipleNegativesRankingLoss(model)

trainer = SentenceTransformerTrainer(
    model=model,
    train_dataset=dataset,
    loss=loss,
    args=SentenceTransformerTrainingArguments(
        num_train_epochs=1,
        per_device_train_batch_size=64,  # Reduce to 32 on 12-16 GB GPUs
        gradient_accumulation_steps=2,
        learning_rate=2e-5,
        warmup_ratio=0.03,
        bf16=is_bf16_supported(),
        output_dir="output",
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        lr_scheduler_type="cosine",
        logging_steps=10,
    ),
)

trainer.train()

# 6. Save
model.save_pretrained("my_embedding_model")
model.tokenizer.save_pretrained("my_embedding_model")
```

---

*This guide was written by analyzing the Unsloth, PEFT, sentence-transformers, and transformers source code directly. All parameter descriptions and internal behaviors are verified against the actual implementations.*
