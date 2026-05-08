# QUANT SINGULARITY — AI-SLM Intern Screening Project

> A hardened end-to-end AI signal orchestration system for NIFTY 50 options generation using LoRA-adapted TinyLlama, retrieval-augmented regime context, suppression-aware orchestration, and walk-forward robustness evaluation.

---

# Overview

This project implements a production-style trading signal orchestration pipeline built around a lightweight Small Language Model (SLM) fine-tuned for structured options signal generation.

The system is intentionally designed as a realistic trading infrastructure prototype rather than a toy notebook model.

Key characteristics:

- LoRA-adapted TinyLlama inference stack
- Quantized 4-bit NF4 inference on Colab T4 GPU
- Strict JSON-constrained signal generation
- Multi-layer orchestrator safety suppression
- Retrieval-Augmented Generation (RAG)
- Walk-forward evaluation
- Expiry-day and volatility stress testing
- Deterministic inference + parse repair
- Batched GPU-safe generation pipeline
- Robust PEFT compatibility handling across versions

The architecture emphasizes:

- reliability
- observability
- fault tolerance
- regime-awareness
- deployability

rather than maximizing raw directional accuracy.

---

# System Architecture

```text
                ┌─────────────────────┐
                │ Market State Input  │
                └─────────┬───────────┘
                          │
                          ▼
              ┌──────────────────────┐
              │ Orchestrator Layer   │
              │                      │
              │ • ADX Suppression    │
              │ • VIX Breaker        │
              │ • Expiry Suppress    │
              │ • Conviction Filter  │
              └─────────┬────────────┘
                        │
             ┌──────────┴──────────┐
             │                     │
             ▼                     ▼
   ┌────────────────┐    ┌────────────────┐
   │ RAG Retrieval  │    │ SignalPod SLM │
   └────────┬───────┘    └────────┬───────┘
            │                     │
            └──────────┬──────────┘
                       ▼
          ┌─────────────────────────┐
          │ JSON Repair + Validation│
          └────────────┬────────────┘
                       ▼
          ┌─────────────────────────┐
          │ Final Trading Signal    │
          └─────────────────────────┘
```

---

# Core Features

## 1. Quantized LoRA Inference

Base model:

- `TinyLlama/TinyLlama-1.1B-Chat-v1.0`

Inference stack:

- 4-bit NF4 quantization
- double quantization
- PEFT LoRA injection
- float16 compute on T4 GPU
- deterministic generation

The project includes hardened adapter remapping logic to survive:

- PEFT version drift
- nested base_model naming mismatches
- duplicated model prefixes
- adapter checkpoint inconsistencies

---

## 2. Strict JSON-Constrained Signal Generation

The model is forced into structured output generation.

Output schema:

```json
{
  "direction": "CE|PE|NEUTRAL",
  "conviction": 0.0,
  "horizon": "intraday|next_session",
  "signal_id": "uuid",
  "generated_at": "timestamp"
}
```

Hardening layers include:

- forced opening brace logits processor
- balanced-brace stopping criteria
- JSON extraction repair
- malformed quote repair
- schema validation
- fallback neutralization

This reduces hallucinated outputs and makes the model suitable for orchestration pipelines.

---

## 3. Multi-Layer Trading Orchestrator

The orchestrator acts as the system's risk-management layer.

### ADX Suppression

Low-trend environments are automatically neutralized.

```python
ADX < 20 → suppress signal
```

---

### Session-Level VIX Circuit Breaker

High-volatility regimes trigger session suppression.

```python
VIX > μ + 2σ → SESSION_SUPPRESS
```

This prevents unstable model behavior during volatility shocks.

---

### Expiry-Day Hard Suppression

Expiry-day gamma instability is explicitly blocked.

```python
DTE = 0 → EXPIRY_SUPPRESS
```

This intentionally sacrifices throughput for robustness.

---

### Conviction Gating

Low-confidence outputs are downgraded to neutral.

```python
conviction < 0.40 → NEUTRAL
```

---

# Retrieval-Augmented Generation (RAG)

The model supports retrieval-based historical context injection.

Retrieved episodes include:

- historical summaries
- prior outcomes
- regime similarities
- contextual directional behavior

This enables:

- regime-aware reasoning
- context conditioning
- improved conviction calibration

RAG ablation is included in evaluation outputs.

---

# Walk-Forward Evaluation

Evaluation protocol:

- Train window: Days 1–30
- Evaluation window: Days 31–60
- Rolling 5-day windows
- Bootstrap confidence intervals
- High-VIX regime evaluation
- Conviction/accuracy rank correlation

Metrics tracked:

- directional accuracy
- suppression rate
- parse failure rate
- schema failure rate
- conviction Spearman correlation
- high-volatility accuracy

---

# Example Evaluation Output

```text
W01 days=[31, 32, 33, 34, 35]
acc=0.250 [0.135,0.365]
supp=20%

W03 days=[41, 42, 43, 44, 45]
acc=0.462 [0.231,0.769]
supp=80% (ADX suppressions)
```

The system intentionally prioritizes controlled behavior over reckless signal emission.

---

# Stress Testing

The project includes explicit out-of-distribution scenario evaluation.

## Expiry Thursday VIX Spike Scenario

Simulated conditions:

- VIX at +3σ
- DTE = 0
- elevated realized volatility
- low ADX regime

The orchestrator correctly suppresses outputs via:

- expiry suppression
- session suppression
- regime gating

This validates failure-aware system behavior.

---

# Reliability Engineering

This project includes several production-style hardening layers rarely present in research notebooks.

## Included Reliability Features

- safe zip extraction
- deterministic seeding
- CUDA memory hardening
- OOM fallback inference
- PEFT compatibility remapping
- JSON repair pipeline
- retry-on-parse-failure
- schema enforcement
- automatic neutral fallback
- structured logging
- scenario diagnostics
- batched inference safeguards

---

# Repository Structure

```text
qs-slm-project/
│
├── adapter/
│   ├── adapter_config.json
│   └── adapter_model.safetensors
│
├── data/
│   ├── market_states.parquet
│   ├── retrieve.py
│   ├── rag_corpus.jsonl
│   └── finetune_instructions.jsonl
│
├── outputs/
│   ├── eval_results.json
│   ├── rag_ablation.json
│   └── orchestrator_summary.json
│
├── logs/
│   ├── orchestrator_eval.jsonl
│   └── scenario_expiry_thursday.json
│
└── colab_eval.py
```

---

# How To Run

## Environment

Recommended:

- Google Colab
- T4 GPU runtime

---

## Upload Files

Prepare archives locally:

```powershell
Compress-Archive -Path "D:\qs_slm_project\adapter\*" `
                 -DestinationPath "D:\adapter.zip" -Force

Compress-Archive -Path "D:\qs_slm_project\data\*" `
                 -DestinationPath "D:\data.zip" -Force
```

---

## Run

1. Open Colab
2. Enable T4 GPU
3. Paste `colab_eval.py`
4. Run once (dependency install + auto restart)
5. Run again
6. Upload:
   - `adapter.zip`
   - `data.zip`

The system will:

- load model
- inject LoRA weights
- execute walk-forward evaluation
- run RAG ablation
- run stress scenarios
- generate outputs
- download results zip

---

# Generated Outputs

## Evaluation Metrics

```text
outputs/eval_results.json
```

Contains:

- walk-forward metrics
- confidence intervals
- suppression analysis
- regime evaluation

---

## RAG Ablation

```text
outputs/rag_ablation.json
```

Contains:

- no-RAG vs RAG comparison
- conviction deltas
- agreement statistics

---

## Orchestrator Summary

```text
outputs/orchestrator_summary.json
```

Contains:

- reason-code distributions
- suppression rates
- overall label match statistics

---

## Scenario Logs

```text
logs/scenario_expiry_thursday.json
```

Contains:

- stress-test outputs
- failure analysis
- next-step recommendations

---

# Design Philosophy

This project intentionally focuses on:

- orchestration correctness
- reliability engineering
- robustness under stress
- controlled failure behavior
- infrastructure realism

rather than maximizing leaderboard metrics.

The objective is to demonstrate production-oriented AI systems thinking under constrained compute environments.

---

# Future Improvements

Potential next steps:

- multi-pod ensemble routing
- volatility-regime calibration
- isotonic conviction calibration
- dynamic thresholding
- streaming inference
- online retrieval memory
- RL-based orchestration policies
- cross-model consensus voting
- asynchronous execution engine
- portfolio-level risk aggregation

---

# Tech Stack

- Python
- PyTorch
- Transformers
- PEFT
- BitsAndBytes
- TinyLlama
- NumPy
- Pandas
- SciPy

---

# Author

**Sandipan Bhattacherjee**

AI systems engineering, retrieval pipelines, orchestration reliability, and production-oriented LLM infrastructure.

---

# Disclaimer

This repository is a research and engineering prototype.

It is NOT financial advice and should NOT be used for live trading or capital deployment.

The system is intentionally experimental and educational in nature.

---
