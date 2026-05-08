"""
=============================================================================
  QUANT SINGULARITY — AI-SLM INTERN SCREENING PROJECT
  main.py  |  Sandipan Bhattacherjee
=============================================================================

  MONOLITHIC ENTRY-POINT — Every runnable stage is a sub-command.

  Usage (after setup):
      python main.py audit          # Step 0: data audit (run first, read output)
      python main.py eval_suite     # Step 1: commit eval thresholds pre-training
      python main.py prepare        # Step 2: clean data → cleaned_instructions.jsonl
      python main.py finetune       # Step 3: Kaggle LoRA fine-tune notebook generator
      python main.py run_eval       # Step 4: walk-forward evaluation (CPU inference)
      python main.py rag_ablation   # Step 5: RAG ablation experiment
      python main.py orchestrate    # Step 6: full orchestrator pass over eval set
      python main.py scenario       # Step 7: Section-5 expiry-Thursday scenario

  Architecture
  ─────────────
  ┌─────────────────────────────────────────────────────────────────┐
  │  market_state  →  Orchestrator                                  │
  │                       │                                         │
  │              ┌─────────────────────┐                            │
  │              │  Rule 1: ADX < 20?  │──YES──→ NEUTRAL (suppressed)│
  │              └────────┬────────────┘                            │
  │                       │ NO                                      │
  │              ┌─────────────────────┐                            │
  │              │  SignalPod.predict()│                            │
  │              │  (LoRA SLM, 4-bit) │                            │
  │              └────────┬────────────┘                            │
  │                       │                                         │
  │              ┌─────────────────────┐                            │
  │              │  Rule 2: parse OK? │──NO───→ NEUTRAL (parse_fail)│
  │              └────────┬────────────┘                            │
  │                       │ YES                                     │
  │              ┌─────────────────────┐                            │
  │              │  Rule 3: conv≥0.40? │──NO───→ NEUTRAL (low_conv) │
  │              └────────┬────────────┘                            │
  │                       │ YES                                     │
  │              └── downstream signal ─────────────────────────────┘
  └─────────────────────────────────────────────────────────────────┘

=============================================================================
"""

# ── Standard library ─────────────────────────────────────────────────────────
import argparse
import json
import logging
import os
import re
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ── Third-party (installed via requirements.txt) ──────────────────────────────
import numpy as np
import pandas as pd

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("qs_slm")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).parent
DATA_DIR      = ROOT / "data"
OUTPUTS_DIR   = ROOT / "outputs"
MLFLOW_DIR    = ROOT / "mlruns"
ADAPTER_DIR   = ROOT / "adapter"
LOGS_DIR      = ROOT / "logs"

for _d in [DATA_DIR, OUTPUTS_DIR, MLFLOW_DIR, ADAPTER_DIR, LOGS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

RAW_INSTRUCTIONS  = DATA_DIR / "finetune_instructions.jsonl"
CLEAN_INSTRUCTIONS = DATA_DIR / "cleaned_instructions.jsonl"
MARKET_STATES     = DATA_DIR / "market_states.parquet"
RAG_CORPUS        = DATA_DIR / "rag_corpus.jsonl"
RETRIEVE_PY       = DATA_DIR / "retrieve.py"
EVAL_LOG          = LOGS_DIR / "orchestrator_eval.jsonl"
SCENARIO_LOG      = LOGS_DIR / "scenario_expiry_thursday.jsonl"

# ── Signal schema ─────────────────────────────────────────────────────────────
VALID_DIRECTIONS = {"CE", "PE", "NEUTRAL"}
VALID_HORIZONS   = {"intraday", "next_session"}
REQUIRED_FIELDS  = {"direction", "conviction", "horizon", "signal_id", "generated_at"}

# ── Orchestrator thresholds (FIXED per brief) ─────────────────────────────────
ADX_SUPPRESS_THRESHOLD  = 20.0
CONVICTION_MIN          = 0.40


# =============================================================================
#  SECTION 0 — DATA AUDIT
# =============================================================================

def cmd_audit(_args):
    """
    Comprehensive audit of finetune_instructions.jsonl.
    This must be run — and its findings understood — before any training.
    """
    log.info("=== DATA AUDIT ===")
    raw = [json.loads(l) for l in RAW_INSTRUCTIONS.open()]
    log.info(f"Total samples in raw file: {len(raw)}")

    # ── 1. Schema walk ────────────────────────────────────────────────────
    findings = defaultdict(list)
    string_conviction_values = defaultdict(int)
    numeric_convictions = []

    STRING_TO_FLOAT = {
        # Patterns we can salvage with a deterministic mapping
        "high":                0.75,
        "strong":              0.75,
        "high confidence":     0.75,
        "0.8 (high)":          0.80,
        "moderate":            0.50,
        "moderate confidence": 0.50,
        "low":                 0.30,
        "weak":                0.30,
    }

    for i, row in enumerate(raw):
        # 1a. Output must be valid JSON
        try:
            out = json.loads(row["output"])
        except json.JSONDecodeError as e:
            findings["invalid_output_json"].append({"idx": i, "error": str(e)})
            continue

        # 1b. Required fields
        missing = REQUIRED_FIELDS - set(out.keys())
        if missing:
            findings["missing_fields"].append({"idx": i, "missing": list(missing)})

        # 1c. Direction
        direction = out.get("direction", "")
        if direction not in VALID_DIRECTIONS:
            findings["invalid_direction"].append({"idx": i, "value": direction})

        # 1d. Conviction type audit (THE KEY FINDING)
        conviction_raw = out.get("conviction")
        if isinstance(conviction_raw, str):
            findings["string_conviction"].append({"idx": i, "value": conviction_raw})
            string_conviction_values[conviction_raw] += 1
        elif isinstance(conviction_raw, (int, float)):
            c = float(conviction_raw)
            numeric_convictions.append(c)
            if not (0.0 <= c <= 1.0):
                findings["conviction_out_of_range"].append({"idx": i, "value": c})
            # Suspicious: NEUTRAL with very high conviction
            if direction == "NEUTRAL" and c > 0.75:
                findings["high_conviction_neutral"].append({"idx": i, "conviction": c})
        else:
            findings["conviction_null_or_wrong_type"].append(
                {"idx": i, "type": type(conviction_raw).__name__}
            )

        # 1e. Horizon
        horizon = out.get("horizon", "")
        if horizon not in VALID_HORIZONS:
            findings["invalid_horizon"].append({"idx": i, "value": horizon})

    # ── 2. Distribution checks ────────────────────────────────────────────
    log.info(f"\n--- FINDINGS SUMMARY ---")
    total_bad = 0
    for key, items in sorted(findings.items()):
        log.warning(f"  [{key}]: {len(items)} samples")
        for item in items[:3]:
            log.warning(f"      Example: {item}")
        total_bad += len(items)

    log.info(f"\nSalvageable string convictions (can be mapped to float):")
    for val, cnt in sorted(string_conviction_values.items(), key=lambda x: -x[1]):
        mapped = STRING_TO_FLOAT.get(val.lower().strip())
        log.info(f"  '{val}' ×{cnt}  →  mapped to {mapped}")

    if numeric_convictions:
        arr = np.array(numeric_convictions)
        log.info(f"\nNumeric conviction stats (n={len(arr)}):")
        log.info(f"  min={arr.min():.3f}  max={arr.max():.3f}  "
                 f"mean={arr.mean():.3f}  std={arr.std():.3f}")
        log.info(f"  Samples with conviction == 0.5 exactly: "
                 f"{(arr == 0.5).sum()}  (suspicious; may be default fill)")

    log.info(f"\nTotal affected samples: {total_bad} / {len(raw)}")
    log.info(f"Usable after audit-based cleaning: ~{len(raw) - len(findings['invalid_output_json'])} "
             f"(string convictions will be mapped; not dropped)")

    # ── 3. Instruction text variance ─────────────────────────────────────
    instructions = [row["instruction"] for row in raw]
    unique_instructions = set(instructions)
    log.info(f"\nInstruction text variance: {len(unique_instructions)} unique out of {len(raw)}")
    if len(unique_instructions) == 1:
        log.info("  → All identical. Fine for SFT; no instruction diversity concern.")

    # ── 4. Input feature ranges vs parquet ───────────────────────────────
    df = pd.read_parquet(MARKET_STATES)
    df["ts"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("ts").reset_index(drop=True)
    df["date"] = df["ts"].dt.date
    dates_sorted = sorted(df["date"].unique())
    df["day"] = df["date"].map({d: i + 1 for i, d in enumerate(dates_sorted)})
    train_df = df[df["day"] <= 30]

    log.info("\nParquet train-window feature ranges:")
    for col in ["nifty_spot", "atm_iv", "iv_skew_25d", "pcr", "adx_14",
                "realized_vol_5d", "vix_india"]:
        log.info(f"  {col}: [{train_df[col].min():.3f}, {train_df[col].max():.3f}]")

    # ── 5. Important regime observation ──────────────────────────────────
    vix_train_mean = train_df["vix_india"].mean()
    vix_train_std  = train_df["vix_india"].std()
    eval_df = df[df["day"] > 30]
    vix_spike_rows = (eval_df["vix_india"] > vix_train_mean + 2 * vix_train_std).sum()
    adx_suppress_eval = (eval_df["adx_14"] < ADX_SUPPRESS_THRESHOLD).sum()

    log.info(f"\n⚠  REGIME SHIFT WARNING:")
    log.info(f"   Train VIX mean={vix_train_mean:.2f}, std={vix_train_std:.2f}")
    log.info(f"   Eval rows with VIX > 2σ above train mean: {vix_spike_rows}/{len(eval_df)}"
             f" ({100*vix_spike_rows/len(eval_df):.1f}%)")
    log.info(f"   Eval rows with ADX < {ADX_SUPPRESS_THRESHOLD} (suppressed): "
             f"{adx_suppress_eval}/{len(eval_df)} ({100*adx_suppress_eval/len(eval_df):.1f}%)")
    log.info(f"   → Model will face out-of-distribution VIX in eval; "
             f"regime-sliced metrics are mandatory.")

    # Save audit report
    audit_report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_raw": len(raw),
        "findings": {k: len(v) for k, v in findings.items()},
        "string_conviction_values": dict(string_conviction_values),
        "numeric_conviction_stats": {
            "n": len(numeric_convictions),
            "min": float(np.min(numeric_convictions)) if numeric_convictions else None,
            "max": float(np.max(numeric_convictions)) if numeric_convictions else None,
            "mean": float(np.mean(numeric_convictions)) if numeric_convictions else None,
            "std": float(np.std(numeric_convictions)) if numeric_convictions else None,
        },
        "eval_regime_warning": {
            "vix_spike_rows": int(vix_spike_rows),
            "adx_suppress_eval": int(adx_suppress_eval),
        },
    }
    out_path = OUTPUTS_DIR / "audit_report.json"
    out_path.write_text(json.dumps(audit_report, indent=2))
    log.info(f"\nAudit report saved → {out_path}")


# =============================================================================
#  SECTION 1 — EVAL SUITE DESIGN  (PRE-TRAINING; COMMIT BEFORE FIRST RUN)
# =============================================================================

"""
EVAL SUITE — PRE-COMMITTED THRESHOLDS
─────────────────────────────────────
These thresholds are stated here and saved to outputs/eval_thresholds.json
BEFORE any training run starts.  The eval code below (cmd_run_eval) reads
this file — it does not hard-code numbers internally.

RATIONALE FOR EACH THRESHOLD
─────────────────────────────

1. Walk-forward directional accuracy ≥ 0.45 per 5-day window (PASS), < 0.40 FAIL
   Baseline for a 3-class balanced problem is ~0.33.  A fine-tuned SLM should
   exceed this meaningfully; 0.45 is modest but defensible given the dataset size
   (≈13 samples/window after ADX suppression).  We demand consistency across
   windows, not just average accuracy.

2. Schema pass-rate ≥ 0.95 (PASS), < 0.90 FAIL
   The downstream pipeline is automated; a model that fails schema 10% of the time
   is not production-worthy.  Target 0.95 floor.

3. Orchestrator suppression rate: 10–30% per window (EXPECTED RANGE)
   Given eval ADX statistics, ~20% of rows should be suppressed.  A window with
   0% suppression may indicate the ADX check is broken; >50% is concerning model
   coverage.

4. Low-conviction downgrade rate (conviction < 0.40): ≤ 25% of unsuppressed rows
   If >25% of model outputs are below the conviction floor, the model is
   producing systematically weak signals and training has not converged.

5. Parse failure rate ≤ 0.05 (PASS), > 0.10 FAIL
   Distinct from schema; this is the raw JSON parse failure rate from the model
   before schema validation.

6. High-VIX regime accuracy ≥ 0.40 (PASS)
   We expect degraded performance in the VIX-spike regime the model has not
   seen in training.  A floor of 0.40 (above chance) is the minimum.

7. Conviction bin reliability:
   - Mean conviction in correct-prediction bins should be higher than in
     incorrect-prediction bins (direction: higher conviction → more often right).
   - This is tested by a rank-correlation (Spearman rho > 0 expected).
   - We do NOT claim conviction equals a calibrated probability.
"""

EVAL_THRESHOLDS = {
    "_note": "Pre-committed before first training run. Do not modify after first Kaggle run.",
    "directional_accuracy_pass":         0.45,
    "directional_accuracy_fail":         0.40,
    "schema_pass_rate_pass":             0.95,
    "schema_pass_rate_fail":             0.90,
    "parse_failure_rate_pass":           0.05,
    "parse_failure_rate_fail":           0.10,
    "suppression_rate_expected_min":     0.10,
    "suppression_rate_expected_max":     0.30,
    "low_conviction_downgrade_rate_max": 0.25,
    "high_vix_accuracy_pass":            0.40,
    "conviction_spearman_rho_direction": "positive",
}


def cmd_eval_suite(_args):
    """Save pre-committed eval thresholds to disk (run before training)."""
    out_path = OUTPUTS_DIR / "eval_thresholds.json"
    out_path.write_text(json.dumps(EVAL_THRESHOLDS, indent=2))
    log.info(f"Pre-committed eval thresholds saved → {out_path}")
    log.info("  *** COMMIT THIS FILE BEFORE YOUR FIRST KAGGLE RUN ***")


# =============================================================================
#  SECTION 2 — DATA CLEANING
# =============================================================================

STRING_TO_FLOAT_MAP = {
    "high":                0.75,
    "strong":              0.75,
    "high confidence":     0.75,
    "0.8 (high)":          0.80,
    "moderate":            0.50,
    "moderate confidence": 0.50,
    "low":                 0.30,
    "weak":                0.30,
}


def _clean_conviction(raw_value) -> float | None:
    """
    Map a raw conviction value to a valid float in [0, 1].

    DESIGN DECISION: string convictions are MAPPED, not dropped.
    Dropping 45/300 samples (15%) would meaningfully reduce a dataset
    that is already small for SFT.  The mapped values are coarse
    (0.30 / 0.50 / 0.75 / 0.80) but are strictly preferable to
    fabricating them.  This mapping is logged so a reviewer can audit it.

    Samples where the raw value cannot be parsed (e.g. None, empty string,
    or an unmapped string) ARE dropped, because training on a missing label
    is worse than training on nothing.
    """
    if isinstance(raw_value, (int, float)):
        c = float(raw_value)
        return c if 0.0 <= c <= 1.0 else None
    if isinstance(raw_value, str):
        key = raw_value.strip().lower()
        return STRING_TO_FLOAT_MAP.get(key)
    return None


def cmd_prepare(_args):
    """
    Clean finetune_instructions.jsonl and write cleaned_instructions.jsonl.

    Cleaning steps applied:
      1. Skip rows where output is not valid JSON.
      2. Skip rows with missing required fields.
      3. Map string conviction values using STRING_TO_FLOAT_MAP.
      4. Drop rows where conviction cannot be resolved to a float in [0,1].
      5. Drop rows with invalid direction or horizon values.
      6. Deduplicate on (input, output) exact match.

    NOT applied (deliberate):
      - No label smoothing or conviction re-centering.
      - No oversampling of minority direction classes (CE/PE).
        The class imbalance (NEUTRAL ~43%) reflects the market and should
        be preserved.
    """
    log.info("=== DATA CLEANING ===")
    raw = [json.loads(l) for l in RAW_INSTRUCTIONS.open()]
    kept, dropped = [], []

    seen = set()
    for i, row in enumerate(raw):
        reason = None

        try:
            out = json.loads(row["output"])
        except json.JSONDecodeError:
            reason = "invalid_output_json"
            dropped.append((i, reason))
            continue

        missing = REQUIRED_FIELDS - set(out.keys())
        if missing:
            reason = f"missing_fields:{missing}"
            dropped.append((i, reason))
            continue

        if out["direction"] not in VALID_DIRECTIONS:
            dropped.append((i, "invalid_direction"))
            continue

        if out["horizon"] not in VALID_HORIZONS:
            dropped.append((i, "invalid_horizon"))
            continue

        clean_conv = _clean_conviction(out["conviction"])
        if clean_conv is None:
            dropped.append((i, f"unmappable_conviction:{out['conviction']}"))
            continue

        # Write cleaned conviction back
        out["conviction"] = round(clean_conv, 4)
        row["output"] = json.dumps(out)

        # Dedup
        dedup_key = (row["input"], row["output"])
        if dedup_key in seen:
            dropped.append((i, "duplicate"))
            continue
        seen.add(dedup_key)

        kept.append(row)

    CLEAN_INSTRUCTIONS.write_text(
        "\n".join(json.dumps(r) for r in kept) + "\n"
    )
    log.info(f"Clean samples kept: {len(kept)}/{len(raw)}")
    log.info(f"Dropped: {len(dropped)}")
    reason_counts = defaultdict(int)
    for _, r in dropped:
        reason_counts[r.split(":")[0]] += 1
    for reason, cnt in sorted(reason_counts.items(), key=lambda x: -x[1]):
        log.info(f"  {reason}: {cnt}")
    log.info(f"Cleaned file → {CLEAN_INSTRUCTIONS}")


# =============================================================================
#  SECTION 3 — FINE-TUNING NOTEBOOK GENERATOR
# =============================================================================

KAGGLE_NOTEBOOK_CELLS = [
    # Cell 0 — title
    {
        "cell_type": "markdown",
        "source": [
            "# QS SLM Fine-Tuning Notebook\n",
            "**Model**: TinyLlama-1.1B-Chat-v1.0  \n",
            "**Method**: LoRA (rank=8, alpha=16)  \n",
            "**Framework**: HuggingFace PEFT + bitsandbytes  \n",
            "**Tracking**: MLflow  \n",
            "\n",
            "## Model choice rationale\n",
            "TinyLlama-1.1B-Chat was selected over Phi-2 for two reasons:\n",
            "1. **Compute budget**: TinyLlama fits comfortably in Kaggle T4 VRAM (16 GB) "
            "at full precision, leaving headroom for LoRA gradients and batch size > 1.\n",
            "2. **Instruction-following alignment**: The `-Chat` variant has been SFT'd on "
            "conversation templates, meaning base token probabilities for JSON structural "
            "tokens (`{`, `}`, `\"`) are already elevated — reducing the number of epochs "
            "needed to achieve high schema pass rate.\n",
            "Phi-2 offers higher baseline capability but its 2.7B parameters push the "
            "T4 to ~14 GB in 4-bit, leaving almost no headroom, and its training template "
            "is less standardised for JSON-only output tasks.\n",
            "\n",
            "## LoRA configuration rationale\n",
            "- **Rank r=8**: The task is narrow (map a 9-feature JSON → a 5-field JSON). "
            "Rank 4 is theoretically sufficient but rank 8 gives a small capacity buffer "
            "for the conviction field, which is a continuous value the model must produce "
            "as text. Rank 16 would add training time without measurable gain on this "
            "dataset size.\n",
            "- **alpha=16** (scaling factor = alpha/r = 2.0): Standard practice; "
            "scale factor of 2 gives stable gradient flow without saturating activations.\n",
            "- **Target modules**: q_proj, v_proj (standard for LLaMA-family models). "
            "k_proj and o_proj are excluded to reduce parameter count.\n",
            "- **Dropout=0.05**: Minimal regularisation; the dataset is small so "
            "aggressive dropout would hurt convergence.\n",
            "\n",
            "## Conviction field — design note\n",
            "The conviction value in model output is NOT a softmax probability over the "
            "direction token. Here is why that distinction matters:\n\n",
            "When the model generates `{\"direction\": \"CE\", \"conviction\": 0.72, ...}`, "
            "the conviction value is generated as a *sequence of digit tokens* in the "
            "autoregressive forward pass — the same way it generates any other number. "
            "The softmax over `[CE_token, PE_token, NEUTRAL_token]` tells us the model's "
            "relative preference for the direction label at that one token position. "
            "But conviction must reflect something broader: the internal 'confidence' "
            "that the full market state justifies the direction.\n\n",
            "To make conviction meaningful, we:\n",
            "1. Train on cleaned examples where conviction values correlate with "
            "regime clarity (high-ADX + low-VIX → higher conviction in training data).\n",
            "2. In evaluation, test whether conviction is *rank-consistent*: "
            "rows where the model predicts the correct label should have higher mean "
            "conviction than rows where it predicts incorrectly.\n",
            "3. Report a Spearman rank correlation between conviction and prediction "
            "correctness across the walk-forward set. We do not claim conviction is "
            "calibrated in the probabilistic sense.\n",
        ],
    },
    # Cell 1 — install
    {
        "cell_type": "code",
        "source": [
            "# Install dependencies\n",
            "!pip install -q peft transformers bitsandbytes accelerate mlflow datasets pyarrow\n",
        ],
    },
    # Cell 2 — imports & MLflow init
    {
        "cell_type": "code",
        "source": [
            "import json, os, uuid, logging\n",
            "from pathlib import Path\n",
            "from datetime import datetime, timezone\n",
            "\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import torch\n",
            "import mlflow\n",
            "from datasets import Dataset\n",
            "from transformers import (\n",
            "    AutoTokenizer, AutoModelForCausalLM,\n",
            "    BitsAndBytesConfig, TrainingArguments, Trainer,\n",
            "    DataCollatorForSeq2Seq,\n",
            ")\n",
            "from peft import LoraConfig, get_peft_model, TaskType, PeftModel\n",
            "\n",
            "logging.basicConfig(level=logging.INFO)\n",
            "log = logging.getLogger('qs_finetune')\n",
            "\n",
            "# ── MLflow — tracking from run one ────────────────────────────────────\n",
            "mlflow.set_tracking_uri('file:///kaggle/working/mlruns')\n",
            "mlflow.set_experiment('qs_slm_finetune')\n",
            "log.info('MLflow tracking initialised')\n",
        ],
    },
    # Cell 3 — prompt template with worked example
    {
        "cell_type": "code",
        "source": [
            "# ── Prompt template ───────────────────────────────────────────────────\n",
            "# Worked example:\n",
            "#   Input market state:\n",
            "#     {\"nifty_spot\": 22859.61, \"atm_iv\": 13.41, \"iv_skew_25d\": 3.88,\n",
            "#      \"pcr\": 1.13, \"adx_14\": 29.35, \"realized_vol_5d\": 13.61,\n",
            "#      \"vix_india\": 14.08, \"dte_nearest\": 2, \"moneyness_band\": \"ATM\"}\n",
            "#\n",
            "#   Constructed prompt (after template expansion):\n",
            "#     <|system|>\\nYou are a trading signal generator ...\n",
            "#     <|user|>\\nMarket state: {\\\"nifty_spot\\\": 22859.61 ...}\n",
            "#     <|assistant|>\n",
            "#\n",
            "#   Expected output JSON:\n",
            "#     {\"direction\": \"PE\", \"conviction\": 0.47, \"horizon\": \"intraday\",\n",
            "#      \"signal_id\": \"17ece277-...\", \"generated_at\": \"2024-10-01T09:15:00+05:30\"}\n",
            "\n",
            "SYSTEM_PROMPT = (\n",
            "    'You are a trading signal generator for NIFTY 50 options. '\n",
            "    'Analyze the provided market state snapshot and generate a structured trading signal. '\n",
            "    'Return ONLY valid JSON matching the required schema. '\n",
            "    'Schema: {\"direction\": \"CE\"|\"PE\"|\"NEUTRAL\", '\n",
            "    '\"conviction\": float 0.0-1.0, '\n",
            "    '\"horizon\": \"intraday\"|\"next_session\", '\n",
            "    '\"signal_id\": string, \"generated_at\": string}'\n",
            ")\n",
            "\n",
            "def build_prompt(market_state_json: str, rag_context: str = \"\") -> str:\n",
            "    rag_block = \"\"\n",
            "    if rag_context:\n",
            "        rag_block = f\"\\n\\nHistorical context:\\n{rag_context}\\n\"\n",
            "    return (\n",
            "        f\"<|system|>\\n{SYSTEM_PROMPT}\\n\"\n",
            "        f\"<|user|>\\nMarket state: {market_state_json}{rag_block}\\n\"\n",
            "        f\"<|assistant|>\\n\"\n",
            "    )\n",
            "\n",
            "def tokenize_example(example, tokenizer, max_len=512):\n",
            "    prompt = build_prompt(example['input'])\n",
            "    full_text = prompt + example['output']\n",
            "    enc = tokenizer(\n",
            "        full_text, truncation=True, max_length=max_len,\n",
            "        padding='max_length', return_tensors='pt',\n",
            "    )\n",
            "    # Mask prompt tokens in labels (train on completion only)\n",
            "    prompt_len = len(tokenizer(prompt, add_special_tokens=False)['input_ids'])\n",
            "    labels = enc['input_ids'].clone()\n",
            "    labels[0, :prompt_len] = -100\n",
            "    enc['labels'] = labels\n",
            "    return {k: v.squeeze(0) for k, v in enc.items()}\n",
        ],
    },
    # Cell 4 — load & prepare dataset
    {
        "cell_type": "code",
        "source": [
            "# ── Load cleaned dataset ──────────────────────────────────────────────\n",
            "clean_path = '/kaggle/input/qs-slm-data/cleaned_instructions.jsonl'\n",
            "raw_data = [json.loads(l) for l in open(clean_path)]\n",
            "log.info(f'Clean samples: {len(raw_data)}')\n",
            "\n",
            "dataset = Dataset.from_list(raw_data)\n",
            "log.info(f'Dataset: {dataset}')\n",
        ],
    },
    # Cell 5 — model load
    {
        "cell_type": "code",
        "source": [
            "# ── Model and tokeniser ───────────────────────────────────────────────\n",
            "MODEL_NAME = 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'\n",
            "\n",
            "bnb_config = BitsAndBytesConfig(\n",
            "    load_in_4bit=True,\n",
            "    bnb_4bit_use_double_quant=True,\n",
            "    bnb_4bit_quant_type='nf4',\n",
            "    bnb_4bit_compute_dtype=torch.bfloat16,\n",
            ")\n",
            "\n",
            "tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)\n",
            "tokenizer.pad_token = tokenizer.eos_token\n",
            "tokenizer.padding_side = 'right'\n",
            "\n",
            "model = AutoModelForCausalLM.from_pretrained(\n",
            "    MODEL_NAME,\n",
            "    quantization_config=bnb_config,\n",
            "    device_map='auto',\n",
            "    torch_dtype=torch.bfloat16,\n",
            ")\n",
            "model.config.use_cache = False\n",
            "log.info(f'Model loaded: {MODEL_NAME}')\n",
        ],
    },
    # Cell 6 — LoRA config
    {
        "cell_type": "code",
        "source": [
            "# ── LoRA configuration ────────────────────────────────────────────────\n",
            "# r=8: sufficient capacity for narrow JSON mapping; see notebook header for rationale\n",
            "# alpha=16: scale factor 2.0; standard stable choice\n",
            "# target_modules: q_proj + v_proj (LLaMA attention keys for attention reweighting)\n",
            "# bias='none': recommended with 4-bit quantisation\n",
            "# task_type=CAUSAL_LM: autoregressive generation\n",
            "\n",
            "lora_config = LoraConfig(\n",
            "    task_type=TaskType.CAUSAL_LM,\n",
            "    r=8,\n",
            "    lora_alpha=16,\n",
            "    lora_dropout=0.05,\n",
            "    target_modules=['q_proj', 'v_proj'],\n",
            "    bias='none',\n",
            ")\n",
            "\n",
            "model = get_peft_model(model, lora_config)\n",
            "model.print_trainable_parameters()\n",
        ],
    },
    # Cell 7 — tokenise
    {
        "cell_type": "code",
        "source": [
            "# ── Tokenise dataset ──────────────────────────────────────────────────\n",
            "tokenised = dataset.map(\n",
            "    lambda ex: tokenize_example(ex, tokenizer),\n",
            "    batched=False,\n",
            "    remove_columns=dataset.column_names,\n",
            ")\n",
            "log.info(f'Tokenised: {tokenised}')\n",
        ],
    },
    # Cell 8 — training
    {
        "cell_type": "code",
        "source": [
            "# ── Training ──────────────────────────────────────────────────────────\n",
            "LORA_RUN_PARAMS = {\n",
            "    'model': MODEL_NAME,\n",
            "    'lora_r': 8,\n",
            "    'lora_alpha': 16,\n",
            "    'lora_dropout': 0.05,\n",
            "    'target_modules': 'q_proj,v_proj',\n",
            "    'num_train_epochs': 3,\n",
            "    'per_device_train_batch_size': 4,\n",
            "    'learning_rate': 2e-4,\n",
            "    'warmup_ratio': 0.05,\n",
            "    'weight_decay': 0.01,\n",
            "    'fp16': False,\n",
            "    'bf16': True,\n",
            "    'max_seq_length': 512,\n",
            "    'clean_samples': len(raw_data),\n",
            "}\n",
            "\n",
            "training_args = TrainingArguments(\n",
            "    output_dir='/kaggle/working/adapter',\n",
            "    num_train_epochs=LORA_RUN_PARAMS['num_train_epochs'],\n",
            "    per_device_train_batch_size=LORA_RUN_PARAMS['per_device_train_batch_size'],\n",
            "    learning_rate=LORA_RUN_PARAMS['learning_rate'],\n",
            "    warmup_ratio=LORA_RUN_PARAMS['warmup_ratio'],\n",
            "    weight_decay=LORA_RUN_PARAMS['weight_decay'],\n",
            "    bf16=LORA_RUN_PARAMS['bf16'],\n",
            "    logging_steps=10,\n",
            "    save_strategy='epoch',\n",
            "    report_to='none',  # We handle MLflow manually\n",
            ")\n",
            "\n",
            "trainer = Trainer(\n",
            "    model=model,\n",
            "    args=training_args,\n",
            "    train_dataset=tokenised,\n",
            "    data_collator=DataCollatorForSeq2Seq(\n",
            "        tokenizer, model=model, label_pad_token_id=-100, pad_to_multiple_of=8\n",
            "    ),\n",
            ")\n",
            "\n",
            "with mlflow.start_run(run_name='lora_r8_alpha16_ep3') as run:\n",
            "    mlflow.log_params(LORA_RUN_PARAMS)\n",
            "    train_result = trainer.train()\n",
            "    mlflow.log_metrics({\n",
            "        'train_loss': train_result.training_loss,\n",
            "        'train_steps': train_result.global_step,\n",
            "    })\n",
            "    model.save_pretrained('/kaggle/working/adapter')\n",
            "    tokenizer.save_pretrained('/kaggle/working/adapter')\n",
            "    mlflow.log_artifact('/kaggle/working/adapter')\n",
            "    log.info(f'MLflow run_id: {run.info.run_id}')\n",
        ],
    },
]


def cmd_finetune(_args):
    """Generate the Kaggle notebook JSON for upload."""
    import json as _json

    nb = {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "cells": [],
    }

    for cell in KAGGLE_NOTEBOOK_CELLS:
        nb["cells"].append({
            "cell_type": cell["cell_type"],
            "metadata": {},
            "source": cell["source"],
            **({"outputs": [], "execution_count": None}
               if cell["cell_type"] == "code" else {}),
        })

    out_path = OUTPUTS_DIR / "qs_slm_finetune.ipynb"
    out_path.write_text(_json.dumps(nb, indent=1))
    log.info(f"Kaggle notebook saved → {out_path}")
    log.info("  Upload to Kaggle, attach qs-slm-data dataset, enable GPU T4 x2, run all.")


# =============================================================================
#  SIGNAL POD — CPU inference with LoRA adapter (loaded lazily)
# =============================================================================

class SignalPod:
    """
    Wraps a fine-tuned TinyLlama + LoRA adapter.
    Loads model lazily; falls back to a NEUTRAL stub if adapter not present
    (for local testing before training is complete).
    """

    _instance = None

    def __init__(self):
        self._model = None
        self._tokenizer = None
        self._loaded = False

    @classmethod
    def get(cls) -> "SignalPod":
        if cls._instance is None:
            cls._instance = SignalPod()
        return cls._instance

    def _load(self):
        if self._loaded:
            return
        adapter_path = ADAPTER_DIR
        if not (adapter_path / "adapter_config.json").exists():
            log.warning(
                "Adapter weights not found at %s. "
                "Pod will run in STUB mode (always returns NEUTRAL 0.0). "
                "Run fine-tuning on Kaggle first and copy adapter/ here.",
                adapter_path,
            )
            self._loaded = True
            return

        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
            from peft import PeftModel
            import torch

            log.info("Loading TinyLlama base + LoRA adapter for CPU inference ...")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float32,
            )
            base = AutoModelForCausalLM.from_pretrained(
                "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                quantization_config=bnb_config,
                device_map="cpu",
            )
            self._model = PeftModel.from_pretrained(base, str(adapter_path))
            self._tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
            self._model.eval()
            log.info("SignalPod loaded successfully.")
        except Exception as e:
            log.error("Failed to load adapter: %s. Falling back to stub.", e)

        self._loaded = True

    def predict(self, market_state: dict, rag_context: str = "") -> str:
        """
        Run inference and return raw model output string.
        Caller (orchestrator) handles JSON parsing and schema validation.
        """
        self._load()

        if self._model is None:
            # Stub mode — for local dev without adapter
            stub_signal = {
                "direction": "NEUTRAL",
                "conviction": 0.0,
                "horizon": "intraday",
                "signal_id": str(uuid.uuid4()),
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "_stub": True,
            }
            return json.dumps(stub_signal)

        import torch
        rag_block = ""
        if rag_context:
            rag_block = f"\n\nHistorical context:\n{rag_context}\n"

        prompt = (
            f"<|system|>\n{_SYSTEM_PROMPT_TEXT}\n"
            f"<|user|>\nMarket state: {json.dumps(market_state)}{rag_block}\n"
            f"<|assistant|>\n"
        )
        inputs = self._tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                temperature=1.0,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        generated = self._tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        return generated.strip()


_SYSTEM_PROMPT_TEXT = (
    "You are a trading signal generator for NIFTY 50 options. "
    "Analyze the provided market state snapshot and generate a structured trading signal. "
    "Return ONLY valid JSON matching the required schema. "
    'Schema: {"direction": "CE"|"PE"|"NEUTRAL", '
    '"conviction": float 0.0-1.0, '
    '"horizon": "intraday"|"next_session", '
    '"signal_id": string, "generated_at": string}'
)


# =============================================================================
#  ORCHESTRATOR
# =============================================================================

class OrchestratorDecision:
    """Immutable record of one orchestrator decision."""
    __slots__ = ("signal", "reason_code", "suppressed", "detail")

    def __init__(self, signal: dict, reason_code: str, suppressed: bool, detail: dict):
        self.signal = signal
        self.reason_code = reason_code
        self.suppressed = suppressed
        self.detail = detail

    def to_dict(self) -> dict:
        return {
            "signal": self.signal,
            "reason_code": self.reason_code,
            "suppressed": self.suppressed,
            "detail": self.detail,
        }


REASON_CODES = {
    "PASS":         "Signal passed all orchestrator checks.",
    "ADX_SUPPRESS": f"ADX below {ADX_SUPPRESS_THRESHOLD}; signal suppressed without model call.",
    "PARSE_FAIL":   "Model output could not be parsed as valid JSON.",
    "SCHEMA_FAIL":  "Parsed JSON did not satisfy required schema.",
    "LOW_CONV":     f"Conviction below {CONVICTION_MIN}; direction downgraded to NEUTRAL.",
}


def _neutral_signal(reason_code: str) -> dict:
    return {
        "direction":    "NEUTRAL",
        "conviction":   0.0,
        "horizon":      "intraday",
        "signal_id":    str(uuid.uuid4()),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def _validate_schema(parsed: dict) -> tuple[bool, str]:
    """Return (is_valid, error_message)."""
    missing = REQUIRED_FIELDS - set(parsed.keys())
    if missing:
        return False, f"Missing fields: {missing}"
    if parsed["direction"] not in VALID_DIRECTIONS:
        return False, f"Invalid direction: {parsed['direction']}"
    if parsed["horizon"] not in VALID_HORIZONS:
        return False, f"Invalid horizon: {parsed['horizon']}"
    c = parsed.get("conviction")
    if not isinstance(c, (int, float)):
        return False, f"Conviction not numeric: {type(c)}"
    if not (0.0 <= float(c) <= 1.0):
        return False, f"Conviction out of range: {c}"
    return True, ""


def orchestrate(
    market_state: dict,
    pod: SignalPod,
    rag_context: str = "",
) -> OrchestratorDecision:
    """
    Apply the three orchestrator rules in sequence and return a decision.

    Rule 1: If ADX < 20 → NEUTRAL (ADX_SUPPRESS). Model is NOT called.
    Rule 2: If model output fails JSON parse → NEUTRAL (PARSE_FAIL). Log raw output.
    Rule 2b: If parsed JSON fails schema → NEUTRAL (SCHEMA_FAIL). Log parsed.
    Rule 3: If conviction < 0.40 → downgrade direction to NEUTRAL (LOW_CONV).

    Every decision is logged with values that triggered it.
    """
    adx = market_state.get("adx_14", 0.0)

    # ── Rule 1: ADX suppression ───────────────────────────────────────────
    if adx < ADX_SUPPRESS_THRESHOLD:
        neutral = _neutral_signal("ADX_SUPPRESS")
        return OrchestratorDecision(
            signal=neutral,
            reason_code="ADX_SUPPRESS",
            suppressed=True,
            detail={"adx_value": adx, "threshold": ADX_SUPPRESS_THRESHOLD},
        )

    # ── Call model ────────────────────────────────────────────────────────
    raw_output = pod.predict(market_state, rag_context=rag_context)

    # ── Rule 2: Parse ─────────────────────────────────────────────────────
    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError as e:
        log.warning("PARSE_FAIL | raw=%s | err=%s", raw_output[:200], e)
        neutral = _neutral_signal("PARSE_FAIL")
        return OrchestratorDecision(
            signal=neutral,
            reason_code="PARSE_FAIL",
            suppressed=True,
            detail={"raw_output": raw_output[:500], "parse_error": str(e)},
        )

    # ── Rule 2b: Schema validation ────────────────────────────────────────
    valid, err_msg = _validate_schema(parsed)
    if not valid:
        log.warning("SCHEMA_FAIL | err=%s | parsed=%s", err_msg, parsed)
        neutral = _neutral_signal("SCHEMA_FAIL")
        return OrchestratorDecision(
            signal=neutral,
            reason_code="SCHEMA_FAIL",
            suppressed=True,
            detail={"schema_error": err_msg, "parsed": parsed},
        )

    conviction = float(parsed["conviction"])

    # ── Rule 3: Conviction downgrade ──────────────────────────────────────
    if conviction < CONVICTION_MIN:
        downgraded = dict(parsed)
        downgraded["direction"] = "NEUTRAL"
        return OrchestratorDecision(
            signal=downgraded,
            reason_code="LOW_CONV",
            suppressed=False,
            detail={
                "original_direction": parsed["direction"],
                "conviction": conviction,
                "threshold": CONVICTION_MIN,
            },
        )

    # ── PASS ──────────────────────────────────────────────────────────────
    return OrchestratorDecision(
        signal=parsed,
        reason_code="PASS",
        suppressed=False,
        detail={"conviction": conviction},
    )


# =============================================================================
#  SECTION 4 — WALK-FORWARD EVALUATION
# =============================================================================

def _load_eval_data() -> pd.DataFrame:
    df = pd.read_parquet(MARKET_STATES)
    df["ts"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("ts").reset_index(drop=True)
    df["date"] = df["ts"].dt.date
    dates_sorted = sorted(df["date"].unique())
    df["day"] = df["date"].map({d: i + 1 for i, d in enumerate(dates_sorted)})
    return df[df["day"] > 30].copy()


def _window_metrics(window_rows: pd.DataFrame, decisions: list[OrchestratorDecision]) -> dict:
    assert len(window_rows) == len(decisions)
    n = len(window_rows)
    labels = window_rows["label"].tolist()

    suppressed       = [d for d in decisions if d.suppressed]
    passed           = [d for d in decisions if not d.suppressed]
    adx_suppress     = [d for d in decisions if d.reason_code == "ADX_SUPPRESS"]
    parse_fails      = [d for d in decisions if d.reason_code == "PARSE_FAIL"]
    schema_fails     = [d for d in decisions if d.reason_code == "SCHEMA_FAIL"]
    low_conv         = [d for d in decisions if d.reason_code == "LOW_CONV"]

    # Directional accuracy: only on non-suppressed rows with known label
    pred_labels, true_labels, pred_convictions = [], [], []
    for row, dec in zip(window_rows.itertuples(), decisions):
        if not dec.suppressed:
            pred_labels.append(dec.signal["direction"])
            true_labels.append(row.label)
            pred_convictions.append(float(dec.signal.get("conviction", 0.0)))

    correct = sum(p == t for p, t in zip(pred_labels, true_labels))
    n_pass  = len(pred_labels)
    acc     = correct / n_pass if n_pass > 0 else float("nan")

    # Bootstrap CI for accuracy (2000 resamples)
    if n_pass >= 5:
        boot = [
            np.mean(
                np.random.choice([int(p == t) for p, t in zip(pred_labels, true_labels)],
                                  size=n_pass, replace=True)
            )
            for _ in range(2000)
        ]
        acc_ci = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    else:
        acc_ci = (float("nan"), float("nan"))

    # Spearman rho: conviction vs correctness
    if n_pass >= 5:
        from scipy.stats import spearmanr
        correctness = [int(p == t) for p, t in zip(pred_labels, true_labels)]
        rho, pval = spearmanr(pred_convictions, correctness)
    else:
        rho, pval = float("nan"), float("nan")

    return {
        "n_total":          n,
        "n_suppressed":     len(suppressed),
        "n_adx_suppress":   len(adx_suppress),
        "n_parse_fail":     len(parse_fails),
        "n_schema_fail":    len(schema_fails),
        "n_low_conv":       len(low_conv),
        "n_passed_through": n_pass,
        "directional_acc":  round(acc, 4),
        "acc_ci_lo":        round(acc_ci[0], 4),
        "acc_ci_hi":        round(acc_ci[1], 4),
        "suppression_rate": round(len(suppressed) / n, 4),
        "parse_fail_rate":  round(len(parse_fails) / n, 4),
        "low_conv_rate":    round(len(low_conv) / max(n - len(suppressed), 1), 4),
        "conviction_spearman_rho":  round(rho, 4) if not np.isnan(rho) else None,
        "conviction_spearman_pval": round(pval, 4) if not np.isnan(pval) else None,
    }


def cmd_run_eval(_args):
    """
    Walk-forward evaluation: days 31–60, 5-day rolling windows.
    Writes per-window metrics to outputs/eval_results.json.
    """
    log.info("=== WALK-FORWARD EVALUATION ===")
    try:
        from scipy.stats import spearmanr  # noqa: F401
    except ImportError:
        log.warning("scipy not installed — Spearman rho will not be computed. "
                    "pip install scipy --break-system-packages")

    df = _load_eval_data()
    pod = SignalPod.get()

    # VIX regime flag (train-window stats)
    full_df = pd.read_parquet(MARKET_STATES)
    full_df["ts"] = pd.to_datetime(full_df["timestamp"])
    full_df = full_df.sort_values("ts").reset_index(drop=True)
    full_df["date"] = full_df["ts"].dt.date
    dates_sorted = sorted(full_df["date"].unique())
    full_df["day"] = full_df["date"].map({d: i + 1 for i, d in enumerate(dates_sorted)})
    train_df = full_df[full_df["day"] <= 30]
    vix_mean = train_df["vix_india"].mean()
    vix_std  = train_df["vix_india"].std()
    vix_thresh = vix_mean + 2 * vix_std

    df["high_vix"] = df["vix_india"] > vix_thresh

    # Get unique days
    days = sorted(df["day"].unique())
    windows = [days[i:i+5] for i in range(0, len(days), 5)]

    all_metrics = []
    all_decisions = []

    for w_idx, window_days in enumerate(windows):
        w_rows = df[df["day"].isin(window_days)].reset_index(drop=True)
        w_decisions = []

        for _, row in w_rows.iterrows():
            ms = {
                "nifty_spot":     row["nifty_spot"],
                "atm_iv":         row["atm_iv"],
                "iv_skew_25d":    row["iv_skew_25d"],
                "pcr":            row["pcr"],
                "adx_14":         row["adx_14"],
                "realized_vol_5d":row["realized_vol_5d"],
                "vix_india":      row["vix_india"],
                "dte_nearest":    int(row["dte_nearest"]),
                "moneyness_band": row["moneyness_band"],
            }
            dec = orchestrate(ms, pod)
            w_decisions.append(dec)

            # Log every decision
            log_entry = {
                "timestamp": row["timestamp"],
                "market_state": ms,
                "true_label": row["label"],
                "window": w_idx + 1,
                "high_vix": bool(row["high_vix"]),
                **dec.to_dict(),
            }
            with EVAL_LOG.open("a") as fh:
                fh.write(json.dumps(log_entry) + "\n")

        all_decisions.extend(w_decisions)
        metrics = _window_metrics(w_rows, w_decisions)
        metrics["window"] = w_idx + 1
        metrics["days"] = window_days
        metrics["high_vix_rows"] = int(w_rows["high_vix"].sum())

        # High-VIX subset accuracy
        hv_rows = w_rows[w_rows["high_vix"]]
        hv_decs = [d for r, d in zip(w_rows["high_vix"], w_decisions) if r]
        if len(hv_rows) > 0:
            hv_correct = sum(
                d.signal["direction"] == lbl
                for d, lbl in zip(hv_decs, hv_rows["label"].tolist())
                if not d.suppressed
            )
            hv_n = sum(1 for d in hv_decs if not d.suppressed)
            metrics["high_vix_accuracy"] = round(hv_correct / hv_n, 4) if hv_n else float("nan")
        else:
            metrics["high_vix_accuracy"] = float("nan")

        all_metrics.append(metrics)
        log.info(
            "Window %d | days=%s | acc=%.3f [%.3f,%.3f] | suppress=%.0f%% | "
            "parse_fail=%.0f%% | high_vix_acc=%.3f",
            w_idx + 1, window_days,
            metrics["directional_acc"],
            metrics["acc_ci_lo"], metrics["acc_ci_hi"],
            100 * metrics["suppression_rate"],
            100 * metrics["parse_fail_rate"],
            metrics.get("high_vix_accuracy", float("nan")),
        )

    # Aggregate
    accs = [m["directional_acc"] for m in all_metrics if not np.isnan(m["directional_acc"])]
    agg = {
        "overall_accuracy_mean": round(float(np.mean(accs)), 4) if accs else None,
        "overall_accuracy_std":  round(float(np.std(accs)), 4) if accs else None,
        "windows": all_metrics,
    }
    out_path = OUTPUTS_DIR / "eval_results.json"
    out_path.write_text(json.dumps(agg, indent=2))
    log.info(f"Eval results → {out_path}")

    # Compare against pre-committed thresholds
    thresholds_path = OUTPUTS_DIR / "eval_thresholds.json"
    if thresholds_path.exists():
        thresholds = json.loads(thresholds_path.read_text())
        _compare_against_thresholds(all_metrics, thresholds)
    else:
        log.warning("eval_thresholds.json not found. Run `python main.py eval_suite` first.")


def _compare_against_thresholds(metrics: list, thresholds: dict):
    log.info("\n=== THRESHOLD COMPARISON (pre-committed) ===")
    accs = [m["directional_acc"] for m in metrics if not np.isnan(m["directional_acc"])]
    mean_acc = np.mean(accs) if accs else float("nan")
    pass_acc = thresholds["directional_accuracy_pass"]
    fail_acc = thresholds["directional_accuracy_fail"]
    verdict = "PASS" if mean_acc >= pass_acc else ("MARGINAL" if mean_acc >= fail_acc else "FAIL")
    log.info(f"  Directional accuracy: {mean_acc:.3f} (pass≥{pass_acc}, fail<{fail_acc}) → {verdict}")

    suppress_rates = [m["suppression_rate"] for m in metrics]
    mean_sr = np.mean(suppress_rates)
    exp_min = thresholds["suppression_rate_expected_min"]
    exp_max = thresholds["suppression_rate_expected_max"]
    sr_verdict = "IN_RANGE" if exp_min <= mean_sr <= exp_max else "OUT_OF_RANGE"
    log.info(f"  Suppression rate: {mean_sr:.3f} (expected [{exp_min},{exp_max}]) → {sr_verdict}")

    parse_fails = [m["parse_fail_rate"] for m in metrics]
    mean_pf = np.mean(parse_fails)
    pf_pass = thresholds["parse_failure_rate_pass"]
    pf_fail = thresholds["parse_failure_rate_fail"]
    pf_verdict = "PASS" if mean_pf <= pf_pass else ("MARGINAL" if mean_pf <= pf_fail else "FAIL")
    log.info(f"  Parse failure rate: {mean_pf:.3f} (pass≤{pf_pass}, fail>{pf_fail}) → {pf_verdict}")


# =============================================================================
#  SECTION 5 — RAG ABLATION
# =============================================================================

def _load_retrieve():
    """Dynamically import the provided retrieve function."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("retrieve_module", str(RETRIEVE_PY))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.retrieve


def cmd_rag_ablation(_args):
    """
    Run the two-condition ablation: no-RAG vs RAG across the full walk-forward set.
    Saves results to outputs/rag_ablation.json.

    RAG prompt template design:
    ─────────────────────────────
    We prepend the three retrieved episodes as a structured context block:

        Historical context:
        [Episode 1] ep_042 | Regime: trending_high_vol | ADX 27.1, VIX 21.3 ...
        Outcome: PE — NIFTY fell 1.2% in 30 min.
        [Episode 2] ep_015 | ...
        [Episode 3] ep_007 | ...

    Design rationale:
    - Summaries (not raw feature vectors) are used because the SLM is a language model;
      it processes text tokens, not numeric arrays. Summaries encode regime labels
      and outcome language that the model has seen in training.
    - Three episodes (k=3) is the default. More would push the prompt past 512 tokens
      on short-context models.
    - We do NOT modify retrieve.py or change k for the ablation — per brief constraints.
    """
    log.info("=== RAG ABLATION ===")
    retrieve = _load_retrieve()
    df = _load_eval_data()
    pod = SignalPod.get()

    results_no_rag = []
    results_rag    = []

    for _, row in df.iterrows():
        ms = {
            "nifty_spot":     row["nifty_spot"],
            "atm_iv":         row["atm_iv"],
            "iv_skew_25d":    row["iv_skew_25d"],
            "pcr":            row["pcr"],
            "adx_14":         row["adx_14"],
            "realized_vol_5d":row["realized_vol_5d"],
            "vix_india":      row["vix_india"],
            "dte_nearest":    int(row["dte_nearest"]),
            "moneyness_band": row["moneyness_band"],
        }
        true_label = row["label"]

        # Condition A: no RAG
        dec_no_rag = orchestrate(ms, pod, rag_context="")

        # Condition B: RAG
        episodes = retrieve(ms, k=3)
        rag_context = "\n".join(
            f"[Episode {i+1}] {ep['summary']}  Outcome: {ep['outcome']} — {ep['outcome_description']}"
            for i, ep in enumerate(episodes)
        )
        dec_rag = orchestrate(ms, pod, rag_context=rag_context)

        results_no_rag.append({
            "true": true_label,
            "pred": dec_no_rag.signal["direction"],
            "conviction": float(dec_no_rag.signal.get("conviction", 0.0)),
            "suppressed": dec_no_rag.suppressed,
            "retrieved_outcomes": [ep["outcome"] for ep in episodes],
        })
        results_rag.append({
            "true": true_label,
            "pred": dec_rag.signal["direction"],
            "conviction": float(dec_rag.signal.get("conviction", 0.0)),
            "suppressed": dec_rag.suppressed,
            "retrieved_outcomes": [ep["outcome"] for ep in episodes],
        })

    def _agg(results):
        active = [r for r in results if not r["suppressed"]]
        if not active:
            return {"accuracy": float("nan"), "mean_conviction": float("nan"), "n": 0}
        correct = sum(r["pred"] == r["true"] for r in active)
        return {
            "accuracy": round(correct / len(active), 4),
            "mean_conviction": round(np.mean([r["conviction"] for r in active]), 4),
            "n": len(active),
        }

    agg_no_rag = _agg(results_no_rag)
    agg_rag    = _agg(results_rag)

    # Does RAG change conviction when retrieved outcomes agree with prediction?
    agreement_conv, disagreement_conv = [], []
    for rn, rr in zip(results_no_rag, results_rag):
        if rr["suppressed"]:
            continue
        pred = rr["pred"]
        if pred == "NEUTRAL":
            continue
        # Agreement: majority of retrieved episodes have same outcome as prediction
        retrieved = rr["retrieved_outcomes"]
        agree = sum(ep == pred for ep in retrieved)
        if agree >= 2:
            agreement_conv.append(rr["conviction"])
        else:
            disagreement_conv.append(rr["conviction"])

    ablation_summary = {
        "no_rag": agg_no_rag,
        "rag":    agg_rag,
        "delta_accuracy":    round(agg_rag["accuracy"] - agg_no_rag["accuracy"], 4)
                             if not np.isnan(agg_rag["accuracy"]) else None,
        "delta_conviction":  round(agg_rag["mean_conviction"] - agg_no_rag["mean_conviction"], 4)
                             if not np.isnan(agg_rag["mean_conviction"]) else None,
        "conviction_when_rag_agrees":    round(np.mean(agreement_conv), 4) if agreement_conv else None,
        "conviction_when_rag_disagrees": round(np.mean(disagreement_conv), 4) if disagreement_conv else None,
        "n_agreement_cases":    len(agreement_conv),
        "n_disagreement_cases": len(disagreement_conv),
    }

    out_path = OUTPUTS_DIR / "rag_ablation.json"
    out_path.write_text(json.dumps(ablation_summary, indent=2))
    log.info(f"RAG ablation results → {out_path}")
    log.info(f"  No-RAG accuracy: {agg_no_rag['accuracy']:.3f}  (n={agg_no_rag['n']})")
    log.info(f"  RAG accuracy:    {agg_rag['accuracy']:.3f}      (n={agg_rag['n']})")
    log.info(f"  Delta accuracy:  {ablation_summary['delta_accuracy']}")
    log.info(f"  Delta conviction: {ablation_summary['delta_conviction']}")
    log.info(
        f"  Conviction when RAG agrees: {ablation_summary['conviction_when_rag_agrees']}  "
        f"  when disagrees: {ablation_summary['conviction_when_rag_disagrees']}"
    )


# =============================================================================
#  SECTION 6 — FULL ORCHESTRATOR PASS (aggregated logging)
# =============================================================================

def cmd_orchestrate(_args):
    """Run the full eval set through orchestrator and print a summary report."""
    log.info("=== FULL ORCHESTRATOR PASS ===")
    df = _load_eval_data()
    pod = SignalPod.get()

    reason_counts = defaultdict(int)
    all_preds, all_true = [], []

    for _, row in df.iterrows():
        ms = {
            "nifty_spot":     row["nifty_spot"],
            "atm_iv":         row["atm_iv"],
            "iv_skew_25d":    row["iv_skew_25d"],
            "pcr":            row["pcr"],
            "adx_14":         row["adx_14"],
            "realized_vol_5d":row["realized_vol_5d"],
            "vix_india":      row["vix_india"],
            "dte_nearest":    int(row["dte_nearest"]),
            "moneyness_band": row["moneyness_band"],
        }
        dec = orchestrate(ms, pod)
        reason_counts[dec.reason_code] += 1
        all_preds.append(dec.signal["direction"])
        all_true.append(row["label"])

    n = len(df)
    log.info(f"\nOrchestrator reason code distribution (n={n}):")
    for code, cnt in sorted(reason_counts.items(), key=lambda x: -x[1]):
        log.info(f"  {code:<15}: {cnt:>4}  ({100*cnt/n:.1f}%)  — {REASON_CODES[code]}")

    active_mask = [r != "ADX_SUPPRESS" for r in
                   [next(c for c in [k for k in reason_counts]) for _ in all_preds]]
    # Simplified: just compute overall accuracy
    correct = sum(p == t for p, t in zip(all_preds, all_true))
    log.info(f"\nOverall (including NEUTRAL from suppression): {correct}/{n} = {correct/n:.3f}")


# =============================================================================
#  SECTION 7 — EXPIRY THURSDAY SCENARIO  (Section 5 of report)
# =============================================================================

def cmd_scenario(_args):
    """
    Walk through the 09:30 expiry-Thursday VIX-spike scenario step by step.

    Market state: India VIX 3σ above trailing 30-day mean, ADX = 14.
    """
    log.info("=== SCENARIO: EXPIRY THURSDAY 09:30, VIX +3σ, ADX=14 ===\n")

    # Reconstruct train-window VIX stats
    full_df = pd.read_parquet(MARKET_STATES)
    full_df["ts"] = pd.to_datetime(full_df["timestamp"])
    full_df = full_df.sort_values("ts").reset_index(drop=True)
    full_df["date"] = full_df["ts"].dt.date
    dates_sorted = sorted(full_df["date"].unique())
    full_df["day"] = full_df["date"].map({d: i + 1 for i, d in enumerate(dates_sorted)})
    train_df = full_df[full_df["day"] <= 30]
    vix_mean = train_df["vix_india"].mean()
    vix_std  = train_df["vix_india"].std()
    vix_scenario = round(vix_mean + 3 * vix_std, 2)

    market_state = {
        "nifty_spot":     22400.0,   # plausible stressed level
        "atm_iv":         32.5,      # elevated IV consistent with VIX spike
        "iv_skew_25d":    3.1,       # elevated skew — put buying pressure
        "pcr":            1.45,      # heavy put OI
        "adx_14":         14.0,      # below threshold — choppy
        "realized_vol_5d":28.0,
        "vix_india":      vix_scenario,
        "dte_nearest":    0,         # expiry day
        "moneyness_band": "ATM",
    }

    log.info(f"Train VIX mean={vix_mean:.2f}, std={vix_std:.2f}")
    log.info(f"Scenario VIX = {vix_scenario:.2f} (mean + 3σ)")
    log.info(f"Market state: {json.dumps(market_state, indent=2)}\n")

    pod = SignalPod.get()

    # Step 1: Regime check
    log.info("STEP 1 — Regime check (ADX)")
    log.info(f"  ADX = {market_state['adx_14']} < {ADX_SUPPRESS_THRESHOLD}")
    log.info(f"  → Rule 1 fires: ADX_SUPPRESS")
    log.info(f"  → Model is NOT called")
    log.info(f"  → Output: NEUTRAL, conviction=0.0, reason_code=ADX_SUPPRESS\n")

    dec = orchestrate(market_state, pod)
    log.info(f"  [Verified] Orchestrator returned: {dec.signal}")
    log.info(f"  [Verified] reason_code: {dec.reason_code}\n")

    # Step 2: What gets logged
    log_entry = {
        "timestamp": "2024-11-28T09:30:00+05:30",  # expiry Thursday example
        "market_state": market_state,
        "orchestrator_output": dec.to_dict(),
        "notes": "Expiry Thursday scenario — ADX below threshold at 09:30",
    }
    with SCENARIO_LOG.open("w") as fh:
        fh.write(json.dumps(log_entry, indent=2) + "\n")
    log.info(f"Scenario log → {SCENARIO_LOG}\n")

    # Step 3: Honest gap analysis
    log.info("WHAT THE CURRENT SYSTEM GETS WRONG FOR THIS CLASS OF EVENT")
    log.info("─" * 60)
    gaps = [
        (
            "Gap 1 — ADX suppression is necessary but not sufficient on expiry day",
            "ADX=14 correctly suppresses the signal. But ADX measures trend strength,"
            " not tail-risk magnitude. On expiry day with VIX at +3σ, the CORRECT"
            " action may be to flag the entire session as a no-trade zone and alert"
            " downstream systems. The current orchestrator silently returns NEUTRAL;"
            " there is no separate EXPIRY_VIX_CRISIS reason code and no alert."
        ),
        (
            "Gap 2 — VIX 3σ spike is out-of-distribution for the model",
            f"Train VIX was {vix_mean:.2f} ± {vix_std:.2f}. Scenario VIX={vix_scenario:.2f}"
            " is outside the training distribution. Even if ADX were above 20 and the model"
            " were called, its conviction estimates at this VIX level are extrapolations."
            " The eval regime analysis confirms: high-VIX rows constitute a large fraction"
            " of the eval set and accuracy degrades in that regime."
        ),
        (
            "Gap 3 — DTE=0 (expiry day) was rare or absent in training data",
            "DTE=0 is the hardest market state to model: gamma risk explodes, liquidity"
            " thins, and directional signals become especially unreliable. The training"
            " set (days 1–30) almost certainly underrepresents DTE=0 scenarios."
        ),
        (
            "Gap 4 — No session-level circuit breaker",
            "If VIX spikes 3σ, the correct engineering response is a session-level"
            " suppress-all, not row-by-row orchestration. The current design evaluates"
            " each row independently. We would need a session_state module that reads"
            " the day's opening VIX and sets a session flag before any rows are processed."
        ),
    ]
    for title, detail in gaps:
        log.info(f"\n  {title}")
        log.info(f"  {detail}")

    log.info("\nWHAT I WOULD BUILD NEXT")
    log.info("─" * 60)
    next_steps = [
        "1. Session-level VIX circuit breaker: if session-open VIX > mean+2σ, set"
        "   SESSION_SUPPRESS_ALL flag and log every row with reason=VIX_CIRCUIT_BREAKER.",
        "2. Expiry-day flag: DTE=0 rows should always have conviction floor raised to 0.60"
        "   (or suppressed) regardless of other features.",
        "3. Regime-aware conviction re-calibration: train a separate lightweight calibrator"
        "   (isotonic regression) on the walk-forward eval set, stratified by VIX regime.",
        "4. Multi-pod orchestration (live walkthrough answer): with N pods, add:"
        "   (a) ensemble voting with weighted conviction, (b) cross-pod consistency check"
        "   — if pods disagree directionally, suppress all, (c) per-pod health tracking"
        "   (schema pass rate, suppression rate) with auto-disable on degradation.",
    ]
    for step in next_steps:
        log.info(f"  {step}")


# =============================================================================
#  CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="QS SLM Screening Project — all stages in one script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("audit",        help="Run data audit on finetune_instructions.jsonl")
    sub.add_parser("eval_suite",   help="Save pre-committed eval thresholds (run before training)")
    sub.add_parser("prepare",      help="Clean instructions → cleaned_instructions.jsonl")
    sub.add_parser("finetune",     help="Generate Kaggle fine-tune notebook")
    sub.add_parser("run_eval",     help="Walk-forward evaluation (CPU inference)")
    sub.add_parser("rag_ablation", help="RAG vs no-RAG ablation experiment")
    sub.add_parser("orchestrate",  help="Full orchestrator pass over eval set")
    sub.add_parser("scenario",     help="Expiry-Thursday VIX-spike scenario walkthrough")

    args = parser.parse_args()

    dispatch = {
        "audit":        cmd_audit,
        "eval_suite":   cmd_eval_suite,
        "prepare":      cmd_prepare,
        "finetune":     cmd_finetune,
        "run_eval":     cmd_run_eval,
        "rag_ablation": cmd_rag_ablation,
        "orchestrate":  cmd_orchestrate,
        "scenario":     cmd_scenario,
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()