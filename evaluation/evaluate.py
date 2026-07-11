"""
evaluate.py — Milestone 2: Standalone Evaluation Script

Loads the fine-tuned Qwen2.5-0.5B-Instruct model from final_model/ (falling
back to Qwen/Qwen2.5-0.5B-Instruct if final_model/ is missing or empty),
samples question/answer pairs from Data/conversational_val.jsonl (falling
back to the legacy Data/finetune_dataset.jsonl if the conversational
validation file hasn't been populated yet — see
Data/prepare_conversational_dataset.py), and computes:
    - Perplexity (causal LM loss on the answer, conditioned on the question)
    - BLEU       (via the Hugging Face `evaluate` library)
    - ROUGE      (via the Hugging Face `evaluate` library)

Results are printed to stdout and saved to evaluation/evaluation_results.json.

Usage:
    python evaluation/evaluate.py [--sample-size 10] [--max-new-tokens 64]
"""

import sys
import json
import math
import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# When this script is run directly (`python evaluation/evaluate.py`), Python
# auto-prepends its own directory to sys.path. Since this file is itself
# named "evaluate.py", `import evaluate` below would otherwise re-import
# this module instead of the installed Hugging Face `evaluate` package.
# Strip that self-shadowing entry before importing it.
_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR in sys.path:
    sys.path.remove(_THIS_DIR)
import evaluate as hf_evaluate

# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent.parent
MODEL_PATH    = BASE_DIR / "final_model"
FALLBACK_MDL  = "Qwen/Qwen2.5-0.5B-Instruct"
DATASET_PATH  = BASE_DIR / "Data" / "conversational_val.jsonl"
LEGACY_DATASET_PATH = BASE_DIR / "Data" / "finetune_dataset.jsonl"
RESULTS_PATH  = Path(__file__).resolve().parent / "evaluation_results.json"
SYSTEM_MESSAGE = (
    "You are a helpful, friendly, and engaging conversational assistant "
    "that responds naturally, empathetically, and with personality. Keep "
    "replies concise and conversational (2-4 sentences), like a natural "
    "back-and-forth chat rather than a long structured list."
)


# ─────────────────────────────────────────────────────────────
# STEP 1 — Load model (final_model/ first, fallback to base model)
# ─────────────────────────────────────────────────────────────
def load_model():
    has_checkpoint = MODEL_PATH.is_dir() and any(MODEL_PATH.iterdir())
    src = str(MODEL_PATH) if has_checkpoint else FALLBACK_MDL

    if not has_checkpoint:
        print(f"[WARN] No fine-tuned checkpoint found at {MODEL_PATH}")
        print(f"[WARN] Falling back to base model '{FALLBACK_MDL}' for evaluation.")

    print(f"[INFO] Loading model from: {src}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(src)
        model = AutoModelForCausalLM.from_pretrained(src)
        model.eval()
    except Exception as exc:
        print(f"[ERROR] Could not load a model from '{src}': {exc}")
        print("[ERROR] If this is the fallback model, this is likely a network")
        print("[ERROR] restriction preventing download from the Hugging Face Hub.")
        print(f"[ERROR] If this is {MODEL_PATH}, verify it contains a valid Hugging Face")
        print("[ERROR] checkpoint (config.json, weights, tokenizer files).")
        sys.exit(0)

    return tokenizer, model, src


# ─────────────────────────────────────────────────────────────
# STEP 2 — Load a sample of question/answer pairs from the dataset
# ─────────────────────────────────────────────────────────────
def _read_qa_samples(path: Path, sample_size: int) -> list[dict]:
    if not path.exists():
        return []

    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            messages = record.get("messages", [])
            user_msg = next((m.get("content") for m in messages if m.get("role") == "user"), None)
            assistant_msg = next((m.get("content") for m in messages if m.get("role") == "assistant"), None)

            if user_msg and assistant_msg:
                samples.append({"question": user_msg, "reference": assistant_msg})

            if len(samples) >= sample_size:
                break

    return samples


def load_samples(sample_size: int) -> list[dict]:
    samples = _read_qa_samples(DATASET_PATH, sample_size)

    if samples:
        print(f"[INFO] Loaded {len(samples)} sample(s) from {DATASET_PATH}")
        return samples

    print(f"[WARN] No usable samples found in {DATASET_PATH} (missing, empty, or")
    print("[WARN] not yet populated — run Data/prepare_conversational_dataset.py)")
    print(f"[WARN] Falling back to {LEGACY_DATASET_PATH} for evaluation samples.")
    samples = _read_qa_samples(LEGACY_DATASET_PATH, sample_size)

    if not samples:
        print(f"[ERROR] No usable question/answer pairs found in either {DATASET_PATH}")
        print(f"[ERROR] or {LEGACY_DATASET_PATH}")
        sys.exit(1)

    print(f"[INFO] Loaded {len(samples)} sample(s) from {LEGACY_DATASET_PATH}")
    return samples


# ─────────────────────────────────────────────────────────────
# STEP 3 — Perplexity
# ─────────────────────────────────────────────────────────────
def compute_perplexity(tokenizer, model, samples: list[dict]) -> float:
    """
    Causal LMs have no separate encoder/decoder to hand a clean
    (input, target) pair to, so conditional perplexity of the reference
    answer is computed by concatenating prompt+answer tokens into one
    sequence and masking the prompt portion of `labels` with -100 — the
    standard way to score only the answer tokens while still letting the
    model attend to the full prompt (transformers' *ForCausalLM classes
    shift logits/labels internally when `labels` is passed).
    """
    device = next(model.parameters()).device
    losses = []

    for s in samples:
        messages = [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": s["question"]},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)["input_ids"]
        answer_ids = tokenizer(
            s["reference"], return_tensors="pt", truncation=True, max_length=128, add_special_tokens=False
        )["input_ids"]
        if answer_ids.shape[1] < 1:
            continue

        eos = torch.tensor([[tokenizer.eos_token_id]])
        full_ids = torch.cat([prompt_ids, answer_ids, eos], dim=1).to(device)
        labels = full_ids.clone()
        labels[:, :prompt_ids.shape[1]] = -100  # only score the answer + eos, not the prompt

        with torch.no_grad():
            out = model(input_ids=full_ids, labels=labels)
        losses.append(out.loss.item())

    if not losses:
        return float("nan")

    avg_loss = sum(losses) / len(losses)
    return math.exp(avg_loss)


# ─────────────────────────────────────────────────────────────
# STEP 4 — Generate predictions for BLEU / ROUGE
# ─────────────────────────────────────────────────────────────
def generate_predictions(tokenizer, model, samples: list[dict], max_new_tokens: int) -> list[str]:
    device = next(model.parameters()).device
    predictions = []

    for s in samples:
        messages = [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": s["question"]},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(device)

        with torch.no_grad():
            # do_sample=False must be passed explicitly: this checkpoint's own
            # generation_config.json bakes in do_sample=True, which silently
            # applies even if generate() is called without those kwargs —
            # the same class of hidden-default trap as the old BlenderBot
            # min_length=20 issue. Greedy decoding matches src/chatbot.py so
            # evaluation reflects the same behavior users actually see.
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.eos_token_id,
            )

        # Causal LMs continue the prompt rather than decoding a fresh
        # sequence — slice off the prompt tokens before decoding.
        reply_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(reply_ids, skip_special_tokens=True).strip()
        predictions.append(response if response else "[empty]")

    return predictions


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Standalone evaluation script (Perplexity / BLEU / ROUGE)")
    parser.add_argument("--sample-size", type=int, default=10,
                        help="Number of dataset samples to evaluate (default: 10)")
    parser.add_argument("--max-new-tokens", type=int, default=64,
                        help="Max new tokens to generate per sample (default: 64)")
    args = parser.parse_args()

    print("=" * 55)
    print("  Milestone 2 — Evaluation: Perplexity / BLEU / ROUGE")
    print("=" * 55)

    tokenizer, model, model_source = load_model()
    samples = load_samples(args.sample_size)

    print(f"[INFO] Computing perplexity on {len(samples)} sample(s)...")
    perplexity = compute_perplexity(tokenizer, model, samples)

    print(f"[INFO] Generating predictions for BLEU/ROUGE on {len(samples)} sample(s)...")
    predictions = generate_predictions(tokenizer, model, samples, args.max_new_tokens)
    references = [s["reference"] for s in samples]

    bleu_metric = hf_evaluate.load("bleu")
    rouge_metric = hf_evaluate.load("rouge")

    bleu_result = bleu_metric.compute(predictions=predictions, references=[[r] for r in references])
    rouge_result = rouge_metric.compute(predictions=predictions, references=references)

    results = {
        "model_source": model_source,
        "num_samples": len(samples),
        "perplexity": perplexity,
        "bleu": bleu_result,
        "rouge": rouge_result,
        "sample_predictions": [
            {"question": s["question"], "reference": s["reference"], "prediction": p}
            for s, p in zip(samples, predictions)
        ],
    }

    print("\n" + "=" * 55)
    print("  RESULTS")
    print("=" * 55)
    print(f"Model source : {model_source}")
    print(f"Samples      : {len(samples)}")
    print(f"Perplexity   : {perplexity:.4f}" if perplexity == perplexity else "Perplexity   : N/A (no valid samples)")
    print(f"BLEU         : {bleu_result['bleu']:.4f}")
    print(f"ROUGE-1      : {rouge_result['rouge1']:.4f}")
    print(f"ROUGE-2      : {rouge_result['rouge2']:.4f}")
    print(f"ROUGE-L      : {rouge_result['rougeL']:.4f}")

    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[INFO] Full results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
