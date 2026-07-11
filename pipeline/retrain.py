"""
retrain.py — Milestone 3: Continuous Learning Pipeline

Merges the original conversational training dataset (conversational_train.jsonl)
with high-rated entries from feedback/chat_logs.csv, then fine-tunes the
current model and saves a new versioned checkpoint.

Usage (on Colab or local):
    python pipeline/retrain.py [--min-rating 4] [--epochs 1]
"""

import os
import csv
import json
import math
import argparse
import datetime
from pathlib import Path

# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent.parent
MODEL_PATH    = BASE_DIR / "final_model"
FALLBACK_MDL  = "Qwen/Qwen2.5-0.5B-Instruct"
ORIG_DATASET  = BASE_DIR / "Data" / "conversational_train.jsonl"
FEEDBACK_CSV  = BASE_DIR / "feedback" / "chat_logs.csv"
MERGED_JSONL  = BASE_DIR / "Data" / "merged_dataset.jsonl"
MODELS_DIR    = BASE_DIR / "models"

SYSTEM_MESSAGE = (
    "You are a helpful, friendly, and engaging conversational assistant "
    "that responds naturally, empathetically, and with personality. Keep "
    "replies concise and conversational (2-4 sentences), like a natural "
    "back-and-forth chat rather than a long structured list."
)

MODELS_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────
# STEP 1 — Load feedback and filter by minimum rating
# ─────────────────────────────────────────────────────────────
def load_feedback(min_rating: int = 4) -> list[dict]:
    """Return feedback rows whose rating >= min_rating as JSONL records."""
    records = []
    if not FEEDBACK_CSV.exists():
        print("[WARN] No feedback CSV found. Skipping feedback merge.")
        return records

    with open(FEEDBACK_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                if int(row["rating"]) >= min_rating:
                    record = {
                        "messages": [
                            {"role": "system",    "content": SYSTEM_MESSAGE},
                            {"role": "user",      "content": row["question"]},
                            {"role": "assistant", "content": row["answer"]},
                        ]
                    }
                    records.append(record)
            except (ValueError, KeyError):
                continue

    print(f"[INFO] Loaded {len(records)} feedback samples (rating >= {min_rating})")
    return records


# ─────────────────────────────────────────────────────────────
# STEP 2 — Merge original dataset + feedback into one JSONL
# ─────────────────────────────────────────────────────────────
def merge_datasets(feedback_records: list[dict]) -> str:
    """Write merged JSONL and return its path."""
    orig_lines = []
    if ORIG_DATASET.exists():
        with open(ORIG_DATASET, encoding="utf-8") as f:
            orig_lines = f.readlines()
    else:
        print(f"[WARN] Original dataset not found at {ORIG_DATASET}")

    feedback_lines = [json.dumps(r, ensure_ascii=False) + "\n" for r in feedback_records]

    all_lines = orig_lines + feedback_lines
    with open(MERGED_JSONL, "w", encoding="utf-8") as f:
        f.writelines(all_lines)

    print(f"[INFO] Merged dataset: {len(orig_lines)} original + {len(feedback_lines)} feedback = {len(all_lines)} total")
    return str(MERGED_JSONL)


# ─────────────────────────────────────────────────────────────
# STEP 3 — Fine-tune on merged dataset
# ─────────────────────────────────────────────────────────────
MAX_SEQ_LEN = 256  # prompt + answer tokens; generous for this project's short conversational turns


def retrain(merged_path: str, num_epochs: int = 1) -> str:
    from datasets import load_dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        TrainingArguments,
        Trainer,
        default_data_collator,
    )

    # ── Model source: use fine-tuned model if it exists and isn't empty
    has_checkpoint = MODEL_PATH.is_dir() and any(MODEL_PATH.iterdir())
    src = str(MODEL_PATH) if has_checkpoint else FALLBACK_MDL
    if not has_checkpoint:
        print(f"[WARN] No fine-tuned checkpoint found at {MODEL_PATH} (missing or empty).")
        print(f"[WARN] Falling back to base model '{FALLBACK_MDL}'.")
    print(f"[INFO] Base model for retraining: {src}")

    tokenizer = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(src)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # ── Load + expand dataset: one training example per assistant turn,
    # growing conversation history each time (unlike
    # chatbot-conversational.ipynb's load_pairs, which only takes the first
    # user/assistant turn of each conversation — retrain.py has full
    # multi-turn history available from feedback/chat_logs.csv, so it uses
    # all of it). Each example is built by rendering the prompt (system +
    # history so far) through the model's own chat template, appending the
    # target answer + eos, then masking the prompt portion of `labels` with
    # -100 so the causal LM's loss is only computed on the answer tokens it's
    # meant to learn to produce — the same conditional-loss pattern
    # evaluation/evaluate.py uses for perplexity.
    dataset = load_dataset("json", data_files=merged_path)["train"]
    dataset = dataset.train_test_split(test_size=0.1, seed=42)

    def expand_to_examples(batch):
        input_ids_list, labels_list, attn_list = [], [], []
        for messages in batch["messages"]:
            system = next((m["content"] for m in messages if m["role"] == "system"), SYSTEM_MESSAGE)
            history = [{"role": "system", "content": system}]
            for m in messages:
                if m["role"] == "system":
                    continue
                if m["role"] == "user":
                    history.append({"role": "user", "content": m["content"]})
                elif m["role"] == "assistant":
                    prompt = tokenizer.apply_chat_template(
                        history, tokenize=False, add_generation_prompt=True
                    )
                    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                    answer_ids = tokenizer(m["content"], add_special_tokens=False)["input_ids"]
                    answer_ids = answer_ids + [tokenizer.eos_token_id]

                    full = (prompt_ids + answer_ids)[:MAX_SEQ_LEN]
                    labels = ([-100] * len(prompt_ids) + answer_ids)[:MAX_SEQ_LEN]
                    pad_len = MAX_SEQ_LEN - len(full)

                    input_ids_list.append(full + [pad_id] * pad_len)
                    labels_list.append(labels + [-100] * pad_len)
                    attn_list.append([1] * len(full) + [0] * pad_len)

                    history.append({"role": "assistant", "content": m["content"]})
        return {"input_ids": input_ids_list, "labels": labels_list, "attention_mask": attn_list}

    tokenized = dataset.map(expand_to_examples, batched=True, remove_columns=dataset["train"].column_names)

    # ── Versioned output directory
    version = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = str(MODELS_DIR / f"qwen_v{version}")

    training_args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,
        save_steps=500,
        save_total_limit=2,
        logging_steps=50,
        eval_strategy="epoch",
        learning_rate=3e-5,
        weight_decay=0.01,
        fp16=False,
        push_to_hub=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        data_collator=default_data_collator,
    )

    trainer.train()

    # ── Evaluate and report perplexity
    eval_results = trainer.evaluate()
    perplexity = math.exp(eval_results["eval_loss"])
    print(f"[RESULT] Perplexity after retrain: {perplexity:.2f}")

    # ── Save new model version
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"[INFO] New model saved to: {out_dir}")

    # ── Also update final_model so chatbot.py picks it up next time
    model.save_pretrained(str(MODEL_PATH))
    tokenizer.save_pretrained(str(MODEL_PATH))
    print(f"[INFO] final_model/ updated.")

    return out_dir


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Continuous learning retrain script")
    parser.add_argument("--min-rating", type=int, default=4,
                        help="Minimum feedback rating to include (default: 4)")
    parser.add_argument("--epochs", type=int, default=1,
                        help="Number of training epochs (default: 1)")
    args = parser.parse_args()

    print("=" * 55)
    print("  Milestone 3 — Continuous Learning Retraining Pipeline")
    print("=" * 55)

    feedback  = load_feedback(min_rating=args.min_rating)
    merged    = merge_datasets(feedback)
    new_model = retrain(merged, num_epochs=args.epochs)

    print("\n✅ Retraining complete!")
    print(f"   New checkpoint : {new_model}")
    print(f"   final_model/   : updated")


if __name__ == "__main__":
    main()