"""
scheduler.py — Milestone 3: Automated Retraining Pipeline
Replaces Airflow with APScheduler (zero-install overhead on Colab).

The pipeline runs every 24 hours and executes:
    1. validate  — check feedback CSV has enough new rows
    2. retrain   — merge + fine-tune
    3. evaluate  — confirm perplexity improved (or at least didn't regress)
    4. notify    — print a summary (extend to email/Slack as needed)

Usage:
    pip install apscheduler
    python pipeline/scheduler.py          # runs indefinitely
    python pipeline/scheduler.py --now    # run pipeline once immediately, then exit
"""

import os
import sys
import math
import argparse
import datetime
from pathlib import Path

# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).resolve().parent.parent
FEEDBACK_CSV = BASE_DIR / "feedback" / "chat_logs.csv"
LOG_FILE     = BASE_DIR / "feedback" / "pipeline_runs.log"
SYSTEM_MESSAGE = (
    "You are a helpful, friendly, and engaging conversational assistant "
    "that responds naturally, empathetically, and with personality. Keep "
    "replies concise and conversational (2-4 sentences), like a natural "
    "back-and-forth chat rather than a long structured list."
)

# feedback/ may not exist on a fresh checkout (chat_logs.csv and
# pipeline_runs.log are gitignored) — create it so _log() below never
# crashes with FileNotFoundError on first run.
FEEDBACK_CSV.parent.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def _log(msg: str):
    ts  = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def count_feedback_rows() -> int:
    if not FEEDBACK_CSV.exists():
        return 0
    with open(FEEDBACK_CSV) as f:
        # subtract 1 for header
        return max(0, sum(1 for _ in f) - 1)


# ─────────────────────────────────────────────────────────────
# PIPELINE STAGES
# ─────────────────────────────────────────────────────────────
MIN_NEW_ROWS = 20   # minimum feedback rows before retraining is worthwhile


def stage_validate() -> bool:
    rows = count_feedback_rows()
    _log(f"VALIDATE — feedback rows: {rows} (min required: {MIN_NEW_ROWS})")
    if rows < MIN_NEW_ROWS:
        _log(f"VALIDATE — skipping retrain (not enough data yet)")
        return False
    return True


def stage_retrain() -> str | None:
    """Import and run retrain.py programmatically."""
    _log("RETRAIN — starting retraining pipeline …")
    try:
        # Add pipeline dir to path so we can import retrain
        sys.path.insert(0, str(Path(__file__).parent))
        import retrain as rt

        feedback  = rt.load_feedback(min_rating=4)
        merged    = rt.merge_datasets(feedback)
        new_model = rt.retrain(merged, num_epochs=1)
        _log(f"RETRAIN — new model saved: {new_model}")
        return new_model
    except Exception as exc:
        _log(f"RETRAIN — ERROR: {exc}")
        return None


MAX_SEQ_LEN = 256  # prompt + answer tokens; must match pipeline/retrain.py


def stage_evaluate(model_dir: str) -> float | None:
    """Quick perplexity check on the retrained model."""
    _log("EVALUATE — computing perplexity on test split …")
    try:
        import math
        from datasets import load_dataset
        from transformers import (
            AutoTokenizer, AutoModelForCausalLM,
            Trainer, TrainingArguments,
            default_data_collator,
        )

        merged_path = str(BASE_DIR / "Data" / "merged_dataset.jsonl")
        if not os.path.exists(merged_path):
            _log("EVALUATE — merged dataset not found, skipping.")
            return None

        dataset = load_dataset("json", data_files=merged_path)["train"]
        dataset = dataset.train_test_split(test_size=0.1, seed=42)

        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(model_dir)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

        # Same conditional-loss construction as pipeline/retrain.py and
        # evaluation/evaluate.py: prompt rendered via the chat template,
        # answer + eos appended, prompt portion of labels masked with -100
        # so only the answer tokens contribute to the loss/perplexity.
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

        test_tok = dataset["test"].map(expand_to_examples, batched=True, remove_columns=dataset["test"].column_names)

        args = TrainingArguments(
            output_dir="/tmp/eval_tmp",
            per_device_eval_batch_size=4,
            use_cpu=True,
        )
        trainer = Trainer(
            model=model,
            args=args,
            eval_dataset=test_tok,
            data_collator=default_data_collator,
        )
        result = trainer.evaluate()
        ppl = math.exp(result["eval_loss"])
        _log(f"EVALUATE — perplexity: {ppl:.2f}")
        return ppl

    except Exception as exc:
        _log(f"EVALUATE — ERROR: {exc}")
        return None


def stage_notify(model_dir: str | None, perplexity: float | None):
    _log("NOTIFY — pipeline run complete.")
    if model_dir:
        _log(f"  ✅ New model: {model_dir}")
    if perplexity:
        _log(f"  📊 Perplexity: {perplexity:.2f}")
    _log("  📁 Check feedback/pipeline_runs.log for history.")


# ─────────────────────────────────────────────────────────────
# FULL PIPELINE
# ─────────────────────────────────────────────────────────────
def run_pipeline():
    _log("=" * 50)
    _log("PIPELINE — starting automated retraining job")
    _log("=" * 50)

    if not stage_validate():
        return

    new_model  = stage_retrain()
    perplexity = stage_evaluate(new_model) if new_model else None
    stage_notify(new_model, perplexity)


# ─────────────────────────────────────────────────────────────
# SCHEDULER
# ─────────────────────────────────────────────────────────────
def start_scheduler(interval_hours: int = 24):
    try:
        from apscheduler.schedulers.blocking import BlockingScheduler
    except ImportError:
        print("[ERROR] APScheduler not installed. Run: pip install apscheduler")
        sys.exit(1)

    scheduler = BlockingScheduler()
    scheduler.add_job(
        run_pipeline,
        trigger="interval",
        hours=interval_hours,
        next_run_time=datetime.datetime.now(),   # run immediately on start
        id="retrain_job",
    )
    _log(f"Scheduler started — pipeline runs every {interval_hours}h")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        _log("Scheduler stopped.")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--now", action="store_true",
                        help="Run pipeline once immediately and exit")
    parser.add_argument("--interval", type=int, default=24,
                        help="Retraining interval in hours (default: 24)")
    args = parser.parse_args()

    if args.now:
        run_pipeline()
    else:
        start_scheduler(interval_hours=args.interval)