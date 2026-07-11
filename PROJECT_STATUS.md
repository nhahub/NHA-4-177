# Project Status — depi-chatbot

_Last audited: 2026-07-04. This document reflects the exact state of the repository on disk at that time — nothing here is assumed or aspirational unless explicitly marked as missing._

---

## 1. Project Tree

```
depi-chatbot/
├── Data/
│   └── finetune_dataset.jsonl      # 131,215-line SQuAD-style QA dataset (single-turn, not conversational)
├── evaluation/
│   └── evaluate.py                 # EMPTY (0 bytes) — no evaluation code exists
├── feedback/                       # EMPTY directory — no chat_logs.csv or pipeline_runs.log yet
├── models/                         # EMPTY directory — no retrained checkpoints saved yet
├── pipeline/
│   ├── retrain.py                  # Continuous-learning fine-tune script (merges feedback + dataset, retrains, saves checkpoint)
│   └── scheduler.py                # APScheduler wrapper that runs retrain.py on a 24h loop
├── src/
│   ├── chatbot.py                  # Gradio chat UI — loads model, generates replies, logs feedback ratings
│   └── memory.py                   # ConversationMemory — sliding window of last N turns for context injection
└── final_model/                    # MISSING — referenced by chatbot.py/retrain.py/scheduler.py but does not exist on disk
```

Notes:
- There is no `README.md`, `requirements.txt`, notebook (`.ipynb`), CI/CD config, or any documentation file anywhere in the repo.
- This directory is **not a git repository** — there is no version history.

---

## 2. File Details

### `Data/finetune_dataset.jsonl`
- **Purpose:** A 131,215-line JSONL file containing single-turn question/answer pairs formatted as chat messages (`system` / `user` / `assistant` roles), covering roughly 457 distinct Wikipedia-style topics (e.g. "2008 Sichuan earthquake", "Zinc", "Josip Broz Tito"). Each record's `system` message frames the topic, the `user` message asks a factual question about it, and the `assistant` message gives a short factual answer. This is effectively a SQuAD-style extractive QA dataset repackaged into a chat schema — it is **not** a multi-turn conversational corpus (not Cornell Movie Dialogues, not Persona-Chat, no persona or dialogue-history structure).
- **Status:** Working (as raw data), but unprocessed — no cleaning, tokenization, normalization, deduplication, or stop-word removal has been applied to it anywhere in the codebase.
- **Dependencies to use it:** None to read it; `pipeline/retrain.py` reads it directly via `datasets.load_dataset("json", ...)`.

### `src/chatbot.py`
- **Purpose:** The main user-facing entry point. On import it loads a causal LM via Hugging Face `transformers` — preferring a local `final_model/` directory, falling back to `microsoft/DialoGPT-medium` if that directory doesn't exist — wraps it with `ConversationMemory` for multi-turn context, builds a prompt from the last 5 turns plus the new user message, generates a reply with sampling (top-k/top-p/temperature/repetition penalty), logs every exchange (question, answer, timestamp, rating) to `feedback/chat_logs.csv`, and exposes all of this through a Gradio `Blocks` UI with a text box, a send button, a 1–5 star rating slider, and a memory-reset button.
- **Status:** Working, but only runnable in fallback mode right now (see dependencies) since `final_model/` does not exist.
- **Dependencies to run:**
  - Python packages: `gradio`, `torch`, `transformers`
  - `memory.py` importable from the same directory (relative import `from memory import ConversationMemory`)
  - Either a `final_model/` directory at the project root (does not currently exist) or internet access to download `microsoft/DialoGPT-medium` from Hugging Face
  - Write access to create `feedback/chat_logs.csv` (directory exists but file does not yet)

### `src/memory.py`
- **Purpose:** Defines `ConversationMemory`, a small class holding a flat list of the last N (default 5) user/assistant turn pairs. `update()` appends a new turn and trims history to `max_turns`, `get_context()` returns the history as a newline-joined string for prompt injection, and `clear()` resets it. This is the project's substitute for a real attention/context mechanism — it is a plain sliding-window buffer, not a learned or model-level attention implementation.
- **Status:** Working — self-contained, no external dependencies, no bugs observed.
- **Dependencies to run:** None (pure Python, no imports beyond the standard library).

### `pipeline/retrain.py`
- **Purpose:** Implements the "continuous learning" retraining flow: `load_feedback()` reads `feedback/chat_logs.csv` and keeps only rows with `rating >= min-rating` (default 4); `merge_datasets()` concatenates those feedback rows (reformatted as chat `messages`) onto the end of `Data/finetune_dataset.jsonl` and writes the result to `Data/merged_dataset.jsonl`; `retrain()` loads the current model (`final_model/` if present, else `microsoft/DialoGPT-medium`), tokenizes the merged dataset, fine-tunes it with Hugging Face `Trainer` for N epochs, computes perplexity (`exp(eval_loss)`) on a 10% held-out split, and saves the new checkpoint both to a timestamped folder under `models/` and back into `final_model/` so `chatbot.py` picks it up on next load. Runnable standalone via `python pipeline/retrain.py [--min-rating 4] [--epochs 1]`.
- **Status:** Working as code, but never actually executed in this repo — there is no `Data/merged_dataset.jsonl`, no `feedback/chat_logs.csv` to read from, and no checkpoints under `models/`, so this script has not produced any output artifacts yet.
- **Dependencies to run:**
  - Python packages: `datasets`, `transformers` (with `Trainer`, `TrainingArguments`, `DataCollatorForLanguageModeling`)
  - `Data/finetune_dataset.jsonl` (present)
  - `feedback/chat_logs.csv` (absent — script degrades gracefully and skips feedback merge with a warning if missing)
  - Enough disk space / compute (GPU recommended) to fine-tune DialoGPT-medium

### `pipeline/scheduler.py`
- **Purpose:** Wraps `retrain.py`'s functions into a repeating job using APScheduler. `stage_validate()` checks that `feedback/chat_logs.csv` has at least `MIN_NEW_ROWS` (20) new rows before bothering to retrain; `stage_retrain()` imports `retrain.py` and calls its `load_feedback` → `merge_datasets` → `retrain` chain; `stage_evaluate()` reloads the newly saved model and independently recomputes perplexity on the merged dataset's test split; `stage_notify()` writes a summary line to `feedback/pipeline_runs.log`. `run_pipeline()` chains all four stages, and `start_scheduler()` schedules `run_pipeline` to run every `--interval` hours (default 24) via `BlockingScheduler`, or once immediately with `--now`.
- **Status:** Working as code, but never executed — no `feedback/pipeline_runs.log` exists, confirming this has not been run in this environment.
- **Dependencies to run:**
  - Python package: `apscheduler` (imported lazily inside `start_scheduler`, with a friendly error if missing)
  - Same dependencies as `retrain.py` for the actual retrain/evaluate stages
  - `feedback/chat_logs.csv` with ≥20 rows before it will do anything beyond logging "not enough data yet"

---

## 3. Empty / Missing Items

| Item | State | What needs to go in it |
|---|---|---|
| `evaluation/evaluate.py` | **Empty file (0 bytes)** | A standalone evaluation script — e.g. load a model + test set, compute BLEU/ROUGE/perplexity, and print/save a report. Currently perplexity is only computed inline inside `retrain.py`/`scheduler.py`; there is no reusable, independent evaluation entry point despite the dedicated folder existing. |
| `feedback/` | **Empty directory** | `chat_logs.csv` (created automatically the first time `chatbot.py` runs and someone sends a message) and `pipeline_runs.log` (created automatically the first time `scheduler.py` runs). Right now neither exists because the app has never been run end-to-end in this environment. |
| `models/` | **Empty directory** | Versioned model checkpoints (`dialogpt_v<timestamp>/`), created automatically by `retrain.py` the first time retraining is run. Empty because retraining has never been executed here. |
| `final_model/` | **Does not exist at all** (not even an empty folder) | The actual fine-tuned DialoGPT model + tokenizer files (`config.json`, `pytorch_model.bin`/`model.safetensors`, `tokenizer.json`, etc.). This is the single biggest gap — three scripts (`chatbot.py`, `retrain.py`, `scheduler.py`) all reference this path and all currently fall back to downloading the stock `microsoft/DialoGPT-medium` because it's missing. No fine-tuning has ever actually been run and saved in this project. |
| Root-level docs (`README.md`, `requirements.txt`, any `.ipynb`) | **Do not exist** | Basic project documentation and a pinned dependency list; without `requirements.txt` there is no record of exact package versions (`gradio`, `torch`, `transformers`, `datasets`, `apscheduler`) needed to run anything. |
| Git repository | **Does not exist** | `git init` plus an initial commit, so changes are tracked and CI/CD can eventually be wired up. |

---

## 4. What's Needed to Run the Project Right Now

To get `chatbot.py` running end-to-end (with an actually fine-tuned model, not just the DialoGPT-medium fallback), starting from a completely fresh checkout:

1. **Install dependencies** — there's no `requirements.txt`, so install manually: `pip install torch transformers datasets gradio apscheduler`.
2. **Decide on a real training pass** — there is currently no "train from scratch" script, only `retrain.py` which *fine-tunes an existing model further*. Either:
   - (a) write an initial training script that fine-tunes `microsoft/DialoGPT-medium` on `Data/finetune_dataset.jsonl` and saves the result to `final_model/`, or
   - (b) manually save a copy of `microsoft/DialoGPT-medium` into `final_model/` as a placeholder so the pipeline's "already fine-tuned" assumption holds.
3. **Create the `final_model/` directory** with the trained model + tokenizer files — required before `chatbot.py`, `retrain.py`, or `scheduler.py` will use anything other than the stock Hugging Face fallback.
4. **Run `src/chatbot.py`** (`python src/chatbot.py`) — this will auto-create `feedback/chat_logs.csv` with headers on first launch and start the Gradio UI (`demo.launch(share=True)`).
5. **Have real conversations through the Gradio UI** and submit star ratings so `feedback/chat_logs.csv` accumulates enough rated rows (at least 20, per `MIN_NEW_ROWS` in `scheduler.py`) to make retraining worthwhile.
6. **Run `pipeline/retrain.py`** (`python pipeline/retrain.py --min-rating 4 --epochs 1`) to merge feedback into `Data/merged_dataset.jsonl`, fine-tune, and produce the first real versioned checkpoint under `models/`, which also overwrites `final_model/`.
7. **(Optional) Start `pipeline/scheduler.py`** (`python pipeline/scheduler.py --now` to test once, or without `--now` to run every 24h) to automate steps 5–6 going forward.
8. **Write an evaluation script** in `evaluation/evaluate.py` (currently empty) if BLEU/ROUGE/perplexity reporting is needed outside of the inline perplexity check baked into `retrain.py`/`scheduler.py`.

---

## 5. Milestone Gaps (DEPI Project 2)

| Milestone Name | Status | What's Done | What's Still Needed |
|---|---|---|---|
| **1 — Data Collection & Preprocessing** | Partial | A large (131k-row) QA dataset exists at `Data/finetune_dataset.jsonl`, already formatted as chat `messages`. | Swap in or add a genuinely conversational dataset (Cornell Movie Dialogues, Persona-Chat, or similar) since the current data is single-turn factual QA, not dialogue. No cleaning, tokenization, normalization, or stop-word-removal code exists anywhere. No preprocessing documentation. |
| **2 — Chatbot Development & Training** | Partial | Code is written to load and fine-tune a Hugging Face transformer (DialoGPT via `transformers.AutoModelForCausalLM`), and perplexity is computed inline during retraining (`retrain.py`, `scheduler.py`). | No `final_model/` artifact exists — no fine-tuning run has actually been completed and saved. No initial "train from scratch" script (only incremental `retrain.py`). `evaluation/evaluate.py` is empty. No BLEU or ROUGE computation anywhere. |
| **3 — Advanced Techniques & Integration** | Partial | `ConversationMemory` (`src/memory.py`) gives sliding-window multi-turn context. A feedback-driven continuous-learning pipeline is coded (`pipeline/retrain.py`, `pipeline/scheduler.py`) with rating-based filtering and scheduled re-runs. | No custom/explicit attention mechanism (relies entirely on DialoGPT's built-in architecture). The feedback loop has never actually been executed — `feedback/` and `models/` are empty, so it's unverified end-to-end. |
| **4 — MLOps & Model Management** | Missing | None. | No MLflow or TensorBoard integration anywhere in the code. No REST API (no Flask/FastAPI — only a Gradio UI). No CI/CD config (no `.github/workflows/`, no Jenkinsfile). The project also isn't a git repository yet, so there's no version control to hang CI/CD off of. |
| **5 — Final Report & Demo** | Missing | The Gradio app in `src/chatbot.py` could serve as a live demo once a model exists. | No report document, no presentation/slides, and no standalone demo script exist. The Gradio demo itself can't currently run end-to-end with a real fine-tuned model since `final_model/` doesn't exist — it would only demo the untuned `DialoGPT-medium` fallback. |
