# NHA-4-177
Auto generated repo 177
# Personalized Chatbot with Dynamic Responses

A DEPI graduation project: an instruction-tuned transformer (Qwen2.5-0.5B-Instruct)
chatbot with multi-turn memory, a Gradio UI, user-feedback logging, and a
continuous-learning retraining pipeline.

## What's in this repo

| Path | Contents |
|---|---|
| `Data/prepare_conversational_dataset.py` | Downloads and merges DailyDialog, BlendedSkillTalk, EmpatheticDialogues, and PersonaChat into `Data/conversational_train.jsonl` / `Data/conversational_val.jsonl`. |
| `Data/finetune_dataset.jsonl` | Legacy single-turn SQuAD-style QA pairs — used only as a fallback if the conversational dataset hasn't been generated yet. |
| `src/chatbot.py` | Main entry point. Loads the model, serves a Gradio chat UI, and logs every exchange + rating to `feedback/chat_logs.csv`. |
| `src/memory.py` | `ConversationMemory` — sliding-window multi-turn context used by `chatbot.py`, exposed both as a flat string (`get_context()`) and as structured `{"role", "content"}` turns (`get_turns()`) for chat-template prompts. |
| `evaluation/evaluate.py` | Standalone evaluation script — computes Perplexity, BLEU, and ROUGE and saves them to `evaluation/evaluation_results.json`. |
| `pipeline/retrain.py` | Continuous-learning script — merges high-rated feedback into the training set and fine-tunes a new model checkpoint. |
| `pipeline/scheduler.py` | Wraps `retrain.py` in a recurring (default: every 24h) validate → retrain → evaluate → notify job via APScheduler. |
| `final_model/` | Where the deployed model + tokenizer are saved/loaded from. **Not included in git** (see `final_model/training_summary.json` for how it was produced). Falls back to `Qwen/Qwen2.5-0.5B-Instruct` if missing or empty. |
| `models/` | Versioned checkpoints produced by `pipeline/retrain.py`. Gitignored. |
| `feedback/` | Runtime-generated `chat_logs.csv` (user ratings) and `pipeline_runs.log`. Gitignored. |
| `chatbot-conversational.ipynb` | Kaggle notebook covering the full pipeline (data prep, training, evaluation, MLflow, FastAPI) for Qwen2.5-0.5B-Instruct. Run this on Kaggle/Colab to reproduce the model artifacts. |

## Model

The chatbot uses **`Qwen/Qwen2.5-0.5B-Instruct`** (`AutoModelForCausalLM` +
chat template), used pretrained without additional fine-tuning — see
`final_model/training_summary.json` for why. It replaced an earlier
`facebook/blenderbot-400M-distill` baseline after that model was found to
invent an ungrounded self-persona and ignore explicit conversation context
in real multi-turn use; Qwen2.5-0.5B-Instruct was selected from a 5-model
comparison (BlenderBot-400M, SmolLM2-360M-Instruct, Qwen2.5-0.5B-Instruct,
FLAN-T5-base, TinyLlama-1.1B-Chat) as the only candidate with no grounding
failures across a set of probe conversations. `pipeline/retrain.py` remains
available for feedback-driven fine-tuning if desired later.

## Install dependencies

```bash
pip install -r requirements.txt
```

This project uses `transformers>=5.0`, which requires `torch>=2.4` — both are
pinned together in `requirements.txt` to avoid a version mismatch. If this
Python environment is also used for other projects (e.g. spacy, streamlit),
consider using a virtual environment instead of installing globally:

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

## Run the chatbot

```bash
python src/chatbot.py
```

Loads `final_model/` if it exists and is non-empty, otherwise downloads and
uses `Qwen/Qwen2.5-0.5B-Instruct` from Hugging Face. Opens a Gradio UI in your
browser with a text box, a send button, and a 1–5 star rating slider.
`feedback/chat_logs.csv` is created automatically on first run.

## Run evaluation

```bash
python evaluation/evaluate.py [--sample-size 10] [--max-new-tokens 64]
```

Samples question/answer pairs from `Data/conversational_val.jsonl` (falling
back to `Data/finetune_dataset.jsonl` if that hasn't been generated yet),
computes Perplexity, BLEU, and ROUGE against the current model (`final_model/`
or the Qwen2.5-0.5B-Instruct fallback), prints the results, and saves them to
`evaluation/evaluation_results.json`.

> **Note on these metrics:** BLEU/ROUGE/perplexity score how closely a
> response matches one specific reference string. The conversational
> datasets here have short, informal, lowercase reference replies, while an
> instruction-tuned model like Qwen naturally writes fuller, properly
> punctuated sentences — so these scores can look worse even when the
> actual response quality is better. Treat them as one signal among several,
> not a substitute for reading `evaluation_results.json`'s
> `sample_predictions` directly.

## Trigger retraining

```bash
python pipeline/retrain.py [--min-rating 4] [--epochs 1]
```

Merges feedback rows rated `>= min-rating` from `feedback/chat_logs.csv` into
the original dataset, fine-tunes the current model, saves a versioned
checkpoint under `models/`, and updates `final_model/` so `chatbot.py` picks
it up next time. Safe to run even if `feedback/chat_logs.csv` doesn't exist
yet (it just skips the feedback merge).

To automate this on a schedule instead of running it manually:

```bash
python pipeline/scheduler.py --now         # run once immediately
python pipeline/scheduler.py               # run every 24h (use --interval to change)
```
