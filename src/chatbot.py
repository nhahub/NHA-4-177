"""
chatbot.py — Milestone 3: Enhanced Chatbot
Loads the fine-tuned Qwen2.5-0.5B-Instruct model (final_model/) from Milestone 2,
wraps it with ConversationMemory for multi-turn context,
logs every exchange to feedback/chat_logs.csv for continuous learning,
and exposes a Gradio UI with a star-rating widget.

Run on Colab:
    !python src/chatbot.py
"""

import os
import sys
import csv
import math
import datetime
import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Ensure this file's own directory is importable regardless of how the
# script is launched (direct run, `python -m`, or `from src.chatbot import *`
# from the project root) — otherwise the bare `from memory import ...` below
# raises ModuleNotFoundError when this module is imported rather than run.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from memory import ConversationMemory

# ─────────────────────────────────────────────────────────────
# 1. PATHS
# ─────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH  = os.path.join(BASE_DIR, "final_model")     # saved by Milestone 2
FALLBACK    = "Qwen/Qwen2.5-0.5B-Instruct"               # used if final_model missing
SYSTEM_MESSAGE = (
    "You are a helpful, friendly, and engaging conversational assistant "
    "that responds naturally, empathetically, and with personality. Keep "
    "replies concise and conversational (2-4 sentences), like a natural "
    "back-and-forth chat rather than a long structured list."
)
FEEDBACK_DIR = os.path.join(BASE_DIR, "feedback")
FEEDBACK_CSV = os.path.join(FEEDBACK_DIR, "chat_logs.csv")

os.makedirs(FEEDBACK_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# 2. LOAD MODEL  (final_model first, fallback to base model)
# ─────────────────────────────────────────────────────────────
def load_model():
    has_checkpoint = os.path.isdir(MODEL_PATH) and bool(os.listdir(MODEL_PATH))
    src = MODEL_PATH if has_checkpoint else FALLBACK

    if not has_checkpoint:
        print(f"[WARN] No fine-tuned checkpoint found at {MODEL_PATH} (missing or empty).")
        print(f"[WARN] Falling back to base model '{FALLBACK}'.")

    print(f"[INFO] Loading model from: {src}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(src)
        model = AutoModelForCausalLM.from_pretrained(src)
        model.eval()
    except Exception as exc:
        print(f"[ERROR] Could not load a model from '{src}': {exc}")
        print("[ERROR] If this is the fallback model, check your internet connection.")
        print(f"[ERROR] If this is {MODEL_PATH}, verify it contains a valid Hugging Face")
        print("[ERROR] checkpoint (config.json, weights, tokenizer files).")
        sys.exit(1)

    return tokenizer, model, src

tokenizer, model, model_source = load_model()
device = next(model.parameters()).device
print(f"[INFO] Model ready. Source: {model_source}")

# ─────────────────────────────────────────────────────────────
# 3. FEEDBACK LOGGER  (Milestone 3 — continuous learning data)
# ─────────────────────────────────────────────────────────────
FEEDBACK_HEADERS = ["timestamp", "question", "answer", "rating"]

def _ensure_csv_headers():
    if not os.path.exists(FEEDBACK_CSV):
        with open(FEEDBACK_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FEEDBACK_HEADERS)
            writer.writeheader()

_ensure_csv_headers()


def log_feedback(question: str, answer: str, rating: int = 5) -> None:
    """Append one row to feedback/chat_logs.csv."""
    row = {
        "timestamp": datetime.datetime.now().isoformat(),
        "question":  question.strip(),
        "answer":    answer.strip(),
        "rating":    rating,
    }
    with open(FEEDBACK_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FEEDBACK_HEADERS)
        writer.writerow(row)

# ─────────────────────────────────────────────────────────────
# 4. GENERATION
# ─────────────────────────────────────────────────────────────
memory = ConversationMemory(max_turns=5)

INPUT_CHAR_LIMIT = 500
MAX_PROMPT_TOKENS = 1024  # comfortably under Qwen2.5's 32768-token window

def generate_response(user_input: str) -> str:
    """
    Build a chat-format message list from SYSTEM_MESSAGE + conversation
    history (memory.get_turns()) + the current message, render it through
    the model's chat template, and generate a continuation. Does NOT update
    memory itself — callers (chat_fn, or the manual test script) are
    responsible for calling memory.update() after recording the reply.
    """
    user_input = user_input.strip()[:INPUT_CHAR_LIMIT]

    messages = [{"role": "system", "content": SYSTEM_MESSAGE}]
    messages.extend(memory.get_turns())
    messages.append({"role": "user", "content": user_input})

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_PROMPT_TOKENS).to(device)

    with torch.no_grad():
        # do_sample=False must be passed explicitly: this checkpoint's own
        # generation_config.json bakes in do_sample=True (temperature=0.7,
        # top_p=0.8, top_k=20), which silently applies even if generate() is
        # called without those kwargs — the same class of hidden-default trap
        # as the old BlenderBot min_length=20 issue. Greedy decoding here
        # matches the configuration actually validated during model selection.
        output_ids = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Causal LMs continue the prompt rather than decoding a fresh sequence
    # (unlike the previous Seq2Seq BlenderBot model) — slice off the prompt
    # tokens so only the newly generated reply text gets decoded.
    reply_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(reply_ids, skip_special_tokens=True).strip()

    # Fallback if model returns nothing
    if not response:
        response = "I'm not sure how to respond to that. Could you rephrase?"

    return response

# ─────────────────────────────────────────────────────────────
# 5. GRADIO UI
# ─────────────────────────────────────────────────────────────
_last_exchange = {"q": "", "a": ""}   # track for rating


def chat_fn(user_input: str) -> str:
    response = generate_response(user_input)
    memory.update(user_input, response)
    _last_exchange["q"] = user_input
    _last_exchange["a"] = response
    # Auto-log with default rating=5; rating slider overrides below
    log_feedback(user_input, response, rating=5)
    return response


def rate_fn(rating: int) -> str:
    """Update last row rating in CSV (overwrite last entry)."""
    if _last_exchange["q"]:
        log_feedback(_last_exchange["q"], _last_exchange["a"], rating=rating)
        return f"✅ Rating {rating}/5 saved. Thank you!"
    return "No conversation to rate yet."


def reset_fn() -> str:
    memory.clear()
    _last_exchange["q"] = ""
    _last_exchange["a"] = ""
    return "🔄 Memory cleared. New session started."


with gr.Blocks(title="AI Chatbot — Milestone 3") as demo:
    gr.Markdown(
        f"""
        # 🤖 Personalized Chatbot — Milestone 3
        **Model:** `{os.path.basename(model_source)}`  
        **Context window:** last 5 turns  
        **Feedback:** auto-logged to `feedback/chat_logs.csv`
        """
    )

    with gr.Row():
        with gr.Column(scale=3):
            user_box  = gr.Textbox(label="Your message", placeholder="Type here…", lines=2)
            reply_box = gr.Textbox(label="Assistant", lines=4, interactive=False)
            send_btn  = gr.Button("Send", variant="primary")

        with gr.Column(scale=1):
            rating_slider = gr.Slider(1, 5, value=5, step=1, label="Rate this response")
            rate_btn      = gr.Button("Submit Rating")
            rate_status   = gr.Textbox(label="", interactive=False)
            reset_btn     = gr.Button("🔄 Reset Memory")
            reset_status  = gr.Textbox(label="", interactive=False)

    send_btn.click(chat_fn, inputs=user_box, outputs=reply_box)
    rate_btn.click(rate_fn, inputs=rating_slider, outputs=rate_status)
    reset_btn.click(reset_fn, outputs=reset_status)

if __name__ == "__main__":
    demo.launch(share=True)