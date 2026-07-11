"""
prepare_conversational_dataset.py — Milestone 1: Conversational Dataset Prep

Downloads and merges four open-domain dialogue datasets:
    1. DailyDialog            (~11,000 real human conversations)
    2. BlendedSkillTalk       (~5,000 dialogues: persona + empathy + knowledge)
    3. Empathetic Dialogues   (~25,000 emotionally grounded conversations)
    4. PersonaChat            (~10,000 persona-grounded conversations)

Each dialogue is converted into alternating user/assistant chat messages,
prefixed with a system prompt, cleaned, deduplicated, filtered by turn
count/length, shuffled, and split 90/10 into train/val JSONL files for
fine-tuning Qwen/Qwen2.5-0.5B-Instruct (see chatbot-conversational.ipynb).

If a dataset cannot be downloaded (network restrictions, or a `datasets`
library version that no longer supports its loading method), it is skipped
with a warning and the script continues with whatever datasets succeeded.

Usage:
    python Data/prepare_conversational_dataset.py
"""

import re
import json
import random
import hashlib
import unicodedata
from pathlib import Path

SYSTEM_MESSAGE = (
    "You are a helpful, friendly, and engaging conversational assistant "
    "that responds naturally, empathetically, and with personality. Keep "
    "replies concise and conversational (2-4 sentences), like a natural "
    "back-and-forth chat rather than a long structured list."
)

BASE_DIR   = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "conversational_train.jsonl"
VAL_PATH   = BASE_DIR / "conversational_val.jsonl"

MIN_TURN_CHARS = 4
MAX_TURN_CHARS = 512
MIN_TURNS = 2
MAX_TURNS = 15
SEED = 42
TRAIN_FRACTION = 0.9


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def _load(name: str, **kwargs):
    """Load a HF dataset, tolerating `datasets` library version differences
    (older versions require trust_remote_code=True for script-based
    datasets; newer versions dropped the argument and script support
    entirely). Any failure is left to the caller to catch."""
    from datasets import load_dataset
    try:
        return load_dataset(name, trust_remote_code=True, **kwargs)
    except TypeError:
        return load_dataset(name, **kwargs)


def clean_text(text) -> str:
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def valid_turn(text: str) -> bool:
    return MIN_TURN_CHARS <= len(text) <= MAX_TURN_CHARS


def to_conversation(turns, source: str):
    """Convert a flat list of alternating raw utterances (starting with the
    user) into a cleaned chat-format conversation, or None if it doesn't
    survive cleaning/length filtering."""
    messages = [{"role": "system", "content": SYSTEM_MESSAGE}]
    roles = ["user", "assistant"]
    kept = 0
    for i, raw in enumerate(turns):
        text = clean_text(raw)
        if not valid_turn(text):
            continue
        messages.append({"role": roles[kept % 2], "content": text})
        kept += 1

    if kept < MIN_TURNS or kept > MAX_TURNS:
        return None
    return {"messages": messages, "source": source}


def dedup(conversations: list[dict]):
    """Remove conversations whose full message content hashes identically."""
    seen = set()
    unique = []
    duplicates = 0
    for conv in conversations:
        key = hashlib.sha256(
            json.dumps(conv["messages"], sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        unique.append(conv)
    return unique, duplicates


# ─────────────────────────────────────────────────────────────
# DATASET 1 — DailyDialog
# ─────────────────────────────────────────────────────────────
def load_daily_dialog() -> list[dict]:
    try:
        ds = _load("daily_dialog")
        conversations = []
        for split in ds:
            for row in ds[split]:
                conv = to_conversation(row.get("dialog", []), "daily_dialog")
                if conv:
                    conversations.append(conv)
        print(f"[INFO] DailyDialog: loaded {len(conversations)} conversations")
        return conversations
    except Exception as exc:
        print(f"[WARN] Skipping DailyDialog — failed to load: {exc}")
        return []


# ─────────────────────────────────────────────────────────────
# DATASET 2 — BlendedSkillTalk
# ─────────────────────────────────────────────────────────────
def load_blended_skill_talk() -> list[dict]:
    try:
        ds = _load("blended_skill_talk")
        conversations = []
        for split in ds:
            for row in ds[split]:
                turns = list(row.get("previous_utterance", []) or [])
                free = row.get("free_messages", []) or []
                guided = row.get("guided_messages", []) or []
                # free_messages / guided_messages alternate turn-by-turn
                for i in range(max(len(free), len(guided))):
                    if i < len(free):
                        turns.append(free[i])
                    if i < len(guided):
                        turns.append(guided[i])
                conv = to_conversation(turns, "blended_skill_talk")
                if conv:
                    conversations.append(conv)
        print(f"[INFO] BlendedSkillTalk: loaded {len(conversations)} conversations")
        return conversations
    except Exception as exc:
        print(f"[WARN] Skipping BlendedSkillTalk — failed to load: {exc}")
        return []


# ─────────────────────────────────────────────────────────────
# DATASET 3 — Empathetic Dialogues
# ─────────────────────────────────────────────────────────────
def load_empathetic_dialogues() -> list[dict]:
    try:
        ds = _load("empathetic_dialogues")
        by_conv = {}
        for split in ds:
            for row in ds[split]:
                cid = row.get("conv_id")
                by_conv.setdefault(cid, []).append(row)

        conversations = []
        for cid, rows in by_conv.items():
            rows = sorted(rows, key=lambda r: r.get("utterance_idx", 0))
            turns = []
            for r in rows:
                utt = r.get("utterance", "")
                if not turns or turns[-1] != utt:
                    turns.append(utt)
            conv = to_conversation(turns, "empathetic_dialogues")
            if conv:
                conversations.append(conv)
        print(f"[INFO] EmpatheticDialogues: loaded {len(conversations)} conversations")
        return conversations
    except Exception as exc:
        print(f"[WARN] Skipping EmpatheticDialogues — failed to load: {exc}")
        return []


# ─────────────────────────────────────────────────────────────
# DATASET 4 — PersonaChat
# ─────────────────────────────────────────────────────────────
def load_personachat() -> list[dict]:
    try:
        ds = _load("bavard/personachat_truecased")
        conversations = []
        for split in ds:
            for row in ds[split]:
                conv = to_conversation(row.get("history", []), "personachat")
                if conv:
                    conversations.append(conv)
        print(f"[INFO] PersonaChat: loaded {len(conversations)} conversations")
        return conversations
    except Exception as exc:
        print(f"[WARN] Skipping PersonaChat — failed to load: {exc}")
        return []


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    random.seed(SEED)

    print("=" * 60)
    print("  Milestone 1 — Conversational Dataset Preparation")
    print("=" * 60)

    loaders = [
        ("daily_dialog", load_daily_dialog),
        ("blended_skill_talk", load_blended_skill_talk),
        ("empathetic_dialogues", load_empathetic_dialogues),
        ("personachat", load_personachat),
    ]

    per_source_raw = {}
    all_conversations = []
    for name, loader in loaders:
        convs = loader()
        per_source_raw[name] = len(convs)
        all_conversations.extend(convs)

    total_before_dedup = len(all_conversations)
    unique_conversations, duplicates_removed = dedup(all_conversations)

    random.shuffle(unique_conversations)

    split_idx = int(len(unique_conversations) * TRAIN_FRACTION)
    train = unique_conversations[:split_idx]
    val = unique_conversations[split_idx:]

    with open(TRAIN_PATH, "w", encoding="utf-8") as f:
        for conv in train:
            f.write(json.dumps(conv, ensure_ascii=False) + "\n")

    with open(VAL_PATH, "w", encoding="utf-8") as f:
        for conv in val:
            f.write(json.dumps(conv, ensure_ascii=False) + "\n")

    # ── Statistics ──────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  STATISTICS")
    print("=" * 60)
    print("Conversations per source (after cleaning):")
    for name, _ in loaders:
        print(f"  {name:24s}: {per_source_raw[name]}")

    print(f"\nTotal merged (before dedup) : {total_before_dedup}")
    print(f"Duplicates removed          : {duplicates_removed}")
    print(f"Total unique conversations  : {len(unique_conversations)}")
    print(f"Train split ({TRAIN_FRACTION:.0%})           : {len(train)}")
    print(f"Validation split            : {len(val)}")

    if unique_conversations:
        turn_counts = [len(c["messages"]) - 1 for c in unique_conversations]  # exclude system msg
        avg_turns = sum(turn_counts) / len(turn_counts)
        print(f"Average turns per conversation (excl. system message): {avg_turns:.2f}")

        print("\nSample conversation per source:")
        shown = set()
        for conv in unique_conversations:
            src = conv["source"]
            if src in shown:
                continue
            shown.add(src)
            print(f"\n--- sample from {src} ---")
            for m in conv["messages"]:
                snippet = m["content"][:100]
                print(f"  [{m['role']}] {snippet}")
    else:
        print("\n[WARN] No conversations were loaded from any dataset in this run.")
        print("[WARN] This happens when the `datasets` library installed here cannot")
        print("[WARN] execute these datasets' legacy loading scripts (newer `datasets`")
        print("[WARN] releases dropped script execution support), or when there is no")
        print("[WARN] network access to the Hugging Face Hub.")
        print(f"[WARN] Empty files were still written to {TRAIN_PATH.name} and {VAL_PATH.name}")
        print("[WARN] so downstream steps don't crash on missing files. Re-run this")
        print("[WARN] script in an environment with an older `datasets` version (e.g. on")
        print("[WARN] Kaggle) or network access to actually populate the training data.")

    print(f"\n[INFO] Saved train -> {TRAIN_PATH} ({len(train)} conversations)")
    print(f"[INFO] Saved val   -> {VAL_PATH} ({len(val)} conversations)")


if __name__ == "__main__":
    main()
