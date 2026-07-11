"""
memory.py — Milestone 3: Context Awareness
Keeps a sliding window of the last N conversation turns
so the model can remember what was said earlier.
"""


class ConversationMemory:
    """
    Stores the last `max_turns` user/assistant exchanges
    and returns them as a single context string to inject
    into the prompt before each new generation.
    """

    def __init__(self, max_turns: int = 5):
        self.max_turns = max_turns
        self.history: list[dict] = []   # flat list of {"role": "user"/"assistant", "content": str}

    # ------------------------------------------------------------------
    def update(self, user_msg: str, bot_msg: str) -> None:
        """Add one exchange (user + assistant) and trim to max_turns."""
        self.history.append({"role": "user", "content": user_msg.strip()})
        self.history.append({"role": "assistant", "content": bot_msg.strip()})
        # Keep only the last N full turns (each turn = 2 entries)
        self.history = self.history[-(self.max_turns * 2):]

    # ------------------------------------------------------------------
    def get_context(self) -> str:
        """Return all stored history as a single newline-joined "Role: text" string."""
        return "\n".join(f"{'User' if h['role'] == 'user' else 'Assistant'}: {h['content']}" for h in self.history)

    # ------------------------------------------------------------------
    def get_turns(self) -> list[dict]:
        """Return stored history as {"role", "content"} dicts, ready to feed
        straight into a chat template (e.g. tokenizer.apply_chat_template)."""
        return list(self.history)

    # ------------------------------------------------------------------
    def clear(self) -> None:
        """Reset memory (e.g. when a new session starts)."""
        self.history = []

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        """Number of individual turns stored (2 per exchange)."""
        return len(self.history)