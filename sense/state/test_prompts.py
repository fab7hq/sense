"""The words HostLab's observation launches type (inputs/state/prompts.json): HostLab presses Enter itself."""
import json
import re
from pathlib import Path

PROMPTS = Path(__file__).resolve().parents[2] / "inputs" / "state" / "prompts.json"


def test_each_prompt_has_a_plain_id_and_words_without_an_enter():
    prompts = json.loads(PROMPTS.read_text(encoding="utf-8"))
    assert prompts
    for key, text in prompts.items():
        assert re.fullmatch(r"[a-z][a-z0-9_]*", key), key
        assert text.strip() and not text.endswith(("\r", "\n")), key
