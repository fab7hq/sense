import json
from pathlib import Path

from sense.core.privacy import find_owner_rows

REPO = Path(__file__).resolve().parent.parent.parent


def test_no_owner_row_is_under_the_repository():
    assert find_owner_rows(REPO) == []


def test_git_ignores_the_data():
    import subprocess
    assert subprocess.run(["git", "check-ignore", "-q", ".trained-data/state/labels/turn_end.jsonl"], cwd=REPO).returncode == 0


def test_a_planted_owner_row_is_found(tmp_path):
    (tmp_path / "dataset").mkdir()
    (tmp_path / "dataset" / "templates.jsonl").write_text(json.dumps({"kind": "ask", "source": "template"}) + "\n")
    (tmp_path / "dataset" / "leak.jsonl").write_text(json.dumps({"kind": "ask", "source": "template"}) + "\n" + json.dumps({"kind": "ask", "source": "owner"}) + "\n")
    (tmp_path / "edit.json").write_text(json.dumps([{"kind": "rule", "source": "owner_edit"}]))
    (tmp_path / "gold.jsonl").write_text(json.dumps({"kind": "ask", "source": "harness"}) + "\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "x.json").write_text(json.dumps({"source": "owner"}))
    assert find_owner_rows(tmp_path) == ["dataset/leak.jsonl", "edit.json", "gold.jsonl"]
