import json
from pathlib import Path

from scripts.replay_validation_policies import run


ROOT = Path(__file__).resolve().parents[1]


def test_validation_policy_replay(tmp_path: Path) -> None:
    output = tmp_path / "summary.json"
    summary = run(
        ROOT / "configs" / "frozen_parameters.json",
        ROOT / "data" / "validation" / "policy_replay.csv",
        output,
    )
    assert summary["records"] == 50
    assert summary["selected_policy"] == "full"
    assert summary["policies"]["format_only"]["accepted"] == 47
    assert summary["policies"]["full"]["accepted"] == 44
    assert json.loads(output.read_text(encoding="utf-8")) == summary
