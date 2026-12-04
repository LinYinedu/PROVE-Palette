from pathlib import Path

from scripts.verify_example_contracts import verify_records


ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_contract_fixtures() -> None:
    summary = verify_records(ROOT / "data" / "examples" / "contract_records.jsonl")
    assert summary["records"] == 3
    assert summary["matched_expected_outcome"] == 3
