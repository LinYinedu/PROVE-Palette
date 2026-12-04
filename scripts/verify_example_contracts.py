from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from prove_palette.contract import ContractOutput
from prove_palette.verifier import verify_contract


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "examples" / "contract_records.jsonl"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_records(path: Path) -> dict[str, Any]:
    outcomes: list[dict[str, Any]] = []
    for record in load_jsonl(path):
        contract = ContractOutput.model_validate(record["contract"])
        references = {
            (item["source_id"], item["span_id"]) for item in record["allowed_references"]
        }
        report = verify_contract(contract, references, record["tool_values"])
        expected = bool(record["expected_pass"])
        if report.passed != expected:
            raise AssertionError(
                f"{record['record_id']} expected pass={expected}, got {report.passed}: {report.violations}"
            )
        outcomes.append(
            {
                "record_id": record["record_id"],
                "passed": report.passed,
                "violations": list(report.violations),
            }
        )
    return {
        "records": len(outcomes),
        "matched_expected_outcome": len(outcomes),
        "outcomes": outcomes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the synthetic contract fixtures.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()
    print(json.dumps(verify_records(args.input), indent=2))


if __name__ == "__main__":
    main()
