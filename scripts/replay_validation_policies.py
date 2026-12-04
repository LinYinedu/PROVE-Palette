from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "frozen_parameters.json"
DEFAULT_INPUT = ROOT / "data" / "validation" / "policy_replay.csv"
DEFAULT_OUTPUT = ROOT / "results" / "reference" / "validation_policy_summary.json"


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"invalid Boolean value: {value!r}")


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("validation replay is empty")
    return rows


def validate_grid(rows: list[dict[str, str]], config: dict[str, Any]) -> None:
    replay = config["validation_replay"]
    expected_cases = set(replay["case_ids"])
    expected_seeds = {int(seed) for seed in replay["seeds"]}
    expected_keys = {(case_id, seed) for case_id in expected_cases for seed in expected_seeds}

    observed_keys: list[tuple[str, int]] = []
    for row in rows:
        if row["group"] != replay["partition"]:
            raise ValueError(f"non-validation row found: {row['group']}")
        observed_keys.append((row["case_id"], int(row["seed"])))

    if len(observed_keys) != len(set(observed_keys)):
        raise ValueError("duplicate case/seed row found")
    if set(observed_keys) != expected_keys:
        missing = sorted(expected_keys - set(observed_keys))
        extra = sorted(set(observed_keys) - expected_keys)
        raise ValueError(f"validation grid mismatch; missing={missing}, extra={extra}")
    if len(rows) != int(replay["expected_records"]):
        raise ValueError("validation record count does not match the frozen configuration")


def summarize(rows: list[dict[str, str]], config: dict[str, Any], source: Path) -> dict[str, Any]:
    validate_grid(rows, config)
    replay = config["validation_replay"]
    mandatory = set(replay["mandatory_checks"])
    policy_summaries: dict[str, dict[str, Any]] = {}

    for name, metadata in replay["policies"].items():
        column = metadata["column"]
        accepted = [parse_bool(row[column]) for row in rows]
        violation = [
            parse_bool(row["semantic_phrase_violation"]) or parse_bool(row["source_violation"])
            for row in rows
        ]
        policy_summaries[name] = {
            "accepted": sum(accepted),
            "rejected": len(rows) - sum(accepted),
            "observed_violation_rows": sum(violation),
            "observed_violation_rows_accepted": sum(
                keep and unsafe for keep, unsafe in zip(accepted, violation, strict=True)
            ),
            "checks": metadata["checks"],
            "selection_eligible": bool(metadata["selection_eligible"]),
            "implements_mandatory_checks": mandatory.issubset(set(metadata["checks"])),
        }

    eligible = [
        (name, values)
        for name, values in policy_summaries.items()
        if values["selection_eligible"]
        and values["implements_mandatory_checks"]
        and values["observed_violation_rows_accepted"] == 0
    ]
    if not eligible:
        raise ValueError("no candidate satisfies the frozen selection rule")
    eligible.sort(key=lambda item: (-item[1]["accepted"], item[0]))
    selected = eligible[0][0]
    if selected != replay["selected_policy"]:
        raise ValueError(f"selected policy changed: expected {replay['selected_policy']}, got {selected}")

    for name, expected in replay["expected_acceptance"].items():
        observed = policy_summaries[name]["accepted"]
        if observed != expected:
            raise ValueError(f"acceptance mismatch for {name}: expected {expected}, got {observed}")

    return {
        "schema_version": 1,
        "partition": replay["partition"],
        "records": len(rows),
        "case_count": len(replay["case_ids"]),
        "seeds": replay["seeds"],
        "input_sha256": sha256(source.read_bytes()).hexdigest(),
        "selection_rule": {
            "mandatory_checks": sorted(mandatory),
            "reject_observed_source_or_semantic_violations": True,
            "optimization_target": "highest acceptance among policies satisfying all mandatory checks",
        },
        "policies": policy_summaries,
        "selected_policy": selected,
    }


def run(config_path: Path, input_path: Path, output_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    rows = load_rows(input_path)
    summary = summarize(rows, config, input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay validation-only release-policy outcomes.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(args.config, args.input, args.output), indent=2))


if __name__ == "__main__":
    main()
