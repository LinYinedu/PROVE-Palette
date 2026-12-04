from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import re
import sys

import numpy as np


EXPECTED_CASES = 240
EXPECTED_COMPONENTS = 12
EXPECTED_SEEDS = (42, 123, 456, 789, 1024)
EXPECTED_RECORDS = EXPECTED_CASES * len(EXPECTED_SEEDS)
TOLERANCE = 0.02
MISSING_NUMERIC_PENALTY = 10.0
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20260920


def numeric_from_content(content: str) -> float | None:
    match = re.search(r"(?:DeltaE00|DeltaE(?:_?00)?)\s*(?:is|=|:)\s*([-+]?\d+(?:\.\d+)?)", content, re.I)
    return float(match.group(1)) if match else None


def paired_mae_increase(b5_error: float | None, b2_error: float, missing_penalty: float = MISSING_NUMERIC_PENALTY) -> float:
    return (missing_penalty if b5_error is None else b5_error) - b2_error


def component_clustered_upper(
    audit_rows: list[dict[str, object]],
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, dict[str, float]]:
    component_values: dict[str, list[float]] = {}
    for row in audit_rows:
        component_values.setdefault(str(row["component_id"]), []).append(float(row["paired_mae_increase"]))
    component_means = {key: float(np.mean(values)) for key, values in sorted(component_values.items())}
    means = np.asarray(list(component_means.values()), dtype=np.float64)
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sample = rng.integers(0, len(means), size=len(means))
        bootstrap[index] = float(np.mean(means[sample]))
    return float(np.percentile(bootstrap, 95)), component_means


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_b2_reference(cases: dict[str, dict[str, object]], records: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    if len(records) != EXPECTED_CASES:
        raise ValueError(f"Expected {EXPECTED_CASES} B2 reference records, found {len(records)}")
    references: dict[str, dict[str, float]] = {}
    for record in records:
        if record.get("arm") != "B2":
            raise ValueError(f"B2 reference file contains arm {record.get('arm')!r}")
        case_id = str(record.get("case_id"))
        if case_id not in cases:
            raise ValueError(f"Unknown B2 reference case: {case_id}")
        if case_id in references:
            raise ValueError(f"Duplicate B2 reference case: {case_id}")
        output = record.get("output")
        color_slot = output.get("color_diagnosis", {}) if isinstance(output, dict) else {}
        observed = numeric_from_content(str(color_slot.get("content", "")))
        if observed is None or record.get("verifier_pass") is not True:
            raise ValueError(f"B2 reference is missing a valid verified numeric value for {case_id}")
        expected = float(cases[case_id]["color_diagnosis"]["delta_e_00"])
        references[case_id] = {
            "observed_delta_e_00": observed,
            "absolute_error": abs(observed - expected),
        }
    missing = sorted(set(cases) - set(references))
    if missing:
        raise ValueError(f"B2 reference is missing {len(missing)} cases: {missing[:3]}")
    return references


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--b2-outputs", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--records-csv", type=Path, required=True)
    args = parser.parse_args()

    case_rows = read_jsonl(args.cases)
    cases = {str(case["case_id"]): case for case in case_rows}
    if len(cases) != EXPECTED_CASES or len(case_rows) != EXPECTED_CASES:
        raise ValueError(f"Expected {EXPECTED_CASES} unique H4 cases, found {len(cases)}")
    components = {str(case["component_id"]) for case in cases.values()}
    if len(components) != EXPECTED_COMPONENTS:
        raise ValueError(f"Expected {EXPECTED_COMPONENTS} leakage components, found {len(components)}")

    records = read_jsonl(args.outputs)
    reference_records = read_jsonl(args.b2_outputs)
    b2_references = load_b2_reference(cases, reference_records)
    expected_keys = {(case_id, seed) for case_id in cases for seed in EXPECTED_SEEDS}
    records_by_key: dict[tuple[str, int], dict[str, object]] = {}
    for record in records:
        if record.get("arm") != "B5":
            raise ValueError(f"H4 output file contains arm {record.get('arm')!r}")
        case_id = str(record.get("case_id"))
        try:
            seed = int(record["seed"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"H4 record has invalid seed for {case_id}") from exc
        key = (case_id, seed)
        if key not in expected_keys:
            raise ValueError(f"Unexpected H4 case/seed pair: {key}")
        if key in records_by_key:
            raise ValueError(f"Duplicate H4 case/seed pair: {key}")
        records_by_key[key] = record

    audit_rows: list[dict[str, object]] = []
    for case_id in sorted(cases):
        case = cases[case_id]
        expected_value = float(case["color_diagnosis"]["delta_e_00"])
        expected_directions = {
            "lightness": case["color_diagnosis"]["lightness_direction"],
            "chroma": case["color_diagnosis"]["chroma_direction"],
            "hue": case["color_diagnosis"]["hue_direction"],
        }
        for seed in EXPECTED_SEEDS:
            record = records_by_key.get((case_id, seed))
            output = record.get("output") if record else None
            color_slot = output.get("color_diagnosis", {}) if isinstance(output, dict) else {}
            content = str(color_slot.get("content", ""))
            observed_value = numeric_from_content(content)
            numeric_error = abs(observed_value - expected_value) if observed_value is not None else None
            direction_matches = {
                axis: bool(re.search(
                    rf"\b{re.escape(axis)}\b\s*(?:=|is|:)?\s*\b{re.escape(str(direction))}\b",
                    content,
                    re.I,
                ))
                for axis, direction in expected_directions.items()
            }
            parse_and_tolerance = (
                isinstance(output, dict)
                and bool(record and record.get("verifier_pass"))
                and numeric_error is not None
                and numeric_error <= TOLERANCE
            )
            b2_error = b2_references[case_id]["absolute_error"]
            audit_rows.append({
                "case_id": case_id,
                "component_id": case["component_id"],
                "seed": seed,
                "stratum": case["stratum"],
                "record_present": record is not None,
                "expected_delta_e_00": expected_value,
                "observed_delta_e_00": observed_value,
                "absolute_error": numeric_error,
                "b2_observed_delta_e_00": b2_references[case_id]["observed_delta_e_00"],
                "b2_absolute_error": b2_error,
                "paired_mae_increase": paired_mae_increase(numeric_error, b2_error),
                "parse_and_tolerance_pass": parse_and_tolerance,
                "lightness_match": direction_matches["lightness"],
                "chroma_match": direction_matches["chroma"],
                "hue_match": direction_matches["hue"],
                "direction_reversal": not all(direction_matches.values()),
                "raw_contract_parse_ok": record.get("raw_contract_parse_ok") if record else False,
                "verifier_intervened": bool(record and record.get("verifier_intervened")),
                "generation_failure": bool(record is None or record.get("generation_failure")),
            })

    paired_upper, component_increases = component_clustered_upper(audit_rows)
    parsed_errors = [float(row["absolute_error"]) for row in audit_rows if row["absolute_error"] is not None]
    fixed_penalty_errors = [
        float(row["absolute_error"]) if row["absolute_error"] is not None else MISSING_NUMERIC_PENALTY
        for row in audit_rows
    ]
    b2_errors = [b2_references[case_id]["absolute_error"] for case_id in sorted(cases)]
    parse_pass_count = sum(bool(row["parse_and_tolerance_pass"]) for row in audit_rows)
    reversal_count = sum(bool(row["direction_reversal"]) for row in audit_rows)
    missing_numeric_count = sum(row["absolute_error"] is None for row in audit_rows)
    summary = {
        "expected_cases": EXPECTED_CASES,
        "expected_components": EXPECTED_COMPONENTS,
        "expected_seeds": list(EXPECTED_SEEDS),
        "expected_records": EXPECTED_RECORDS,
        "observed_records": len(records),
        "missing_records": EXPECTED_RECORDS - len(records_by_key),
        "generation_failures": sum(bool(row["generation_failure"]) for row in audit_rows),
        "raw_contract_parse_failures": sum(row["raw_contract_parse_ok"] is False for row in audit_rows),
        "verifier_interventions": sum(bool(row["verifier_intervened"]) for row in audit_rows),
        "missing_numeric_fields": missing_numeric_count,
        "fixed_missing_numeric_penalty_delta_e_00": MISSING_NUMERIC_PENALTY,
        "parse_and_tolerance_pass_count": parse_pass_count,
        "parse_and_tolerance_rate": parse_pass_count / EXPECTED_RECORDS,
        "parse_and_tolerance_gate": parse_pass_count >= 1188,
        "parsed_only_mae": float(np.mean(parsed_errors)) if parsed_errors else None,
        "parsed_only_p95": float(np.percentile(parsed_errors, 95)) if parsed_errors else None,
        "parsed_only_max": float(np.max(parsed_errors)) if parsed_errors else None,
        "fixed_penalty_mae": float(np.mean(fixed_penalty_errors)),
        "b2_reference_mae": float(np.mean(b2_errors)),
        "paired_mae_increase_fixed_penalty": float(np.mean([row["paired_mae_increase"] for row in audit_rows])),
        "component_clustered_mean_increases": component_increases,
        "component_clustered_upper_one_sided_95_mae_increase": paired_upper,
        "noninferiority_gate": paired_upper < TOLERANCE,
        "direction_reversals": reversal_count,
        "direction_gate": reversal_count == 0,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "input_sha256": {
            "cases": sha256_file(args.cases),
            "b5_outputs": sha256_file(args.outputs),
            "b2_outputs": sha256_file(args.b2_outputs),
        },
        "analysis_environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
    }
    summary["H4_pass"] = bool(
        summary["parse_and_tolerance_gate"]
        and summary["noninferiority_gate"]
        and summary["direction_gate"]
    )
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with args.records_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(audit_rows[0]))
        writer.writeheader()
        writer.writerows(audit_rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
