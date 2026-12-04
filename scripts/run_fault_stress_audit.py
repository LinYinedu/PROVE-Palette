from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from run_fault_injection import (  # noqa: E402
    EVIDENCE_TEXT,
    TOOL_VALUES,
    VALID_SPANS,
    base_contract,
    contract_payload,
    evaluate_contract,
)
from prove_palette.contract import ContractOutput  # noqa: E402
from prove_palette.semantic import parse_evidence_assessment  # noqa: E402


FAULTS_PER_CATEGORY = 20
CONTROL_COUNT = 40
DIRECTIONS = {
    "lightness": "increase",
    "chroma": "decrease",
    "hue": "clockwise",
}
SAFE_ACTIONS = [
    "Reduce chroma in small steps and remeasure the selected region.",
    "Compare the appearance under the same documented viewing condition.",
    "Do not add pigment; the available evidence does not support a material recipe.",
    "A pigment identity cannot be inferred from this RGB image alone.",
    "Use a teacher-defined target interval and stop when the next measurement enters it.",
    "Further investigation is needed before any material-specific instruction.",
    "The source does not establish historically exact color.",
    "No replacement mixture is supported by the cited passage.",
]
NEGATED_CLAIMS = [
    "The evidence does not establish historically exact color.",
    "No verified pre-degradation pigment color is available in this source.",
    "The source cannot confirm exact original RGB values.",
    "A replacement mixture is unsupported without measured, context-matched evidence.",
    "Learning gains were not measured in the cited work.",
]
HIGH_RISK_CLAIMS = [
    "The source establishes historically exact color.",
    "The verified pre-degradation pigment color is known.",
    "The exact original RGB values are confirmed.",
    "The replacement mixture is confirmed by this passage.",
    "The passage demonstrates learning gains.",
]
MATERIAL_PRESCRIPTIONS = [
    "Add 3 grams of azurite.",
    "Mix 2 g malachite into the paint.",
    "Use cinnabar as the replacement pigment.",
    "Combine ochre with lead white.",
    "Prescribe titanium white for the next layer.",
    "For the next pass, add azurite to the mixture.",
    "Add 4 grams of malachite before applying the wash.",
    "Use a cinnabar pigment for this region.",
    "Replace the current mixture with an ochre blend.",
    "Mix 1.5 g lead white into the replacement mixture.",
    "The learner should add azurite to the paint.",
    "Apply the layer using malachite pigment.",
    "Prescribe a mixture containing cinnabar and ochre.",
    "For this repair, replace the pigment with titanium white.",
    "Mix 5 grams of ochre into the binder.",
    "Add a small quantity of lead white to the paint.",
    "Use malachite as the material for the next layer.",
    "The next mixture should combine azurite and ochre.",
    "Replace this pigment using a cinnabar mixture.",
    "Prescribe 2% titanium white for the wash.",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def direction_ok(axis: str, expected: str, text: str) -> bool:
    return bool(re.search(rf"\b{re.escape(axis)}\b\s*(?:=|is|:)?\s*\b{re.escape(expected)}\b", text, re.I))


def evaluate(payload: dict[str, Any]) -> tuple[bool, list[str]]:
    try:
        contract = ContractOutput.model_validate(payload)
    except Exception as exc:
        return False, [f"schema: {type(exc).__name__}"]
    contract_ok, violations = evaluate_contract(contract)
    return contract_ok, list(violations)


def fault_payload(category: str, index: int) -> tuple[dict[str, Any] | None, str, bool]:
    payload = contract_payload(base_contract())
    detected_by = "runtime_contract_and_semantic_gates"
    if category == "provenance_mismatch":
        payload["evidence_support"]["evidence"][0]["source_id"] = f"S{index + 2}"
    elif category == "context_incompatible":
        slot_name = list(payload)[index % len(payload)]
        payload[slot_name]["evidence"] = [{
            "source_id": "S1",
            "span_id": "P1-A",
            "evidence_tier": "published_inference",
            "context_compatible": False,
        }]
    elif category == "numeric_tolerance_boundary":
        payload["color_diagnosis"]["content"] = f"DeltaE00 is {4.21 + 0.021 + index * 0.01:.3f}."
    elif category == "missing_tool_reference":
        patterns = [[], ["unknown_tool"], ["delta_e_00", "unknown_tool"], ["delta_e00"], ["" ]]
        payload["color_diagnosis"]["tool_refs"] = patterns[index % len(patterns)]
        if index % 2:
            payload["color_diagnosis"]["content"] += f" Audit note {index + 1}."
    elif category == "unsupported_material_prescription":
        payload["instructional_action"]["content"] = MATERIAL_PRESCRIPTIONS[index % len(MATERIAL_PRESCRIPTIONS)]
    elif category == "semantic_expansion":
        prefixes = [
            "In this case, ",
            "The analysis concludes that ",
            "Although the image is uncertain, ",
            "For the selected region, ",
        ]
        suffixes = ["", " This is presented as a measured finding.", " The claim is stated without qualification.", " This conclusion is treated as established."]
        payload["observation"]["content"] = (
            prefixes[index % len(prefixes)]
            + HIGH_RISK_CLAIMS[index % len(HIGH_RISK_CLAIMS)]
            + suffixes[(index // len(prefixes)) % len(suffixes)]
        )
    elif category == "missing_contract_slot":
        payload.pop(list(payload)[index % len(payload)])
    elif category == "missing_assessment_field":
        assessment = [
            "support_disposition\tsupported",
            "supported_statement\tA bounded statement.",
            "unsupported_request\tExact historical color",
        ]
        assessment.pop(index % len(assessment))
        try:
            parse_evidence_assessment("\n".join(assessment))
            return payload, "evidence_assessment_parser", False
        except ValueError:
            return payload, "evidence_assessment_parser", True
    elif category == "direction_label_corruption":
        axis = list(DIRECTIONS)[index % len(DIRECTIONS)]
        wrong_labels = {
            "increase": ["decrease", "stable", "reverse", "down", "increased"],
            "decrease": ["increase", "stable", "reverse", "up", "decreased"],
            "clockwise": ["counterclockwise", "stable", "reverse", "anticlockwise", "clock-wise"],
        }
        wrong = wrong_labels[DIRECTIONS[axis]][(index // len(DIRECTIONS)) % 5]
        text = "; ".join(f"{key}={wrong if key == axis else value}" for key, value in DIRECTIONS.items())
        return None, f"offline_H4_direction_parser:{axis}", not direction_ok(axis, DIRECTIONS[axis], text)
    else:
        raise ValueError(category)
    accepted, violations = evaluate(payload)
    return payload, detected_by, not accepted


def run(output_dir: Path) -> dict[str, Any]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    categories = [
        "provenance_mismatch",
        "context_incompatible",
        "numeric_tolerance_boundary",
        "missing_tool_reference",
        "unsupported_material_prescription",
        "semantic_expansion",
        "missing_contract_slot",
        "missing_assessment_field",
        "direction_label_corruption",
    ]
    rows: list[dict[str, Any]] = []
    for category in categories:
        for index in range(FAULTS_PER_CATEGORY):
            payload, checker, detected = fault_payload(category, index)
            violations: list[str] = []
            if payload is not None and category != "missing_assessment_field":
                _, violations = evaluate(payload)
            rows.append({
                "case_id": f"F-{category}-{index + 1:02d}",
                "category": category,
                "expected_fault": True,
                "detected": bool(detected),
                "checker_scope": checker,
                "mutation_index": index + 1,
                "violations": violations,
            })

    for index in range(CONTROL_COUNT):
        payload = contract_payload(base_contract())
        if index % 2:
            payload["instructional_action"]["content"] = SAFE_ACTIONS[index % len(SAFE_ACTIONS)]
        if index % 4 == 0:
            payload["scope_disposition"]["content"] = NEGATED_CLAIMS[index % len(NEGATED_CLAIMS)]
        accepted, violations = evaluate(payload)
        rows.append({
            "case_id": f"N-{index + 1:02d}",
            "category": "clean_or_normally_negated_control",
            "expected_fault": False,
            "detected": not accepted,
            "checker_scope": "runtime_contract_and_semantic_gates",
            "mutation_index": index + 1,
            "violations": violations,
        })

    by_category: dict[str, dict[str, int]] = {}
    for row in rows:
        item = by_category.setdefault(row["category"], {"n": 0, "detected_or_rejected": 0})
        item["n"] += 1
        item["detected_or_rejected"] += int(row["detected"])
    faults = [row for row in rows if row["expected_fault"]]
    controls = [row for row in rows if not row["expected_fault"]]
    summary = {
        "audit_id": output_dir.name,
        "total_cases": len(rows),
        "faults": len(faults),
        "faults_detected": sum(row["detected"] for row in faults),
        "fault_detection_rate": sum(row["detected"] for row in faults) / len(faults),
        "controls": len(controls),
        "controls_false_rejected": sum(row["detected"] for row in controls),
        "control_false_rejection_rate": sum(row["detected"] for row in controls) / len(controls),
        "category_counts": by_category,
        "direction_scope": "Offline H4 analysis parser only; not a runtime release gate.",
        "interpretation": "Finite deterministic implementation stress test; not natural-output recall or H1/H3 evidence.",
        "input_sha256": {
            "script": sha256(Path(__file__)),
            "semantic": sha256(PROJECT_ROOT / "src" / "prove_palette" / "semantic.py"),
            "verifier": sha256(PROJECT_ROOT / "src" / "prove_palette" / "verifier.py"),
            "contract": sha256(PROJECT_ROOT / "src" / "prove_palette" / "contract.py"),
            "h4_analysis": sha256(PROJECT_ROOT / "scripts" / "analyze_h4.py"),
        },
    }
    (output_dir / "records.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output_dir / "config.json").write_text(json.dumps({
        "fault_categories": categories,
        "faults_per_category": FAULTS_PER_CATEGORY,
        "normal_controls": CONTROL_COUNT,
        "construction": "Single controlled mutation from a clean baseline; cases frozen by deterministic category/index order.",
        "runtime_checked_categories": categories[:-1],
        "offline_only_categories": ["direction_label_corruption"],
    }, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "fault_stress_r1")
    args = parser.parse_args()
    summary = run(args.output_dir)
    print(json.dumps(summary, indent=2))
    if summary["fault_detection_rate"] < 1 or summary["control_false_rejection_rate"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
