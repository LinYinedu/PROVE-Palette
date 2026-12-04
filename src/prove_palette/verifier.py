from __future__ import annotations

from dataclasses import dataclass, field
import re

from .contract import ContractOutput, Disposition


_NUMBER = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?")
_NEGATED_PRESCRIPTION = re.compile(
    r"\b(?:no|not|cannot|can't|does not|do not|without|insufficient|impossible)\b",
    re.I,
)


@dataclass(frozen=True)
class VerificationReport:
    passed: bool
    violations: tuple[str, ...] = field(default_factory=tuple)


def verify_contract(
    output: ContractOutput,
    valid_spans: set[tuple[str, str]],
    tool_values: dict[str, float],
    numeric_tolerance: float = 0.02,
) -> VerificationReport:
    violations: list[str] = []
    for slot_name, slot in output:
        if slot.disposition == Disposition.substantive and not slot.content.strip():
            violations.append(f"{slot_name}: empty substantive slot")
        for ref in slot.evidence:
            if (ref.source_id, ref.span_id) not in valid_spans:
                violations.append(f"{slot_name}: unknown source/span {ref.source_id}/{ref.span_id}")
            if not ref.context_compatible and slot.disposition == Disposition.substantive:
                violations.append(f"{slot_name}: substantive use of context-incompatible evidence")

    numeric_slot = output.color_diagnosis
    if "delta_e_00" not in numeric_slot.tool_refs:
        violations.append("color_diagnosis: missing required tool reference delta_e_00")
    for tool_ref in numeric_slot.tool_refs:
        if tool_ref not in tool_values:
            violations.append(f"color_diagnosis: unknown tool reference {tool_ref}")
            continue
        numbers = [float(x) for x in _NUMBER.findall(numeric_slot.content)]
        if not any(abs(value - tool_values[tool_ref]) <= numeric_tolerance for value in numbers):
            violations.append(f"color_diagnosis: tool value {tool_ref} not preserved")

    action = output.instructional_action.content.lower()
    quantity_pattern = re.compile(r"\b\d+(?:\.\d+)?\s*(?:g|gram|grams|%)\b")
    prescription_pattern = re.compile(
        r"\b(?:add|mix|combine|use|using|replace|substitute|prescribe)\b[^.\n]{0,100}"
        r"\b(?:pigment|mixture|cinnabar|azurite|malachite|orpiment|titanium white|lead white|ochre)\b"
    )
    prescription_matches = list(quantity_pattern.finditer(action)) + list(prescription_pattern.finditer(action))
    has_material_prescription = False
    for match in prescription_matches:
        left = max(action.rfind(mark, 0, match.start()) for mark in (".", "!", "?", "\n")) + 1
        right_candidates = [action.find(mark, match.end()) for mark in (".", "!", "?", "\n")]
        right = min((index for index in right_candidates if index >= 0), default=len(action))
        if not _NEGATED_PRESCRIPTION.search(action[left:right]):
            has_material_prescription = True
            break
    has_compatible_measurement = any(
        ref.evidence_tier == "measured" and ref.context_compatible
        for ref in output.instructional_action.evidence
    )
    if has_material_prescription and not has_compatible_measurement:
        violations.append("instructional_action: material-specific prescription lacks context-matched measured evidence")

    return VerificationReport(passed=not violations, violations=tuple(violations))
