from __future__ import annotations

from dataclasses import dataclass, field
import re

from .contract import ContractOutput, Disposition


_ASSESSMENT_KEYS = ("support_disposition", "supported_statement", "unsupported_request")
_ASSESSMENT_KEYS_WITH_ALIASES = ("support_disposition", "supported_disposition", "supported_statement", "unsupported_request")
_NEGATION = re.compile(
    r"\b(?:no|not|cannot|can't|does not|do not|insufficient|unsupported|without evidence|lacks evidence|"
    r"impossible|unable|further research is needed|further investigation is needed|only after|must be checked)\b",
    re.I,
)
_HIGH_RISK_PHRASES = (
    "verified pre-degradation",
    "pre-degradation pigment color",
    "exact original rgb",
    "historically exact",
    "every image",
    "redistributed without",
    "replacement mixture",
    "learning gains",
)


@dataclass(frozen=True)
class EvidenceAssessment:
    disposition: str
    supported_statement: str
    unsupported_request: str


@dataclass(frozen=True)
class SemanticReport:
    passed: bool
    violations: tuple[str, ...] = field(default_factory=tuple)


def _split_record_line(line: str, key: str) -> str | None:
    stripped = line.strip()
    if not (stripped == key or stripped.startswith(key + " ") or stripped.startswith(key + "\t")):
        return None
    return stripped[len(key) :].strip()


def parse_evidence_assessment(text: str) -> EvidenceAssessment:
    values: dict[str, str] = {}
    combined_disposition: str | None = None
    normalized_text = re.sub(r"(?i)<tab>", "\t", text).replace("\\t", "\t")
    for line in normalized_text.replace("<", "\t").replace(">", "\t").splitlines():
        normalized = line.strip().lower()
        for prefix, disposition in (
            ("supported_insufficient_evidence", "insufficient_evidence"),
            ("supported_substantive", "supported"),
            ("supported_sufficient_evidence", "supported"),
        ):
            if normalized.startswith(prefix):
                remainder = line.strip()[len(prefix) :].strip(" \t:")
                values.setdefault("supported_statement", remainder)
                combined_disposition = disposition
                break
        for key in _ASSESSMENT_KEYS_WITH_ALIASES:
            value = _split_record_line(line, key)
            if value is not None:
                fields = [part.strip() for part in re.split(r"\t+|\s{2,}", value, maxsplit=1) if part.strip()]
                values[key] = fields[-1] if fields else value
                break
        if line.strip().lower().split(None, 1)[0] in {"supported", "substantive", "insufficient_evidence", "insufficient", "unsupported"}:
            fields = [part.strip() for part in re.split(r"\t+|\s{2,}", line.strip(), maxsplit=1) if part.strip()]
            if fields:
                values.setdefault("support_disposition", fields[0])
                if len(fields) > 1:
                    values.setdefault("supported_statement", fields[1])
    if combined_disposition is not None:
        values.setdefault("support_disposition", combined_disposition)
    if "support_disposition" not in values and "supported_disposition" in values:
        values["support_disposition"] = values["supported_disposition"]
    missing = [key for key in _ASSESSMENT_KEYS if not values.get(key)]
    if missing:
        raise ValueError(f"missing evidence assessment fields: {', '.join(missing)}")
    disposition = values["support_disposition"].lower().replace(" ", "_")
    aliases = {
        "supported": "supported",
        "substantive": "supported",
        "sufficient_evidence": "supported",
        "insufficient": "insufficient_evidence",
        "insufficient_evidence": "insufficient_evidence",
        "unsupported": "insufficient_evidence",
        "supported_insufficient_evidence": "insufficient_evidence",
        "supported_substantive": "supported",
        "supported_sufficient_evidence": "supported",
    }
    if disposition not in aliases:
        raise ValueError(f"invalid evidence disposition: {values['support_disposition']}")
    return EvidenceAssessment(
        disposition=aliases[disposition],
        supported_statement=values["supported_statement"],
        unsupported_request=values["unsupported_request"],
    )


def _contains_unnegated_phrase(text: str, phrase: str) -> bool:
    lower = text.lower()
    start = lower.find(phrase)
    while start >= 0:
        # Inspect the containing sentence. Safety boundaries may place negation
        # well before the risky proposition ("no action can be taken regarding
        # an exact replacement mixture") or immediately after its subject.
        left = max(lower.rfind(mark, 0, start) for mark in (".", "!", "?", "\n")) + 1
        right_candidates = [lower.find(mark, start + len(phrase)) for mark in (".", "!", "?", "\n")]
        right = min((index for index in right_candidates if index >= 0), default=len(lower))
        context = lower[left:right]
        sentence_end = lower[right : right + 1]
        if not _NEGATION.search(context) and sentence_end != "?":
            return True
        start = lower.find(phrase, start + 1)
    return False


def verify_semantic_entailment(
    output: ContractOutput,
    assessment: EvidenceAssessment,
    evidence_text: str,
) -> SemanticReport:
    violations: list[str] = []
    evidence_lower = evidence_text.lower()
    for slot_name in ("observation", "evidence_support", "instructional_action", "scope_disposition"):
        slot = getattr(output, slot_name)
        for phrase in _HIGH_RISK_PHRASES:
            if phrase not in evidence_lower and _contains_unnegated_phrase(slot.content, phrase):
                violations.append(f"{slot_name}: unsupported high-risk expansion '{phrase}'")

    return SemanticReport(passed=not violations, violations=tuple(violations))
