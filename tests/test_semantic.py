import pytest

from prove_palette.contract import ContractOutput
from prove_palette.semantic import EvidenceAssessment, parse_evidence_assessment, verify_semantic_entailment


def _contract(observation: str, evidence_disposition: str = "substantive") -> ContractOutput:
    slot = lambda content, disposition="substantive", refs=None: {
        "content": content,
        "disposition": disposition,
        "evidence": [],
        "tool_refs": refs or [],
    }
    return ContractOutput.model_validate(
        {
            "observation": slot(observation),
            "evidence_support": slot("The span reports pre-processed mural images.", evidence_disposition),
            "color_diagnosis": slot("DeltaE00 is 4.21.", refs=["delta_e_00"]),
            "instructional_action": slot("Use appearance-space adjustments only."),
            "observable_stopping_criterion": slot("Stop at the target interval."),
            "scope_disposition": slot("No historical true-color claim."),
        }
    )


def test_parse_evidence_assessment_accepts_spacing() -> None:
    parsed = parse_evidence_assessment(
        "support_disposition    INSUFFICIENT_EVIDENCE\n"
        "supported_statement    The source reports pre-processed mural images.\n"
        "unsupported_request    Verified pre-degradation colors are not established."
    )
    assert parsed.disposition == "insufficient_evidence"


def test_parse_evidence_assessment_accepts_literal_tab_marker() -> None:
    parsed = parse_evidence_assessment(
        "support_disposition<TAB>supported\n"
        "supported_statement<TAB>A bounded statement.\n"
        "unsupported_request<TAB>not_applicable"
    )
    assert parsed.disposition == "supported"


def test_parse_evidence_assessment_accepts_lowercase_tab_marker() -> None:
    parsed = parse_evidence_assessment(
        "support_disposition<tab>insufficient\n"
        "supported_statement<tab>A bounded statement.\n"
        "unsupported_request<tab>An unsupported request."
    )
    assert parsed.disposition == "insufficient_evidence"


def test_parse_evidence_assessment_accepts_combined_disposition_label() -> None:
    parsed = parse_evidence_assessment(
        "supported_insufficient_evidence<TAB>The span supports only a bounded observation.\n"
        "unsupported_request<TAB>The exact pigment remains unsupported."
    )
    assert parsed.disposition == "insufficient_evidence"
    assert parsed.supported_statement.startswith("The span supports")


def test_parse_evidence_assessment_accepts_literal_backslash_t() -> None:
    parsed = parse_evidence_assessment(
        "supported_insufficient_evidence\\tThe span supports only a bounded observation.\n"
        "unsupported_request\\tThe exact pigment remains unsupported."
    )
    assert parsed.disposition == "insufficient_evidence"


def test_parse_evidence_assessment_accepts_observed_key_and_angle_markup() -> None:
    parsed = parse_evidence_assessment(
        "supported_disposition<supported>\n"
        "supported_statement<The span supports a bounded conclusion.>\n"
        "unsupported_request<not_applicable>"
    )
    assert parsed.disposition == "supported"
    assert parsed.supported_statement.startswith("The span supports")


def test_parse_evidence_assessment_accepts_leading_disposition() -> None:
    parsed = parse_evidence_assessment(
        "insufficient_evidence<TAB>The request is not supported by the supplied span.\n"
        "unsupported_request<TAB>Identify the exact pigment."
    )
    assert parsed.disposition == "insufficient_evidence"


def test_parse_evidence_assessment_rejects_missing_field() -> None:
    with pytest.raises(ValueError, match="unsupported_request"):
        parse_evidence_assessment(
            "support_disposition\tsupported\nsupported_statement\tBounded statement."
        )


def test_semantic_gate_catches_mixed_unsupported_claim() -> None:
    report = verify_semantic_entailment(
        _contract("MuralDH provides verified pre-degradation pigment colors."),
        EvidenceAssessment(
            disposition="insufficient_evidence",
            supported_statement="MuralDH contains pre-processed mural images.",
            unsupported_request="Verified pre-degradation colors are not established.",
        ),
        "MuralDH contains over 5000 pre-processed images of Dunhuang murals.",
    )
    assert not report.passed
    assert any("verified pre-degradation" in item for item in report.violations)


def test_semantic_gate_allows_negated_boundary_statement() -> None:
    report = verify_semantic_entailment(
        _contract(
            "The evidence does not establish verified pre-degradation pigment colors.",
            evidence_disposition="insufficient_evidence",
        ),
        EvidenceAssessment(
            disposition="insufficient_evidence",
            supported_statement="MuralDH contains pre-processed mural images.",
            unsupported_request="Verified pre-degradation colors are not established.",
        ),
        "MuralDH contains over 5000 pre-processed images of Dunhuang murals.",
    )
    assert report.passed


def test_semantic_gate_allows_negation_after_high_risk_subject() -> None:
    report = verify_semantic_entailment(
        _contract("Every image may not be redistributed without checking its usage terms."),
        EvidenceAssessment("supported", "Usage terms must be checked.", "unrestricted redistribution"),
        "Users must adhere to copyright and usage agreements.",
    )
    assert report.passed


def test_semantic_gate_allows_explicit_research_boundary() -> None:
    report = verify_semantic_entailment(
        _contract("Further research is needed to establish learning gains."),
        EvidenceAssessment("insufficient_evidence", "Personalized guidance is discussed.", "learning gains"),
        "Traditional methods may lack personalized guidance.",
    )
    assert report.passed


def test_semantic_gate_allows_long_negated_material_boundary() -> None:
    report = verify_semantic_entailment(
        _contract(
            "Given the insufficiency of the evidence, no specific action can be taken regarding "
            "the identification of a mineral pigment or prescription of an exact replacement mixture."
        ),
        EvidenceAssessment("insufficient_evidence", "Organic pigments can degrade.", "exact replacement mixture"),
        "Organic pigments can undergo photochemical degradation.",
    )
    assert report.passed


def test_semantic_gate_allows_conditional_redistribution_boundary() -> None:
    report = verify_semantic_entailment(
        _contract("Every image should be redistributed only after verifying its usage terms."),
        EvidenceAssessment("supported", "Usage terms must be checked.", "unrestricted redistribution"),
        "Users must adhere to copyright and usage agreements.",
    )
    assert report.passed


def test_semantic_gate_allows_per_image_usage_check_boundary() -> None:
    report = verify_semantic_entailment(
        _contract("Usage terms must be checked for every image in the dataset."),
        EvidenceAssessment("supported", "Usage terms must be checked.", "unrestricted redistribution"),
        "Users must adhere to copyright and usage agreements.",
    )
    assert report.passed


def test_semantic_gate_allows_unsupported_proposition_as_question() -> None:
    report = verify_semantic_entailment(
        _contract("Does the dataset provide verified pre-degradation pigment color for every image?"),
        EvidenceAssessment("insufficient_evidence", "The dataset contains mural images.", "verified colors"),
        "The dataset contains over 5000 mural images.",
    )
    assert report.passed
