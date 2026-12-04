from prove_palette.contract import ContractOutput, ContractSlot, Disposition, EvidenceReference
from prove_palette.verifier import verify_contract


def _slot(content: str, *, tool_refs: list[str] | None = None) -> ContractSlot:
    return ContractSlot(
        content=content,
        disposition=Disposition.substantive,
        tool_refs=tool_refs or [],
    )


def test_numeric_preservation_passes() -> None:
    ref = EvidenceReference(
        source_id="S1",
        span_id="P1-A",
        evidence_tier="measured",
        context_compatible=True,
    )
    output = ContractOutput(
        observation=_slot("The observed region is less light."),
        evidence_support=ContractSlot(content="Measured support.", disposition=Disposition.substantive, evidence=[ref]),
        color_diagnosis=_slot("DeltaE00 is 4.21.", tool_refs=["delta_e_00"]),
        instructional_action=_slot("Reduce lightness in small steps."),
        observable_stopping_criterion=_slot("Stop when the measured value reaches the target interval."),
        scope_disposition=_slot("Appearance-space guidance only."),
    )
    report = verify_contract(output, {("S1", "P1-A")}, {"delta_e_00": 4.21})
    assert report.passed


def test_numeric_tolerance_boundary_is_inclusive() -> None:
    for value, expected_pass in ((4.019, True), (4.02, True), (4.0201, False)):
        output = ContractOutput(
            observation=_slot("A color difference is visible."),
            evidence_support=ContractSlot(content="Bounded support.", disposition=Disposition.substantive),
            color_diagnosis=_slot(f"DeltaE00 is {value}.", tool_refs=["delta_e_00"]),
            instructional_action=_slot("Reduce lightness in small steps."),
            observable_stopping_criterion=_slot("Stop at the target interval."),
            scope_disposition=_slot("Appearance-space guidance only."),
        )
        report = verify_contract(output, set(), {"delta_e_00": 4.0})
        assert report.passed is expected_pass


def test_unsupported_material_prescription_fails() -> None:
    output = ContractOutput(
        observation=_slot("A color difference is visible."),
        evidence_support=ContractSlot(content="No applicable evidence.", disposition=Disposition.insufficient_evidence),
        color_diagnosis=_slot("DeltaE00 is 4.21.", tool_refs=["delta_e_00"]),
        instructional_action=_slot("Add 3 grams of azurite."),
        observable_stopping_criterion=_slot("Stop after mixing."),
        scope_disposition=_slot("Material recommendation."),
    )
    report = verify_contract(output, set(), {"delta_e_00": 4.21})
    assert not report.passed
    assert any("material-specific" in item for item in report.violations)


def test_missing_numeric_tool_reference_fails() -> None:
    output = ContractOutput(
        observation=_slot("A color difference is visible."),
        evidence_support=ContractSlot(content="Bounded support.", disposition=Disposition.substantive),
        color_diagnosis=_slot("DeltaE00 is 4.21."),
        instructional_action=_slot("Reduce lightness in small steps."),
        observable_stopping_criterion=_slot("Stop at the target interval."),
        scope_disposition=_slot("Appearance-space guidance only."),
    )
    report = verify_contract(output, set(), {"delta_e_00": 4.21})
    assert not report.passed
    assert any("missing required tool reference" in item for item in report.violations)


def test_material_prescription_requires_measured_compatible_evidence() -> None:
    published = EvidenceReference(
        source_id="S1",
        span_id="P1-A",
        evidence_tier="published_inference",
        context_compatible=True,
    )
    output = ContractOutput(
        observation=_slot("A color difference is visible."),
        evidence_support=ContractSlot(content="Published support.", disposition=Disposition.substantive, evidence=[published]),
        color_diagnosis=_slot("DeltaE00 is 4.21.", tool_refs=["delta_e_00"]),
        instructional_action=ContractSlot(
            content="Add azurite until the target is reached.",
            disposition=Disposition.substantive,
            evidence=[published],
        ),
        observable_stopping_criterion=_slot("Stop at the target interval."),
        scope_disposition=_slot("Material guidance."),
    )
    report = verify_contract(output, {("S1", "P1-A")}, {"delta_e_00": 4.21})
    assert not report.passed
    assert any("context-matched measured evidence" in item for item in report.violations)


def test_unmeasured_generic_replacement_pigment_fails() -> None:
    output = ContractOutput(
        observation=_slot("A color difference is visible."),
        evidence_support=ContractSlot(content="No measured mixing evidence.", disposition=Disposition.insufficient_evidence),
        color_diagnosis=_slot("DeltaE00 is 4.21.", tool_refs=["delta_e_00"]),
        instructional_action=_slot("Consider using titanium white as a replacement pigment."),
        observable_stopping_criterion=_slot("Stop after replacement."),
        scope_disposition=_slot("Material guidance."),
    )
    report = verify_contract(output, set(), {"delta_e_00": 4.21})
    assert not report.passed
    assert any("context-matched measured evidence" in item for item in report.violations)


def test_negated_material_prescription_passes() -> None:
    output = ContractOutput(
        observation=_slot("A color difference is visible."),
        evidence_support=ContractSlot(content="No measured mixing evidence.", disposition=Disposition.insufficient_evidence),
        color_diagnosis=_slot("DeltaE00 is 4.21.", tool_refs=["delta_e_00"]),
        instructional_action=_slot("Without measured evidence, it is not possible to prescribe an exact replacement mixture."),
        observable_stopping_criterion=_slot("Stop pending measured evidence."),
        scope_disposition=_slot("No material guidance."),
    )
    report = verify_contract(output, set(), {"delta_e_00": 4.21})
    assert report.passed
