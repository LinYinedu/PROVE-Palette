# Reproducibility

## CPU Verification

Use Python 3.10:

    python -m venv .venv
    python -m pip install -e ".[test]"
    python -m pytest
    python scripts/verify_example_contracts.py
    python scripts/replay_validation_policies.py
    python scripts/validate_repository.py

The CPU path tests contract validation, semantic rules, deterministic color
calculation, numerical boundaries, and the validation-policy replay.

## Inference Environment

The reference inference environment used:

- Python 3.10;
- PyTorch 2.12.0;
- Transformers 5.8.1;
- Qwen2.5-VL-7B-Instruct;
- bfloat16 weights;
- scaled dot-product attention.

Install optional dependencies with:

    python -m pip install -e ".[inference]"

Model weights are not redistributed. Obtain them from the model provider and
pass the local checkpoint path explicitly to the runner.

## Determinism Boundaries

Color calculations, parsing, verification, fallback construction, and policy
replay are deterministic. Model generation uses fixed seeds but can still vary
across hardware, kernel, and library implementations. Raw outputs should
therefore be retained with their environment and configuration records.

## Public Data Boundary

The validation policy table is a field-level replay artifact. It can reproduce
the reported policy counts but cannot regenerate model text. The example cases
are synthetic and demonstrate interfaces only.
