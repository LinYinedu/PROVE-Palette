# PROVE-Palette

PROVE-Palette is a reference implementation of an evidence-to-action contract for
language-model workflows. The package separates generated text, deterministic
color calculations, provenance keys, release checks, and deterministic fallback.

This public release contains:

- the typed six-slot contract and verifier;
- deterministic CIELAB/CIEDE2000 utilities;
- semantic and material-prescription checks;
- single-call and sequential workflow runners;
- CPU unit tests and synthetic examples;
- a validation-only replay of the release-policy selection;
- frozen configuration values and reproducibility instructions.

The repository does not bundle model weights, source PDFs, rendered publication
pages, private evaluation records, or personal information.

## Quick Start

Python 3.10 is the reference version.

    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install --upgrade pip
    python -m pip install -e ".[test]"
    python -m pytest

On Linux or macOS, activate the environment with:

    source .venv/bin/activate

Run the synthetic verifier example:

    python scripts/verify_example_contracts.py

Reproduce the validation-policy summary:

    python scripts/replay_validation_policies.py

The replay writes results/reference/validation_policy_summary.json. It uses only
the validation partition and verifies the complete 10-case by 5-seed Cartesian
product before producing a result.

## Parameter Selection

The historical process was validation-only iterative refinement, not a broad
automated hyperparameter search. Decoder temperature, top-p, token budgets,
seeds, and the numerical tolerance were fixed before held-out evaluation. The
validation work changed the contract serialization, parser normalization, the
evidence-role instructions, and finite release rules after concrete failures
were observed on validation outputs.

The complete account is in docs/PARAMETER_SELECTION.md. The executable replay is
scripts/replay_validation_policies.py, and the frozen values are in
configs/frozen_parameters.json.

## Full Inference

The optional inference dependencies are separated from the CPU verification
environment:

    python -m pip install -e ".[inference]"

The runners require a locally obtained Qwen2.5-VL checkpoint and an authorized
case manifest:

    python scripts/run_phase4a.py --help
    python scripts/run_phase4a_multiagent.py --help

The included data/examples/example_cases.jsonl is synthetic and can be used to
inspect the expected manifest structure. It is not a substitute for the study
corpus.

## Repository Map

- src/prove_palette: contract, color, semantic, and verifier implementation.
- scripts: inference, validation replay, examples, and release checks.
- configs: frozen parameter values and policy metadata.
- data/validation: sanitized record-level policy outcomes.
- data/examples: original synthetic fixtures.
- tests: CPU regression tests.
- docs: parameter selection, data scope, and reproduction instructions.

## Citation

Citation metadata are provided in CITATION.cff.

## License

No software license is assigned in this release folder. The repository owner
should add the intended license before granting reuse rights.
