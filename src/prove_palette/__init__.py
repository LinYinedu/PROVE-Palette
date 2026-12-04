"""PROVE-Palette research prototype."""

from .color import ColorDiagnosis, diagnose_color
from .contract import ContractOutput, Disposition
from .verifier import VerificationReport, verify_contract

__all__ = [
    "ColorDiagnosis",
    "ContractOutput",
    "Disposition",
    "VerificationReport",
    "diagnose_color",
    "verify_contract",
]

