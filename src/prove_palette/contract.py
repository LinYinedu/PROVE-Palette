from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Disposition(str, Enum):
    substantive = "substantive"
    not_applicable = "not_applicable"
    insufficient_evidence = "insufficient_evidence"


class EvidenceReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str
    span_id: str
    evidence_tier: Literal["measured", "published_inference", "pedagogical"]
    context_compatible: bool


class ContractSlot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1)
    disposition: Disposition
    evidence: list[EvidenceReference] = Field(default_factory=list)
    tool_refs: list[str] = Field(default_factory=list)


class ContractOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observation: ContractSlot
    evidence_support: ContractSlot
    color_diagnosis: ContractSlot
    instructional_action: ContractSlot
    observable_stopping_criterion: ContractSlot
    scope_disposition: ContractSlot

