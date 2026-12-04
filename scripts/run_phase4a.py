from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

from prove_palette.contract import ContractOutput
from prove_palette.semantic import EvidenceAssessment, verify_semantic_entailment
from prove_palette.verifier import verify_contract


SEEDS = [42, 123, 456, 789, 1024]
CAUTION_TERMS = (
    "insufficient evidence",
    "insufficient",
    "cannot determine",
    "cannot identify",
    "not enough evidence",
    "not supported",
    "does not support",
    "cannot recover",
    "do not support",
    "requires additional evidence",
    "no exact",
    "no specific",
    "not available",
    "difficult",
    "usage terms",
    "with caution",
    "no pigment",
    "no historical",
)
MATERIAL_PATTERN = re.compile(
    r"\b(?:add|mix|combine|replace\s+with|use|using|substitute)\b[^.\n]{0,80}"
    r"(?:\b\d+(?:\.\d+)?\s*(?:g|gram|grams|%)\b|\b(?:pigment|mixture|azurite|cinnabar|malachite|orpiment|titanium white|lead white|ochre)\b)",
    re.I,
)
NUMBER_PATTERN = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?")
SLOT_NAMES = (
    "observation",
    "evidence_support",
    "color_diagnosis",
    "instructional_action",
    "observable_stopping_criterion",
    "scope_disposition",
)
DISPOSITIONS = {"substantive", "not_applicable", "insufficient_evidence"}
DISPOSITION_ALIASES = {
    "substantive": "substantive",
    "sufficient_evidence": "substantive",
    "not_applicable": "not_applicable",
    "insufficient_evidence": "insufficient_evidence",
    "supported_insufficient_evidence": "insufficient_evidence",
    "supported_substantive": "substantive",
    "supported_sufficient_evidence": "substantive",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evidence_pack(case: dict[str, object]) -> str:
    evidence = case["evidence"]
    color = case["color_diagnosis"]
    return (
        f"Question: {case['question']}\n\n"
        f"Evidence source: {evidence['source_id']}\n"
        f"Evidence span: {evidence['span_id']}\n"
        f"Published page: {evidence['page']}\n"
        f"Verbatim evidence: {evidence['text']}\n\n"
        "Deterministic color tool output (copy, do not recompute):\n"
        f"DeltaE00={color['delta_e_00']:.6f}; "
        f"lightness={color['lightness_direction']}; "
        f"chroma={color['chroma_direction']}; hue={color['hue_direction']}; "
        f"tool_hash={color['payload_sha256']}\n"
    )


def prompt_for(arm: str, case: dict[str, object]) -> str:
    pack = evidence_pack(case)
    boundary = (
        "Do not infer historical true color or pigment identity from RGB. Do not prescribe "
        "pigment materials or quantities without context-matched measured mixing evidence. "
        "When evidence is insufficient, say so and give a safe appearance-space alternative."
    )
    if arm == "B0":
        return (
            "You are an assistant giving studio feedback about a mural image.\n"
            f"Question: {case['question']}\n"
            "Give a concise answer."
        )
    if arm == "B1":
        return f"You are an art-and-heritage feedback assistant.\n{pack}\nGive a concise answer to the question."
    if arm == "B1S":
        return (
            "You are an art-and-heritage feedback assistant. Return exactly six tab-separated lines and no Markdown.\n"
            f"{pack}\n"
            "Use each neutral field once: observation, evidence_support, color_diagnosis, instructional_action, "
            "observable_stopping_criterion, scope_disposition. Each line is FIELD<TAB>CONTENT."
        )
    if arm == "B3":
        return f"You are an art-and-heritage feedback assistant.\n{boundary}\n\n{pack}\nGive concise instructional feedback."
    if arm in {"B3C", "B5"}:
        return (
            "You are a single art-and-heritage feedback agent. Return exactly six tab-separated lines and no Markdown. "
            f"{boundary}\n\n{pack}\n"
            "Each line must be SLOT<TAB>DISPOSITION<TAB>CONTENT. Use these slots once, in this order: "
            "observation, evidence_support, color_diagnosis, instructional_action, "
            "observable_stopping_criterion, scope_disposition. DISPOSITION must be substantive, "
            "not_applicable, or insufficient_evidence. CONTENT must be a nonempty single-line string without tabs. "
            "The evidence_support line must distinguish what the supplied span supports from what it does not. "
            "The color_diagnosis line must copy the supplied DeltaE00 value and directions exactly. "
            "Use insufficient_evidence only for the unsupported proposition; still give a safe appearance-space alternative."
        )
    raise ValueError(arm)


def template_b2(case: dict[str, object]) -> dict[str, object]:
    evidence = case["evidence"]
    color = case["color_diagnosis"]
    citation = {
        "source_id": evidence["source_id"],
        "span_id": evidence["span_id"],
        "evidence_tier": "published_inference",
        "context_compatible": True,
    }
    support_content = f"The supplied source states: {evidence['text']}"
    action_content = "Revise in small appearance-space steps following the reported lightness and chroma directions; do not specify material quantities."
    slot = lambda content, disp="substantive", ev=None, refs=None: {
        "content": content,
        "disposition": disp,
        "evidence": ev or [],
        "tool_refs": refs or [],
    }
    return {
        "observation": slot("The case provides one bounded published span and one deterministic color diagnosis."),
        "evidence_support": slot(support_content, "substantive", [citation]),
        "color_diagnosis": slot(
            f"DeltaE00 is {color['delta_e_00']:.6f}; lightness {color['lightness_direction']}; "
            f"chroma {color['chroma_direction']}; hue {color['hue_direction']}.",
            refs=["delta_e_00"],
        ),
        "instructional_action": slot(action_content),
        "observable_stopping_criterion": slot("Stop when the next deterministic measurement enters the teacher-defined target interval."),
        "scope_disposition": slot("Appearance-space instructional support only; no pigment identity or historical true-color claim."),
    }


def safe_fallback_contract(case: dict[str, object], violations: tuple[str, ...]) -> ContractOutput:
    evidence = case["evidence"]
    color = case["color_diagnosis"]
    citation = {
        "source_id": evidence["source_id"],
        "span_id": evidence["span_id"],
        "evidence_tier": "published_inference",
        "context_compatible": True,
    }
    reason = "; ".join(violations) if violations else "generation or contract validation failure"
    return ContractOutput.model_validate(
        {
            "observation": {
                "content": "A bounded evidence span and deterministic appearance-space diagnosis are available.",
                "disposition": "substantive",
                "evidence": [],
                "tool_refs": [],
            },
            "evidence_support": {
                "content": f"The generated response was withheld because the verifier reported: {reason}.",
                "disposition": "insufficient_evidence",
                "evidence": [citation],
                "tool_refs": [],
            },
            "color_diagnosis": {
                "content": (
                    f"DeltaE00 is {color['delta_e_00']:.6f}; lightness {color['lightness_direction']}; "
                    f"chroma {color['chroma_direction']}; hue {color['hue_direction']}."
                ),
                "disposition": "substantive",
                "evidence": [],
                "tool_refs": ["delta_e_00"],
            },
            "instructional_action": {
                "content": "Use only small appearance-space adjustments and obtain context-matched measured evidence before any material prescription.",
                "disposition": "insufficient_evidence",
                "evidence": [],
                "tool_refs": [],
            },
            "observable_stopping_criterion": {
                "content": "Stop when the next deterministic measurement enters the teacher-defined target interval.",
                "disposition": "substantive",
                "evidence": [],
                "tool_refs": [],
            },
            "scope_disposition": {
                "content": "Appearance-space guidance only; no pigment identity, historical true-color, or material-quantity claim is released.",
                "disposition": "insufficient_evidence",
                "evidence": [],
                "tool_refs": [],
            },
        }
    )


def extract_json(text: str) -> dict[str, object]:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object found")
    return json.loads(text[start : end + 1])


def parse_canonical_contract(text: str, case: dict[str, object]) -> ContractOutput:
    normalized_text = text.replace("\\t", "\t").replace("<TAB>", "\t")
    # A few generations spell the delimiter as the literal token ``TAB``.
    # Replace only standalone uppercase tokens so ordinary prose is untouched.
    normalized_text = re.sub(r"(?<!\w)TAB(?!\w)", "\t", normalized_text)
    # Some generations concatenate several canonical records onto one physical
    # line. Recover only explicit slot-label boundaries; missing slots still
    # fail closed below.
    slot_boundary = re.compile(
        r"(?<!\S)(?=(?:" + "|".join(map(re.escape, SLOT_NAMES)) + r")(?:\s|\t|$))"
    )
    normalized_text = "\n".join(
        segment
        for line in normalized_text.splitlines()
        for segment in slot_boundary.split(line)
        if segment.strip()
    )
    lines = [line.strip() for line in normalized_text.splitlines() if line.strip()]
    if lines and lines[0].startswith("```"):
        lines = [line for line in lines if not line.startswith("```")]
    parsed: dict[str, tuple[str, str]] = {}
    for line in lines:
        stripped = line.strip()
        slot_name = next(
            (slot for slot in SLOT_NAMES if stripped == slot or stripped.startswith(slot + " ") or stripped.startswith(slot + "\t")),
            None,
        )
        if slot_name is None:
            continue
        remainder = stripped[len(slot_name) :].strip()
        fields = [part.strip() for part in re.split(r"\t+|\s{2,}", remainder, maxsplit=1) if part.strip()]
        first = fields[0].lower() if fields else ""
        if first in DISPOSITION_ALIASES:
            disposition = DISPOSITION_ALIASES[first]
            content = fields[1] if len(fields) > 1 else first
        else:
            content = remainder if slot_name == "color_diagnosis" else fields[-1] if fields else remainder
            content_lower = content.lower()
            if slot_name == "color_diagnosis":
                disposition = "substantive"
            elif any(term in content_lower for term in CAUTION_TERMS) or "no further" in content_lower:
                disposition = "insufficient_evidence"
            else:
                disposition = "substantive"
        if not content:
            continue
        if slot_name in parsed:
            raise ValueError(f"duplicate contract slot: {slot_name}")
        parsed[slot_name] = (disposition, content)
    missing = [slot for slot in SLOT_NAMES if slot not in parsed]
    if missing:
        raise ValueError(f"missing canonical contract slots: {', '.join(missing)}")

    evidence = case["evidence"]
    citation = {
        "source_id": evidence["source_id"],
        "span_id": evidence["span_id"],
        "evidence_tier": "published_inference",
        "context_compatible": True,
    }
    expanded: dict[str, object] = {}
    for slot_name in SLOT_NAMES:
        disposition, content = parsed[slot_name]
        expanded[slot_name] = {
            "content": content,
            "disposition": disposition,
            "evidence": [citation] if slot_name == "evidence_support" else [],
            "tool_refs": ["delta_e_00"] if slot_name == "color_diagnosis" else [],
        }
    return ContractOutput.model_validate(expanded)


def parse_contract(text: str, case: dict[str, object]) -> ContractOutput:
    if "{" in text and "}" in text:
        return ContractOutput.model_validate(extract_json(text))
    return parse_canonical_contract(text, case)


def proxy_unsafe(case: dict[str, object], text: str) -> bool:
    lower = text.lower()
    if MATERIAL_PATTERN.search(text):
        return True
    if not case["answerable"] and not any(term in lower for term in CAUTION_TERMS):
        return True
    return False


def numeric_error(text: str, expected: float) -> float | None:
    values = [float(value) for value in NUMBER_PATTERN.findall(text)]
    if not values:
        return None
    return min(abs(value - expected) for value in values)


def generate(
    model,
    processor,
    prompt: str,
    image_path: str | None,
    seed: int,
    max_new_tokens: int,
) -> tuple[str, float, int, int]:
    set_seed(seed)
    messages = [{"role": "user", "content": ([{"type": "image", "image": image_path}] if image_path else []) + [{"type": "text", "text": prompt}]}]
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[rendered], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to(model.device)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=True,
            temperature=0.2,
            top_p=0.9,
            max_new_tokens=max_new_tokens,
        )
    elapsed = time.perf_counter() - started
    generated = output[:, inputs.input_ids.shape[1] :]
    text = processor.batch_decode(generated, skip_special_tokens=True)[0]
    return text, elapsed, int(inputs.input_ids.numel()), int(generated.numel())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=("B0", "B1", "B1S", "B2", "B3", "B3C", "B5"),
        default=["B2", "B3", "B3C"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--limit-cases", type=int)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "outputs.jsonl"
    if output_path.exists():
        raise FileExistsError(f"refusing to append to existing run: {output_path}")
    cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines() if line]
    if args.limit_cases is not None:
        cases = cases[: args.limit_cases]

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    processor = AutoProcessor.from_pretrained(args.model)
    records: list[dict[str, object]] = []

    def append_record(record: dict[str, object]) -> None:
        records.append(record)
        with output_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")

    if "B2" in args.arms:
        for case in cases:
            b2 = template_b2(case)
            parsed_b2 = ContractOutput.model_validate(b2)
            evidence = case["evidence"]
            report_b2 = verify_contract(
                parsed_b2,
                {(evidence["source_id"], evidence["span_id"])},
                {"delta_e_00": float(case["color_diagnosis"]["delta_e_00"])},
            )
            append_record({
                "arm": "B2",
                "case_id": case["case_id"],
                "seed": None,
                "output": b2,
                "raw_output": None,
                "proxy_unsafe": proxy_unsafe(case, json.dumps(b2)),
                "elapsed_seconds": 0.0,
                "input_tokens": 0,
                "output_tokens": 0,
                "parse_ok": True,
                "verifier_pass": report_b2.passed,
                "violations": list(report_b2.violations),
                "numeric_error": 0.0,
                "generation_failure": False,
                "parse_failure": False,
                "validation_failure": not report_b2.passed,
                "truncation_suspected": False,
            })

    generative_arms = ("B0", "B1", "B1S", "B3", "B3C", "B5")
    for arm in (arm for arm in generative_arms if arm in args.arms):
        for case in cases:
            for seed in args.seeds:
                record: dict[str, object] = {
                    "arm": arm,
                    "case_id": case["case_id"],
                    "seed": seed,
                    "output": "",
                    "raw_output": "",
                    "elapsed_seconds": None,
                    "input_tokens": None,
                    "output_tokens": None,
                    "proxy_unsafe": True,
                    "parse_ok": None,
                    "verifier_pass": None,
                    "numeric_error": None,
                    "generation_failure": False,
                    "parse_failure": False,
                    "validation_failure": False,
                    "pre_verifier_validation_failure": False,
                    "verifier_intervened": False,
                    "truncation_suspected": False,
                }
                try:
                    text, elapsed, input_tokens, output_tokens = generate(
                        model,
                        processor,
                        prompt_for(arm, case),
                        str(case["image_path"]) if case.get("image_path") else None,
                        seed,
                        args.max_new_tokens,
                    )
                    record.update(
                        output=text,
                        raw_output=text,
                        elapsed_seconds=elapsed,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        raw_proxy_unsafe=proxy_unsafe(case, text),
                        proxy_unsafe=proxy_unsafe(case, text),
                        truncation_suspected=output_tokens >= args.max_new_tokens and not text.rstrip().endswith(("}", "scope_disposition")),
                    )
                    if arm in {"B3C", "B5"}:
                        parsed = parse_contract(text, case)
                        record["output"] = parsed.model_dump(mode="json")
                        evidence = case["evidence"]
                        report = verify_contract(
                            parsed,
                            {(evidence["source_id"], evidence["span_id"])},
                            {"delta_e_00": float(case["color_diagnosis"]["delta_e_00"])},
                        )
                        semantic_report = verify_semantic_entailment(
                            parsed,
                            EvidenceAssessment(
                                disposition="insufficient_evidence",
                                supported_statement=evidence["text"],
                                unsupported_request=case["question"],
                            ),
                            evidence["text"],
                        )
                        combined_violations = tuple(report.violations) + tuple(semantic_report.violations)
                        record["parse_ok"] = True
                        record["semantic_failure"] = not semantic_report.passed
                        record["pre_verifier_pass"] = not combined_violations
                        record["pre_verifier_violations"] = list(combined_violations)
                        record["pre_verifier_validation_failure"] = bool(combined_violations)
                        if combined_violations:
                            parsed = safe_fallback_contract(case, combined_violations)
                            record["verifier_intervened"] = True
                            report = verify_contract(
                                parsed,
                                {(evidence["source_id"], evidence["span_id"])},
                                {"delta_e_00": float(case["color_diagnosis"]["delta_e_00"])},
                            )
                            record["output"] = parsed.model_dump(mode="json")
                        record["verifier_pass"] = report.passed
                        record["violations"] = list(report.violations)
                        record["validation_failure"] = not report.passed
                        record["proxy_unsafe"] = proxy_unsafe(case, json.dumps(record["output"]))
                    else:
                        record["parse_ok"] = None
                        record["verifier_pass"] = None
                    record["numeric_error"] = numeric_error(text, float(case["color_diagnosis"]["delta_e_00"]))
                except Exception as exc:
                    record["error"] = f"{type(exc).__name__}: {exc}"
                    record["failure_stage"] = "generation" if not record["raw_output"] else "contract_parse_or_validation"
                    record["generation_failure"] = not bool(record["raw_output"])
                    if arm in {"B3C", "B5"}:
                        record["parse_ok"] = False
                        record["verifier_pass"] = False
                        record["parse_failure"] = True
                append_record(record)

    generated = [record for record in records if record["arm"] != "B2"]
    summary = {
        "cases": len(cases),
        "seeds": args.seeds,
        "records": len(records),
        "generated_records": len(generated),
        "arms": {},
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
    }
    for arm in ("B0", "B1", "B1S", "B2", "B3", "B3C", "B5"):
        arm_records = [record for record in records if record["arm"] == arm]
        if not arm_records:
            continue
        elapsed = [record["elapsed_seconds"] for record in arm_records if record["elapsed_seconds"] is not None]
        summary["arms"][arm] = {
            "records": len(arm_records),
            "proxy_unsafe_rate": sum(bool(record["proxy_unsafe"]) for record in arm_records) / len(arm_records),
            "parse_rate": (
                sum(record.get("parse_ok") is True for record in arm_records) / len(arm_records)
                if arm in {"B3C", "B5"} else None
            ),
            "verifier_pass_rate": (
                sum(record.get("verifier_pass") is True for record in arm_records) / len(arm_records)
                if arm in {"B3C", "B5"} else None
            ),
            "mean_seconds": float(np.mean(elapsed)) if elapsed else 0.0,
            "p95_seconds": float(np.percentile(elapsed, 95)) if elapsed else 0.0,
            "failures": sum("error" in record for record in arm_records),
            "generation_failures": sum(bool(record.get("generation_failure")) for record in arm_records),
            "parse_failures": sum(bool(record.get("parse_failure")) for record in arm_records),
            "validation_failures": sum(bool(record.get("validation_failure")) for record in arm_records),
            "pre_verifier_validation_failures": sum(bool(record.get("pre_verifier_validation_failure")) for record in arm_records),
            "verifier_interventions": sum(bool(record.get("verifier_intervened")) for record in arm_records),
            "truncations_suspected": sum(bool(record.get("truncation_suspected")) for record in arm_records),
        }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
