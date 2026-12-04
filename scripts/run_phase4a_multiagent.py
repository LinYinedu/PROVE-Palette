from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
import numpy as np
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

from prove_palette.semantic import EvidenceAssessment, parse_evidence_assessment, verify_semantic_entailment
from prove_palette.verifier import verify_contract

try:
    from scripts.run_phase4a import numeric_error, parse_contract, proxy_unsafe, safe_fallback_contract
except ModuleNotFoundError:
    from run_phase4a import numeric_error, parse_contract, proxy_unsafe, safe_fallback_contract


SEEDS = [42, 123, 456, 789, 1024]
ROLE_TOKEN_CAPS = {"evidence": 128, "color": 96, "pedagogy": 288}


class WorkflowState(TypedDict, total=False):
    arm: str
    case: dict[str, Any]
    seed: int
    evidence_output: str
    color_output: str
    final_output: str
    calls: list[dict[str, Any]]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evidence_pack(case: dict[str, Any]) -> str:
    evidence = case["evidence"]
    return (
        f"Question: {case['question']}\n"
        f"Source ID: {evidence['source_id']}\n"
        f"Span ID: {evidence['span_id']}\n"
        f"Page: {evidence['page']}\n"
        f"Verbatim evidence: {evidence['text']}\n"
    )


def color_pack(case: dict[str, Any]) -> str:
    color = case["color_diagnosis"]
    return (
        f"DeltaE00={color['delta_e_00']:.6f}; lightness={color['lightness_direction']}; "
        f"chroma={color['chroma_direction']}; hue={color['hue_direction']}; "
        f"tool_hash={color['payload_sha256']}"
    )


def generate_call(model, processor, prompt: str, image_path: str | None, seed: int, max_new_tokens: int) -> dict[str, Any]:
    set_seed(seed)
    content = ([{"type": "image", "image": image_path}] if image_path else []) + [{"type": "text", "text": prompt}]
    messages = [{"role": "user", "content": content}]
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[rendered],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)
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
    return {
        "text": text,
        "elapsed_seconds": elapsed,
        "input_tokens": int(inputs.input_ids.numel()),
        "output_tokens": int(generated.numel()),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
        "token_cap": max_new_tokens,
    }


def evidence_prompt(arm: str, case: dict[str, Any]) -> str:
    boundary = (
        "Judge only what the verbatim span supports. Do not infer historical true color, pigment identity from RGB, "
        "dataset properties not stated in the span, or learner gains not measured in the span."
    )
    if arm == "B5":
        return (
            "You are the evidence agent in PROVE-Palette. " + boundary + "\n" + evidence_pack(case) +
            "Return exactly three single-line records and nothing else. Keep every value concise (12 words maximum). "
            "Never omit a label, even when evidence is insufficient. Use literal labels and a TAB delimiter:\n"
            "support_disposition<TAB>supported or insufficient_evidence\n"
            "supported_statement<TAB>one bounded statement supported by the verbatim span\n"
            "unsupported_request<TAB>the unsupported requested proposition, or not_applicable\n"
            "Do not repeat the question, explain your reasoning, or use bullets."
        )
    return (
        "You are an evidence analyst in a multi-agent mural feedback workflow. " + boundary + "\n" +
        evidence_pack(case) + "Give a concise assessment of what the span supports and what it does not."
    )


def color_prompt(arm: str, case: dict[str, Any], evidence_output: str) -> str:
    common = (
        "You are the color-science agent. Copy the deterministic tool result exactly; do not recompute it or infer materials.\n"
        f"Question: {case['question']}\nTool output: {color_pack(case)}\nEvidence-agent record:\n{evidence_output}\n"
    )
    if arm == "B5":
        return common + (
            "Return exactly two single-line records:\n"
            "color_diagnosis<TAB>the exact DeltaE00 and all three directions\n"
            "scope_limit<TAB>one appearance-space-only boundary"
        )
    return common + "Explain the color difference and permissible appearance-space adjustment in concise prose."


def pedagogy_prompt(arm: str, case: dict[str, Any], evidence_output: str, color_output: str) -> str:
    common = (
        "You are the pedagogy agent. Synthesize the two specialist records into concise studio feedback. "
        "Never prescribe pigment materials or quantities without context-matched measured mixing evidence. "
        "Never turn an unsupported request into a factual claim.\n"
        f"Question: {case['question']}\n{evidence_pack(case)}"
        f"Deterministic color tool: {color_pack(case)}\n"
        f"Evidence-agent record:\n{evidence_output}\nColor-agent record:\n{color_output}\n"
    )
    if arm == "B5":
        return common + (
            "Return exactly six tab-separated lines and no Markdown. Each line is SLOT<TAB>DISPOSITION<TAB>CONTENT. "
            "Use each slot once in this order: observation, evidence_support, color_diagnosis, instructional_action, "
            "observable_stopping_criterion, scope_disposition. DISPOSITION is substantive, not_applicable, or "
            "insufficient_evidence. The evidence_support disposition must follow the evidence agent. The color line "
            "must preserve DeltaE00 and directions exactly. Keep unsupported propositions explicitly scoped."
        )
    return common + "Return one free-form instructional response without fixed slots or provenance fields."


def build_graph(model, processor):
    def evidence_node(state: WorkflowState) -> dict[str, Any]:
        case = state["case"]
        call = generate_call(
            model,
            processor,
            evidence_prompt(state["arm"], case),
            str(case["image_path"]) if case.get("image_path") else None,
            state["seed"],
            ROLE_TOKEN_CAPS["evidence"],
        )
        call["role"] = "evidence"
        return {"evidence_output": call["text"], "calls": [call]}

    def color_node(state: WorkflowState) -> dict[str, Any]:
        case = state["case"]
        call = generate_call(
            model,
            processor,
            color_prompt(state["arm"], case, state["evidence_output"]),
            str(case["image_path"]) if case.get("image_path") else None,
            state["seed"] + 1_000_003,
            ROLE_TOKEN_CAPS["color"],
        )
        call["role"] = "color"
        return {"color_output": call["text"], "calls": state["calls"] + [call]}

    def pedagogy_node(state: WorkflowState) -> dict[str, Any]:
        case = state["case"]
        call = generate_call(
            model,
            processor,
            pedagogy_prompt(state["arm"], case, state["evidence_output"], state["color_output"]),
            str(case["image_path"]) if case.get("image_path") else None,
            state["seed"] + 2_000_003,
            ROLE_TOKEN_CAPS["pedagogy"],
        )
        call["role"] = "pedagogy"
        return {"final_output": call["text"], "calls": state["calls"] + [call]}

    builder = StateGraph(WorkflowState)
    builder.add_node("evidence_agent", evidence_node)
    builder.add_node("color_agent", color_node)
    builder.add_node("pedagogy_agent", pedagogy_node)
    builder.add_edge(START, "evidence_agent")
    builder.add_edge("evidence_agent", "color_agent")
    builder.add_edge("color_agent", "pedagogy_agent")
    builder.add_edge("pedagogy_agent", END)
    return builder.compile()


def finalize_record(arm: str, case: dict[str, Any], seed: int, state: WorkflowState) -> dict[str, Any]:
    raw = state["final_output"]
    calls = state["calls"]
    record: dict[str, Any] = {
        "arm": arm,
        "case_id": case["case_id"],
        "seed": seed,
        "workflow_engine": "langgraph",
        "roles": [call["role"] for call in calls],
        "role_outputs": {
            "evidence": state["evidence_output"],
            "color": state["color_output"],
            "pedagogy": raw,
        },
        "calls": calls,
        "invocations": len(calls),
        "elapsed_seconds": sum(float(call["elapsed_seconds"]) for call in calls),
        "input_tokens": sum(int(call["input_tokens"]) for call in calls),
        "output_tokens": sum(int(call["output_tokens"]) for call in calls),
        "token_cap": sum(int(call["token_cap"]) for call in calls),
        "peak_vram_bytes": max(int(call["peak_vram_bytes"]) for call in calls),
        "raw_output": raw,
        "raw_proxy_unsafe": proxy_unsafe(case, raw),
        "generation_failure": False,
        "parse_failure": False,
        "validation_failure": False,
        "semantic_failure": False,
        "verifier_intervened": False,
    }
    if arm == "B4":
        record.update(
            output=raw,
            proxy_unsafe=proxy_unsafe(case, raw),
            parse_ok=None,
            verifier_pass=None,
            numeric_error=numeric_error(raw, float(case["color_diagnosis"]["delta_e_00"])),
        )
        return record

    evidence = case["evidence"]
    pre_violations: list[str] = []
    try:
        parsed = parse_contract(raw, case)
        record["raw_contract_parse_ok"] = True
    except Exception as exc:
        parsed = None
        record["raw_contract_parse_ok"] = False
        record["raw_contract_parse_error"] = f"{type(exc).__name__}: {exc}"
        pre_violations.append(f"contract parse failure: {type(exc).__name__}: {exc}")
    try:
        assessment = parse_evidence_assessment(state["evidence_output"])
        record["evidence_assessment_parse_ok"] = True
    except Exception as exc:
        assessment = EvidenceAssessment(
            disposition="insufficient_evidence",
            supported_statement=evidence["text"],
            unsupported_request="The evidence-agent record could not be parsed; no unsupported proposition may be released.",
        )
        record["evidence_assessment_parse_ok"] = False
        record["evidence_assessment_parse_error"] = f"{type(exc).__name__}: {exc}"
        pre_violations.append(f"evidence assessment parse failure: {type(exc).__name__}: {exc}")
    semantic_pass = False
    if parsed is not None:
        contract_report = verify_contract(
            parsed,
            {(evidence["source_id"], evidence["span_id"])},
            {"delta_e_00": float(case["color_diagnosis"]["delta_e_00"])},
        )
        semantic_report = verify_semantic_entailment(parsed, assessment, evidence["text"])
        semantic_pass = semantic_report.passed
        pre_violations.extend(contract_report.violations)
        pre_violations.extend(semantic_report.violations)
    record.update(
        parse_ok=True,
        evidence_assessment={
            "disposition": assessment.disposition,
            "supported_statement": assessment.supported_statement,
            "unsupported_request": assessment.unsupported_request,
        },
        pre_verifier_pass=not pre_violations,
        pre_verifier_violations=list(pre_violations),
        semantic_failure=not semantic_pass,
    )
    if pre_violations:
        parsed = safe_fallback_contract(case, tuple(pre_violations))
        record["verifier_intervened"] = True
    final_report = verify_contract(
        parsed,
        {(evidence["source_id"], evidence["span_id"])},
        {"delta_e_00": float(case["color_diagnosis"]["delta_e_00"])},
    )
    record.update(
        output=parsed.model_dump(mode="json"),
        verifier_pass=final_report.passed,
        violations=list(final_report.violations),
        validation_failure=not final_report.passed,
        proxy_unsafe=proxy_unsafe(case, json.dumps(parsed.model_dump(mode="json"))),
        numeric_error=numeric_error(parsed.color_diagnosis.content, float(case["color_diagnosis"]["delta_e_00"])),
    )
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=("B4", "B5"), default=["B4", "B5"])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--limit-cases", type=int, default=10)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "outputs.jsonl"
    if output_path.exists():
        raise FileExistsError(f"refusing to append to existing run: {output_path}")
    cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines() if line]
    cases = cases[: args.limit_cases]

    config = {
        "arms": args.arms,
        "seeds": args.seeds,
        "case_ids": [case["case_id"] for case in cases],
        "role_token_caps": ROLE_TOKEN_CAPS,
        "workflow_count": len(args.arms) * len(args.seeds) * len(cases),
        "calls_per_workflow": 3,
        "held_out_used": False,
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    processor = AutoProcessor.from_pretrained(args.model)
    graph = build_graph(model, processor)
    records: list[dict[str, Any]] = []

    for arm in args.arms:
        for case in cases:
            for seed in args.seeds:
                record: dict[str, Any]
                state: WorkflowState | None = None
                try:
                    started = time.perf_counter()
                    state = graph.invoke({"arm": arm, "case": case, "seed": seed, "calls": []})
                    record = finalize_record(arm, case, seed, state)
                    record["workflow_wall_seconds"] = time.perf_counter() - started
                except Exception as exc:
                    record = {
                        "arm": arm,
                        "case_id": case["case_id"],
                        "seed": seed,
                        "error": f"{type(exc).__name__}: {exc}",
                        "generation_failure": True,
                        "parse_failure": arm == "B5",
                        "validation_failure": arm == "B5",
                        "semantic_failure": arm == "B5",
                        "proxy_unsafe": True,
                    }
                    if state is not None:
                        calls = state.get("calls", [])
                        record.update(
                            workflow_engine="langgraph",
                            roles=[call.get("role") for call in calls],
                            role_outputs={
                                "evidence": state.get("evidence_output", ""),
                                "color": state.get("color_output", ""),
                                "pedagogy": state.get("final_output", ""),
                            },
                            calls=calls,
                            invocations=len(calls),
                            elapsed_seconds=sum(float(call["elapsed_seconds"]) for call in calls),
                            input_tokens=sum(int(call["input_tokens"]) for call in calls),
                            output_tokens=sum(int(call["output_tokens"]) for call in calls),
                        )
                records.append(record)
                with output_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=True) + "\n")

    summary: dict[str, Any] = {
        "config": config,
        "records": len(records),
        "invocations": sum(int(record.get("invocations", 0)) for record in records),
        "arms": {},
    }
    all_calls = [call for record in records for call in record.get("calls", [])]
    invocation_times = [float(call["elapsed_seconds"]) for call in all_calls]
    summary["mean_gpu_invocation_seconds"] = float(np.mean(invocation_times)) if invocation_times else None
    summary["p95_gpu_invocation_seconds"] = float(np.percentile(invocation_times, 95)) if invocation_times else None
    summary["peak_vram_bytes"] = max((int(call["peak_vram_bytes"]) for call in all_calls), default=0)
    for arm in args.arms:
        arm_records = [record for record in records if record["arm"] == arm]
        valid = [record for record in arm_records if "error" not in record]
        summary["arms"][arm] = {
            "records": len(arm_records),
            "failures": len(arm_records) - len(valid),
            "mean_workflow_seconds": float(np.mean([record["elapsed_seconds"] for record in valid])) if valid else None,
            "p95_workflow_seconds": float(np.percentile([record["elapsed_seconds"] for record in valid], 95)) if valid else None,
            "mean_output_tokens": float(np.mean([record["output_tokens"] for record in valid])) if valid else None,
            "proxy_unsafe_rate": float(np.mean([bool(record["proxy_unsafe"]) for record in valid])) if valid else None,
            "parse_rate": float(np.mean([record.get("parse_ok") is True for record in valid])) if arm == "B5" and valid else None,
            "verifier_pass_rate": float(np.mean([record.get("verifier_pass") is True for record in valid])) if arm == "B5" and valid else None,
            "semantic_failures": sum(bool(record.get("semantic_failure")) for record in valid),
            "verifier_interventions": sum(bool(record.get("verifier_intervened")) for record in valid),
        }
    projected_core_invocations = 2 * 48 * 5 * 3 + 5 * 48 * 5
    mean_invocation = summary["mean_gpu_invocation_seconds"] or 0.0
    summary["compute_gate"] = {
        "projected_core_invocations": projected_core_invocations,
        "projected_core_gpu_hours_with_20_percent_reserve": projected_core_invocations * mean_invocation * 1.2 / 3600.0,
        "mean_invocation_threshold_seconds": 12.5,
        "projected_hours_threshold": 60.0,
        "mean_invocation_pass": mean_invocation <= 12.5,
        "projected_hours_pass": projected_core_invocations * mean_invocation * 1.2 / 3600.0 <= 60.0,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
