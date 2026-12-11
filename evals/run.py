"""Offline evaluation of the support agent against a fixed case file."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from agent import (
    MODEL, STARTER_CASES, InvestigationEvidence, configured_tracing, generation_provider, investigate,
)
from retrieval import PAPERS


def _load_cases(path: Path) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    sources = {
        paper["source_id"]: paper["pages"]
        for paper in json.loads((PAPERS / "manifest.json").read_text(encoding="utf-8"))
    }
    if not isinstance(cases, list) or not cases:
        raise ValueError("The cases file must contain a nonempty JSON array.")
    seen = set()
    for case in cases:
        if not isinstance(case, dict) or any(
            not isinstance(case.get(key), str) or not case[key].strip()
            for key in ("id", "query", "expected_behavior")
        ):
            raise ValueError("Each case needs a nonempty id, query, and expected_behavior.")
        case_id = case["id"]
        if case_id in seen:
            raise ValueError(f"Duplicate case id: {case_id}")
        seen.add(case_id)
        outcome, citations = case.get("expected_outcome"), case.get("expected_citations")
        if outcome not in ("answer", "insufficient_evidence") or not isinstance(citations, list):
            raise ValueError(f"{case_id}: provide a valid outcome and expected_citations list.")
        if bool(citations) != (outcome == "answer"):
            raise ValueError(f"{case_id}: answerable cases need evidence; escalation cases use [].")
        for citation in citations:
            if not isinstance(citation, dict):
                raise ValueError(f"{case_id}: expected citations must be objects.")
            source = citation.get("source_id")
            page = citation.get("pdf_page")
            quote = citation.get("quote", "")
            if (
                not isinstance(source, str) or source not in sources
                or type(page) is not int or not 1 <= page <= sources[source]
                or not isinstance(quote, str) or ("quote" in citation and not quote.strip())
            ):
                raise ValueError(f"{case_id}: provide a manifest source, physical PDF page, and optional quote.")
    return cases


def _assess(row: dict) -> None:
    expected = row["expected"]
    result = row["result"]
    passages = row["retrieved_passages"]
    answerable = expected["expected_outcome"] == "answer"
    citations = {(item["source_id"], item["page"]) for item in result["citations"]} if result else set()
    retrieved = {(item["source_id"], item["page"]) for item in passages or []}

    evidence_checks = []
    for item in expected["expected_citations"]:
        key = item["source_id"], item["pdf_page"]
        quote = " ".join(item.get("quote", "").split())
        found = None if passages is None else any(
            (passage["source_id"], passage["page"]) == key
            and quote in " ".join(passage["text"].split())
            for passage in passages
        )
        evidence_checks.append({
            **item,
            "retrieved": found,
            "cited": key in citations if result else None,
        })

    checks = row["checks"] = {
        "outcome_matches": result["outcome"] == expected["expected_outcome"] if result else None,
        "expected_evidence_retrieved": all(item["retrieved"] for item in evidence_checks)
        if answerable and passages is not None else None,
        "expected_evidence_cited": all(item["cited"] for item in evidence_checks)
        if answerable and result else None,
        "citations_reference_retrieved_pages": bool(citations) and citations <= retrieved
        if result and result["outcome"] == "answer" else None,
        "escalation_shape": (
            result["outcome"] == "insufficient_evidence" and bool(result["escalation_reason"])
            and result["answer"] is None and not citations
        ) if not answerable and result else None,
    }
    row["evidence_checks"] = evidence_checks
    failures = [check for check, passed in checks.items() if passed is False]
    if row["execution_error"]:
        failures.insert(0, "execution_error")

    review = row["review"]
    for name in ("answer_correctness", "citation_support", "appropriate_escalation"):
        if review is not None and review.get(name) is False:
            failures.append(name)
    row["failures"] = failures
    row["status"] = "failed" if failures else "passed" if review is not None else "needs_review"


def _run_case(case: dict, tracing, generator=None) -> dict:
    evidence = InvestigationEvidence()
    started = perf_counter()
    result, error = None, None
    try:
        result = investigate(
            case["query"], tracing=tracing, case_id=case["id"], evidence=evidence, generator=generator,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        error = {
            "stage": "retrieval" if evidence.passages is None else "synthesis",
            "type": type(exc).__name__,
            "message": str(exc),
        }
    row = {
        "case_id": case["id"],
        "query": case["query"],
        "expected": {key: value for key, value in case.items() if key not in ("id", "query")},
        "result": result,
        "retrieved_passages": evidence.passages,
        "trace_id": evidence.trace_id,
        "elapsed_ms": round((perf_counter() - started) * 1000, 1),
        "execution_error": error,
        "review": None,
    }
    _assess(row)
    return row


def _summarize(report: dict) -> None:
    status_counts = Counter(row["status"] for row in report["cases"])
    report["summary"] = {
        "total": len(report["cases"]),
        **{status: status_counts[status] for status in ("passed", "failed", "needs_review")},
    }


def _apply_reviews(report: dict, reviews: dict) -> None:
    if reviews.get("run_id") != report["run_id"]:
        raise ValueError("Reviews must use the run_id of the exact report being reviewed.")
    if not isinstance(reviews.get("reviewer"), str) or not reviews["reviewer"].strip():
        raise ValueError("Provide a reviewer name or role.")
    rows = {row["case_id"]: row for row in report["cases"]}
    entries = reviews.get("cases")
    if not isinstance(entries, dict) or not entries or not entries.keys() <= rows.keys():
        raise ValueError("Reviews must contain case IDs from this report.")
    for case_id, entry in entries.items():
        row = rows[case_id]
        if row["execution_error"]:
            raise ValueError(f"{case_id}: rerun the case before grading an execution error.")
        metrics = ("answer_correctness", "citation_support") if (
            row["expected"]["expected_outcome"] == "answer"
        ) else ("appropriate_escalation",)
        if not isinstance(entry, dict) or any(type(entry.get(key)) is not bool for key in metrics):
            raise ValueError(f"{case_id}: provide true/false for {', '.join(metrics)}.")
        note = entry.get("note")
        if not isinstance(note, str) or not note.strip():
            raise ValueError(f"{case_id}: provide a short review note.")
        row["review"] = {
            "reviewer": reviews["reviewer"],
            **{key: entry[key] for key in metrics},
            "note": note,
        }
        _assess(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run the agent and emit a JSON evaluation report")
    run.add_argument("--cases", type=Path, default=STARTER_CASES)
    run.add_argument("--provider", choices=("ollama", "openai"), default="ollama")
    review = commands.add_parser("review", help="apply semantic judgments to an existing report")
    review.add_argument("report", type=Path)
    review.add_argument("reviews", type=Path)
    args = parser.parse_args()

    try:
        if args.command == "run":
            cases = _load_cases(args.cases)
            with generation_provider(args.provider) as generator:
                tracing = configured_tracing()
                try:
                    report = {
                        "run_id": uuid4().hex,
                        "case_file": str(args.cases),
                        "generation": {"provider": args.provider, "model": generator.model if generator else MODEL},
                        "cases": [_run_case(case, tracing, generator) for case in cases],
                    }
                finally:
                    if tracing is not None:
                        tracing.flush()
        else:
            report = json.loads(args.report.read_text(encoding="utf-8"))
            _apply_reviews(report, json.loads(args.reviews.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    _summarize(report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
