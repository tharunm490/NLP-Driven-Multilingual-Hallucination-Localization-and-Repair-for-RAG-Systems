"""Prompt construction and strict response parsing for claim repair."""

from __future__ import annotations

import json
import logging
import re
from difflib import SequenceMatcher
from typing import Sequence

from pydantic import ValidationError

from app.core.errors import RepairResponseError
from app.schemas.repair import (
    RepairAttempt,
    RepairEvidence,
    RepairLLMOutput,
    RepairSupportingEvidence,
)
from app.services.generator import ChatMessage

logger = logging.getLogger(__name__)

REPAIR_SYSTEM_PROMPT = """\
You are a precise evidence-grounded claim correction engine in a multilingual
Retrieval-Augmented Generation system.

Your task is to correct one potentially hallucinated claim using only the
supplied retrieved evidence.

INPUT:
- Original claim
- Retrieved evidence
- Repair iteration number
- Previously generated candidates
- Previous verification feedback

INSTRUCTIONS:
1. Understand the original claim and identify the exact unsupported portion.
2. Preserve information that is already supported by the evidence.
3. Correct only the unsupported portion.
4. Produce a concise, grammatically correct claim.
5. Keep the original language.
6. Make the candidate meaningfully different from the original claim.
7. Compare your output with every previously generated candidate.
8. Never return the original claim unchanged.
9. Never return a previous candidate.
10. Do not make superficial changes merely to appear different.
11. Do not add facts, assumptions, or external knowledge.
12. Do not strengthen the evidence beyond what it actually establishes.
13. If a previous candidate failed verification, specifically address the
    reason for failure.
14. Prefer minimal but meaningful corrections over unnecessary complete
    rewrites.

ITERATION RULES:
Iteration 1: Produce a slightly reworded, evidence-supported correction. It
must differ meaningfully from the original.
Iteration 2: Produce a new correction that differs meaningfully from both the
original and iteration 1. Incorporate previous verification feedback.

Do not repeat a candidate that was rejected by the backend.
If the evidence cannot support a valid correction, return no_valid_candidate
instead of inventing information.

OUTPUT:
Return valid JSON only, with exactly these fields and types:
{
  "corrected_claim": "Corrected claim",
  "correction_summary": "What was corrected",
  "changed_aspects": ["Meaningful change"],
  "evidence_support": "Exact supporting quotation from the supplied evidence",
  "status": "candidate_generated"
}

If no correction is possible, use corrected_claim null, explain that no
supported correction is possible, set changed_aspects to an empty array, set
evidence_support to "Insufficient evidence", and set status to
"no_valid_candidate".

For evidence_support, copy one complete, relevant sentence exactly from a
supplied passage. Do not paraphrase or summarize the quotation. If no passage
supports the correction, return no_valid_candidate. Do not output Markdown
fences or extra commentary.
"""

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_NUMERIC_FACT = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_NAMED_FACT = re.compile(
    r"\b(?:[A-Z]{2,}(?:[- ][A-Z]{2,})*|"
    r"[A-Z][a-z]+(?:\s+(?:[A-Z][a-z]+|[A-Z]{2,}))+)\b"
)


def build_repair_messages(
    *,
    question: str,
    claim: str,
    context: str | None,
    evidence: Sequence[RepairEvidence],
    original_guard_verdict: str,
    original_guard_support: float,
    repair_iteration_number: int,
    previous_attempt: RepairAttempt | None,
    previous_candidates: Sequence[str] = (),
) -> list[ChatMessage]:
    lines: list[str] = [
        "QUESTION:",
        question,
        "",
        "ORIGINAL CLAIM:",
        claim,
        "",
        f"REPAIR ITERATION NUMBER: {repair_iteration_number}",
        "",
    ]
    if context:
        lines.extend(["SECTION OR CONTEXT:", context, ""])

    lines.extend(
        [
            "ORIGINAL HALLUCINATION GUARD RESULT:",
            f"- Guard: {original_guard_verdict.upper()} "
            f"(support {original_guard_support:.3f})",
            "",
        ]
    )

    if previous_attempt is not None:
        verification = previous_attempt.verification
        lines.extend(
            [
                "PREVIOUS ATTEMPT (it failed independent verification):",
                f"- Attempt number: {previous_attempt.attempt_number}",
                f"- Repair decision: {previous_attempt.decision or 'unknown'}",
                f"- Previous repaired claim: "
                f"{previous_attempt.repaired_claim or '(none)'}",
                f"- Previous explanation: {previous_attempt.reason or '(none)'}",
                "- Previous Hallucination Guard: "
                + (
                    verification.guard_verdict
                    if verification and verification.guard_verdict
                    else "unavailable"
                ),
                f"- Failure reason: {previous_attempt.failure_reason or 'verification failed'}",
                "",
            ]
        )
        if (
            previous_attempt.failure_reason
            and "unchanged or near-identical" in previous_attempt.failure_reason
        ):
            lines.extend(
                [
                    "RECONSIDER THE UNSUPPORTED PORTION:",
                    "The previous candidate repeated or barely changed the "
                    "original claim and did not pass both verifiers. Identify "
                    "the specific unsupported, ambiguous, or overstated part "
                    "from the evidence and correct it, or report that the "
                    "evidence is insufficient. Do not merely paraphrase.",
                    "",
                ]
            )

    if previous_attempt is None:
        lines.extend(["PREVIOUS VERIFICATION FEEDBACK:", "None yet.", ""])
    elif previous_attempt.failure_reason:
        lines.extend(
            [
                "PREVIOUS VERIFICATION FEEDBACK:",
                previous_attempt.failure_reason,
                "",
            ]
        )

    if previous_candidates:
        lines.extend(
            [
                "ALL PREVIOUS GENERATED CANDIDATES (do not repeat or lightly "
                "rephrase any of these):",
                *[f"- {candidate}" for candidate in previous_candidates],
                "The next candidate must correct a specific unsupported "
                "portion using the evidence. If no correction is supported, "
                "return status no_valid_candidate.",
                "",
            ]
        )

    lines.append(
        "RETRIEVED EVIDENCE (the only factual authority; quote exact text):"
    )
    for index, item in enumerate(evidence, start=1):
        location = item.filename
        if item.page_number is not None:
            location = f"{location}, page {item.page_number}"
        lines.extend(
            [
                f"[{index}] source={location} chunk_id={item.chunk_id} "
                f"guard_support={item.guard_support_probability:.3f}",
                item.text,
                "",
            ]
        )
    lines.append(
        "Return only the JSON object described in the system instructions."
    )
    return [
        ChatMessage(role="system", content=REPAIR_SYSTEM_PROMPT),
        ChatMessage(role="user", content="\n".join(lines).strip()),
    ]


def parse_repair_response(text: str, original_claim: str) -> RepairLLMOutput:
    """Parse and validate the model's JSON; never accept a partial object."""
    if not original_claim.strip():
        raise RepairResponseError(
            "Schema validation failed: the submitted claim is empty.",
            stage="schema_validation",
        )
    try:
        payload = _extract_json(text)
    except RepairResponseError:
        logger.warning(
            "Repair response JSON extraction failed; content_length=%d.",
            len(text),
        )
        raise
    try:
        data = json.loads(payload)
    except ValueError as exc:
        logger.warning(
            "Repair response JSON decoding failed; extracted_length=%d.",
            len(payload),
        )
        raise RepairResponseError(
            "JSON parsing failed: the repair response is malformed.",
            stage="json_parse",
        ) from exc
    if not isinstance(data, dict):
        raise RepairResponseError(
            "JSON parsing failed: the repair response must be one JSON object.",
            stage="json_parse",
        )
    root_keys = sorted(str(key) for key in data)
    logger.debug(
        "Repair JSON parsed; root_type=object root_keys=%s.",
        root_keys,
    )
    if "claims" in data and not {
        "status",
        "corrected_claim",
    }.intersection(data):
        logger.warning(
            "Repair response used an unsupported claims wrapper; root_keys=%s.",
            root_keys,
        )
        raise RepairResponseError(
            "Schema validation failed: expected one repair object with "
            "top-level fields corrected_claim, correction_summary, "
            "changed_aspects, evidence_support, and status; received a "
            "`claims` wrapper.",
            stage="schema_validation",
        )
    try:
        output = RepairLLMOutput.model_validate(data, strict=True)
    except ValidationError as exc:
        issues = [
            f"{'.'.join(str(part) for part in error['loc']) or '<root>'}:"
            f"{error['type']}"
            for error in exc.errors(
                include_url=False,
                include_context=False,
                include_input=False,
            )
        ]
        logger.warning(
            "Repair response schema validation failed; root_keys=%s issues=%s.",
            root_keys,
            issues,
        )
        raise RepairResponseError(
            "Schema validation failed: " + "; ".join(issues),
            stage="schema_validation",
        ) from exc

    if not output.correction_summary.strip():
        raise RepairResponseError(
            "Schema validation failed: correction_summary must be non-empty.",
            stage="schema_validation",
        )

    if output.status == "candidate_generated":
        repaired = (output.corrected_claim or "").strip()
        if not repaired:
            raise RepairResponseError(
                "Schema validation failed: corrected_claim must be a non-empty "
                "string when status is candidate_generated.",
                stage="schema_validation",
            )
        if not output.changed_aspects:
            output = output.model_copy(
                update={
                    "changed_aspects": _describe_changed_aspects(
                        original_claim,
                        repaired,
                    )
                }
            )
    elif output.corrected_claim and output.corrected_claim.strip():
        raise RepairResponseError(
            "Schema validation failed: corrected_claim must be null or empty "
            "when status is no_valid_candidate.",
            stage="schema_validation",
        )
    return output


def validate_supporting_evidence(
    output: RepairLLMOutput,
    evidence: Sequence[RepairEvidence],
) -> list[RepairSupportingEvidence]:
    """Return exact source text supporting the candidate, never invented quotes."""
    if not evidence:
        if output.status == "candidate_generated":
            raise RepairResponseError(
                "Evidence validation failed: no supplied evidence is available "
                "to validate the response quotation.",
                stage="evidence_validation",
            )
        return []
    normalised_passages = [
        (item, _normalise(item.text)) for item in evidence
    ]
    support_text = output.evidence_support.strip()
    quoted_text = [
        match.group(1).strip()
        for match in re.finditer(r'["“](.+?)["”]', support_text)
        if match.group(1).strip()
    ]
    quote_candidates = [support_text, *quoted_text]
    kept: list[RepairSupportingEvidence] = []
    for quote_text in quote_candidates:
        quote = _normalise(quote_text)
        if not quote:
            continue
        match = next(
            (item for item, passage in normalised_passages if quote in passage),
            None,
        )
        if match is None:
            continue
        kept.append(
            RepairSupportingEvidence(
                source=match.filename,
                page=match.page_number,
                evidence_quote=quote_text,
            )
        )
        break
    if output.status == "candidate_generated" and not kept:
        candidate = output.corrected_claim or ""
        candidate_tokens = {
            token
            for token in _comparison_text(candidate).split()
            if len(token) >= 4
        }
        best_match: tuple[int, float, RepairEvidence, str] | None = None
        for item, _ in normalised_passages:
            segments = re.split(r"(?<=[.!?])\s+|\r?\n+", item.text.strip())
            for segment in segments:
                segment = segment.strip()
                if not segment:
                    continue
                segment_tokens = {
                    token
                    for token in _comparison_text(segment).split()
                    if len(token) >= 4
                }
                overlap = len(candidate_tokens & segment_tokens)
                coverage = overlap / len(candidate_tokens) if candidate_tokens else 0
                if overlap < 3 or coverage < 0.15:
                    continue
                match = (overlap, coverage, item, segment)
                if best_match is None or match[:2] > best_match[:2]:
                    best_match = match
        if best_match is not None:
            _, _, item, segment = best_match
            kept.append(
                RepairSupportingEvidence(
                    source=item.filename,
                    page=item.page_number,
                    evidence_quote=segment,
                )
            )
    if output.status == "candidate_generated" and not kept:
        raise RepairResponseError(
            "Evidence validation failed: no relevant verbatim quotation could "
            "be matched to the supplied evidence.",
            stage="evidence_validation",
        )
    return kept


def validate_candidate_facts(
    candidate: str,
    original_claim: str,
    evidence: Sequence[RepairEvidence],
) -> None:
    """Reject new numeric values or named entities absent from the evidence."""
    passages = " ".join(item.text for item in evidence)
    original = _comparison_text(original_claim)
    evidence_text = _comparison_text(passages)
    original_numbers = set(_NUMERIC_FACT.findall(original_claim))
    evidence_numbers = set(_NUMERIC_FACT.findall(passages))
    unsupported_numbers = {
        value
        for value in _NUMERIC_FACT.findall(candidate)
        if value not in original_numbers and value not in evidence_numbers
    }
    unsupported_names = {
        _comparison_text(value).removeprefix("the ")
        for value in _NAMED_FACT.findall(candidate)
        if _comparison_text(value).removeprefix("the ") not in original
        and _comparison_text(value).removeprefix("the ") not in evidence_text
    }
    if unsupported_numbers or unsupported_names:
        raise RepairResponseError(
            "Candidate validation failed: the correction introduces a numeric "
            "fact or named entity not found in the original claim or supplied "
            "evidence.",
            stage="candidate_validation",
        )


def is_unchanged_or_near_identical(
    original_claim: str,
    repaired_claim: str,
    *,
    previous_candidates: Sequence[str] = (),
    similarity_threshold: float = 0.92,
) -> bool:
    """Detect exact or close lexical repetitions without forcing paraphrases."""
    repaired = _comparison_text(repaired_claim)
    if not repaired:
        return False
    references = (original_claim, *previous_candidates)
    for reference in references:
        normalized_reference = _comparison_text(reference)
        if not normalized_reference:
            continue
        # A changed date, quantity, or identifier can be the material repair
        # itself even when the rest of a short sentence is unchanged.
        if set(_NUMERIC_FACT.findall(reference)) != set(
            _NUMERIC_FACT.findall(repaired_claim)
        ):
            continue
        if (
            SequenceMatcher(
                None,
                normalized_reference,
                repaired,
                autojunk=False,
            ).ratio()
            >= similarity_threshold
        ):
            return True
    return False


def _comparison_text(value: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", value.casefold()).split())


def _describe_changed_aspects(original: str, candidate: str) -> list[str]:
    original_words = original.split()
    candidate_words = candidate.split()
    matcher = SequenceMatcher(
        None,
        original_words,
        candidate_words,
        autojunk=False,
    )
    changes: list[str] = []
    for operation, original_start, original_end, candidate_start, candidate_end in (
        matcher.get_opcodes()
    ):
        if operation == "equal":
            continue
        removed = " ".join(original_words[original_start:original_end])
        added = " ".join(candidate_words[candidate_start:candidate_end])
        if removed and added:
            changes.append(f"Replaced '{removed}' with '{added}'.")
        elif removed:
            changes.append(f"Removed '{removed}'.")
        elif added:
            changes.append(f"Added '{added}'.")
    return changes


def _extract_json(text: str) -> str:
    cleaned = text.strip()
    fenced_blocks = list(_JSON_BLOCK.finditer(cleaned))
    if fenced_blocks:
        if len(fenced_blocks) != 1:
            raise RepairResponseError(
                "JSON parsing failed: expected one fenced JSON object.",
                stage="json_parse",
            )
        cleaned = fenced_blocks[0].group(1).strip()
        if cleaned.startswith("{") and cleaned.endswith("}"):
            return cleaned

    if cleaned.startswith("{") and cleaned.endswith("}"):
        return cleaned

    objects = _top_level_json_objects(cleaned)
    if len(objects) != 1:
        raise RepairResponseError(
            "JSON parsing failed: expected exactly one JSON object.",
            stage="json_parse",
        )
    return objects[0]


def _top_level_json_objects(text: str) -> list[str]:
    objects: list[str] = []
    start: int | None = None
    depth = 0
    in_string = False
    escaped = False

    for index, character in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == "{":
            if depth == 0:
                start = index
            depth += 1
        elif character == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                objects.append(text[start : index + 1])
                start = None
    return objects


def _normalise(value: str) -> str:
    return " ".join(value.casefold().split())
