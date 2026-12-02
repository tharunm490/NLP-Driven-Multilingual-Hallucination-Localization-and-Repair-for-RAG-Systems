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
You repair factual claims from a document-grounded answer independently.

Rules:
- The supplied document passages are the ONLY factual authority.
- Carefully compare every part of the original claim with the supplied
  evidence. Identify which details are explicitly supported, unsupported,
  ambiguous, overstated, or missing evidence.
- Do not use external knowledge, assumptions, or pretrained knowledge.
- Do not invent information or document references.
- Preserve the original meaning and wording wherever the evidence supports it.
- If the original claim is fully supported, do not invent a correction or
  paraphrase merely to make it look different.
- If any part is unsupported, ambiguous, or overstated, correct that specific
  part using the evidence; do not simply repeat or lightly rephrase the claim.
- Narrow the statement when only part of the original claim is supported, and
  keep the corrected claim concise and independently verifiable.
- Do not add unrelated factual assertions.
- Do not fabricate document names or page numbers.
- Keep the corrected claim grammatically complete.
- Preserve the original answer's language.
- Process the single submitted claim independently. Never create additional
  claims.
- If the supplied evidence cannot establish the claim or support a reliable
  correction, return INSUFFICIENT_EVIDENCE.
- If the claim cannot be usefully corrected and is unnecessary to the answer,
  return REMOVED.
- Return exactly one JSON object and nothing else. Do not use markdown fences.
- Include every field shown in the response schema. Use the exact field names
  and value types shown. Do not add a wrapper object or a `claims` array.

Allowed status values:
- REPAIRED: the claim was rewritten into a statement supported by the evidence.
- QUALIFIED: only part of the claim was supported, so it was narrowed.
- REMOVED: the claim cannot be usefully corrected and is unnecessary.
- INSUFFICIENT_EVIDENCE: the evidence does not establish the claim or a reliable
  correction.

Return one JSON object for the single submitted claim using this exact shape:
{
  "status": "REPAIRED",
  "original_claim": "Exact original claim",
  "repaired_claim": "Corrected factual claim",
  "reason": "Explanation of the correction",
  "supporting_evidence": [
    {
      "source": "iso27001.pdf",
      "page": 10,
      "evidence_quote": "Exact passage copied from the supplied evidence"
    }
  ]
}

All five top-level fields are required. `status`, `original_claim`,
`repaired_claim`, and `reason` are strings; `repaired_claim` may be null only
for REMOVED or INSUFFICIENT_EVIDENCE. `supporting_evidence` is an array of
objects with string `source`, integer-or-null `page`, and string
`evidence_quote`. For REMOVED or INSUFFICIENT_EVIDENCE, the array may be empty.
For REPAIRED or QUALIFIED, `repaired_claim` must be a non-empty string and at
least one evidence quote must exactly match supplied evidence.
"""

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def build_repair_messages(
    *,
    question: str,
    claim: str,
    context: str | None,
    evidence: Sequence[RepairEvidence],
    original_nli_status: str | None,
    original_nli_confidence: float | None,
    original_guard_verdict: str,
    original_guard_support: float,
    previous_attempt: RepairAttempt | None,
) -> list[ChatMessage]:
    lines: list[str] = [
        "QUESTION:",
        question,
        "",
        "ORIGINAL CLAIM:",
        claim,
        "",
    ]
    if context:
        lines.extend(["SECTION OR CONTEXT:", context, ""])

    lines.extend(
        [
            "ORIGINAL VERIFICATION:",
            "- NLI: "
            + (
                f"{original_nli_status}"
                + (
                    f" (confidence {original_nli_confidence:.3f})"
                    if original_nli_confidence is not None
                    else ""
                )
                if original_nli_status
                else "unavailable"
            ),
            f"- Hallucination Guard: {original_guard_verdict.upper()} "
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
                "- Previous NLI: "
                + (verification.nli_status if verification and verification.nli_status else "unavailable"),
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

    lines.append(
        "SUPPLIED EVIDENCE (the only factual authority; quote exact text):"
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
    if "claims" in data and not {"status", "original_claim"}.intersection(data):
        logger.warning(
            "Repair response used an unsupported claims wrapper; root_keys=%s.",
            root_keys,
        )
        raise RepairResponseError(
            "Schema validation failed: expected one repair object with "
            "top-level fields status, original_claim, repaired_claim, reason, "
            "and supporting_evidence; received a `claims` wrapper.",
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

    if _normalise(output.original_claim) != _normalise(original_claim):
        raise RepairResponseError(
            "Schema validation failed: the response's original_claim does not "
            "match the submitted claim.",
            stage="schema_validation",
        )
    repaired = (output.repaired_claim or "").strip()
    if output.status in {"REPAIRED", "QUALIFIED"}:
        if not repaired:
            raise RepairResponseError(
                "Schema validation failed: repaired_claim must be a non-empty "
                "string for a repair decision.",
                stage="schema_validation",
            )
        if not output.supporting_evidence:
            raise RepairResponseError(
                "Schema validation failed: supporting_evidence must not be "
                "empty for a repair decision.",
                stage="schema_validation",
            )
    return output


def validate_supporting_evidence(
    output: RepairLLMOutput,
    evidence: Sequence[RepairEvidence],
) -> list[RepairSupportingEvidence]:
    """Keep only references whose quote really occurs in the supplied evidence."""
    if not evidence:
        if output.status in {"REPAIRED", "QUALIFIED"}:
            raise RepairResponseError(
                "Evidence validation failed: no supplied evidence is available "
                "to validate the response quotation.",
                stage="evidence_validation",
            )
        return []
    normalised_passages = [
        (item, _normalise(item.text)) for item in evidence
    ]
    kept: list[RepairSupportingEvidence] = []
    for reference in output.supporting_evidence:
        quote = _normalise(reference.evidence_quote)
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
                evidence_quote=reference.evidence_quote,
            )
        )
    if output.status in {"REPAIRED", "QUALIFIED"} and not kept:
        raise RepairResponseError(
            "Evidence validation failed: no response quotation matches the "
            "supplied evidence.",
            stage="evidence_validation",
        )
    return kept


def is_unchanged_or_near_identical(
    original_claim: str,
    repaired_claim: str,
    *,
    similarity_threshold: float = 0.92,
) -> bool:
    """Detect exact or close lexical repetitions without forcing paraphrases."""
    original = _comparison_text(original_claim)
    repaired = _comparison_text(repaired_claim)
    if not original or not repaired:
        return False
    return (
        SequenceMatcher(None, original, repaired, autojunk=False).ratio()
        >= similarity_threshold
    )


def _comparison_text(value: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", value.casefold()).split())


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
