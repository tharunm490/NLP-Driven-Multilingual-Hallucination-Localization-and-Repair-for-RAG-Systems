"""Tests for parsing and validating model-generated repair responses."""

from __future__ import annotations

import json

import pytest

from app.core.errors import RepairResponseError
from app.schemas.repair import RepairEvidence
from app.services.repair_prompt import (
    is_unchanged_or_near_identical,
    parse_repair_response,
    validate_candidate_facts,
    validate_supporting_evidence,
)

ORIGINAL_CLAIM = "The policy protects confidential information."
EVIDENCE_TEXT = "The policy requires access controls for confidential information."
EVIDENCE_QUOTE = "requires access controls for confidential information"


def _payload(
    *,
    corrected_claim: object = 'The policy requires access controls.\nIt says, "confidential information".',
    evidence_quote: str = EVIDENCE_QUOTE,
) -> dict[str, object]:
    return {
        "corrected_claim": corrected_claim,
        "correction_summary": "Narrowed the claim to the passage.",
        "changed_aspects": ["Removed unsupported details."],
        "evidence_support": evidence_quote,
        "status": "candidate_generated",
    }


def _evidence() -> list[RepairEvidence]:
    return [
        RepairEvidence(
            evidence_id="e1",
            document_id="doc1",
            filename="policy.pdf",
            chunk_id="chunk1",
            chunk_index=0,
            page_number=4,
            text=EVIDENCE_TEXT,
            retrieval_score=0.9,
            retrieval_similarity=0.9,
            guard_support_probability=0.9,
            guard_raw_label="SUPPORTED",
        )
    ]


@pytest.mark.parametrize(
    "wrap",
    [
        lambda value: value,
        lambda value: f"```json\n{value}\n```",
        lambda value: f"Repair result follows:\n{value}\nEnd of response.",
    ],
    ids=["direct-json", "markdown-fence", "surrounding-text"],
)
def test_parse_repair_response_formats(wrap):
    encoded = json.dumps(_payload())

    output = parse_repair_response(wrap(encoded), ORIGINAL_CLAIM)

    assert output.corrected_claim == (
        'The policy requires access controls.\nIt says, "confidential information".'
    )


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("missing_summary", "correction_summary"),
        ("incorrect_type", "corrected_claim"),
        ("empty_claim", "non-empty"),
    ],
    ids=[
        "missing-required-field",
        "incorrect-field-type",
        "empty-claim",
    ],
)
def test_invalid_repair_schema_is_rejected(mode, message):
    payload = _payload()
    if mode == "missing_summary":
        payload.pop("correction_summary")
    elif mode == "incorrect_type":
        payload["corrected_claim"] = 12
    elif mode == "empty_claim":
        payload["corrected_claim"] = ""
    with pytest.raises(RepairResponseError, match=message) as error:
        parse_repair_response(json.dumps(payload), ORIGINAL_CLAIM)

    assert error.value.stage == "schema_validation"


@pytest.mark.parametrize("remove_field", [False, True])
def test_missing_changed_aspects_are_derived_from_candidate(remove_field: bool):
    payload = _payload()
    if remove_field:
        payload.pop("changed_aspects")
    else:
        payload["changed_aspects"] = []

    output = parse_repair_response(json.dumps(payload), ORIGINAL_CLAIM)

    assert output.changed_aspects
    assert "Replaced" in output.changed_aspects[0]


def test_invalid_evidence_quote_is_rejected_before_verification():
    output = parse_repair_response(
        json.dumps(
            _payload(
                corrected_claim="Oranges grow under the ocean.",
                evidence_quote="This sentence is not in the evidence.",
            )
        ),
        ORIGINAL_CLAIM,
    )

    with pytest.raises(RepairResponseError, match="Evidence validation failed") as error:
        validate_supporting_evidence(output, _evidence())

    assert error.value.stage == "evidence_validation"


@pytest.mark.parametrize(
    "evidence_quote",
    ["", "The policy controls access for confidential data.", None],
)
def test_missing_or_paraphrased_quote_uses_verbatim_relevant_evidence(
    evidence_quote: str | None,
):
    payload = _payload(
        corrected_claim="The policy requires access controls for confidential information.",
        evidence_quote=evidence_quote or "",
    )
    if evidence_quote is None:
        payload.pop("evidence_support")
    output = parse_repair_response(json.dumps(payload), ORIGINAL_CLAIM)

    supporting = validate_supporting_evidence(output, _evidence())

    assert len(supporting) == 1
    assert supporting[0].evidence_quote == EVIDENCE_TEXT


def test_candidate_with_new_unsupported_number_is_rejected():
    with pytest.raises(RepairResponseError, match="introduces a numeric fact") as error:
        validate_candidate_facts(
            "The policy requires access controls for 2030 accounts.",
            ORIGINAL_CLAIM,
            _evidence(),
        )

    assert error.value.stage == "candidate_validation"


@pytest.mark.parametrize(
    ("original", "candidate", "expected"),
    [
        ("A precise claim.", "a precise claim!", True),
        (
            "An ISMS preserves confidentiality, integrity and availability "
            "through a risk-management process.",
            "An ISMS preserves confidentiality, integrity and availability "
            "through its risk-management process.",
            True,
        ),
        (
            "An ISMS preserves confidentiality, integrity and availability "
            "through a risk-management process.",
            "An ISMS helps organizations manage information security risks.",
            False,
        ),
    ],
)
def test_detects_unchanged_or_near_identical_repairs(
    original: str,
    candidate: str,
    expected: bool,
):
    assert is_unchanged_or_near_identical(original, candidate) is expected


def test_detects_repetition_of_any_previous_candidate():
    assert is_unchanged_or_near_identical(
        "Original claim about the policy.",
        "The policy protects confidential information.",
        previous_candidates=[
            "The policy protects confidential information!",
            "An unrelated earlier candidate.",
        ],
    )
