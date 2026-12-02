"""Tests for parsing and validating model-generated repair responses."""

from __future__ import annotations

import json

import pytest

from app.core.errors import RepairResponseError
from app.schemas.repair import RepairEvidence
from app.services.repair_prompt import (
    is_unchanged_or_near_identical,
    parse_repair_response,
    validate_supporting_evidence,
)

ORIGINAL_CLAIM = "The policy protects confidential information."
EVIDENCE_TEXT = "The policy requires access controls for confidential information."
EVIDENCE_QUOTE = "requires access controls for confidential information"


def _payload(
    *,
    repaired_claim: object = 'The policy requires access controls.\nIt says, "confidential information".',
    evidence_quote: str = EVIDENCE_QUOTE,
) -> dict[str, object]:
    return {
        "status": "REPAIRED",
        "original_claim": ORIGINAL_CLAIM,
        "repaired_claim": repaired_claim,
        "reason": "Narrowed the claim to the passage.",
        "supporting_evidence": [
            {
                "source": "policy.pdf",
                "page": 4,
                "evidence_quote": evidence_quote,
            }
        ],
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

    assert output.repaired_claim == (
        'The policy requires access controls.\nIt says, "confidential information".'
    )


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("missing_reason", "reason"),
        ("incorrect_type", "repaired_claim"),
        ("empty_claim", "non-empty"),
    ],
    ids=["missing-required-field", "incorrect-field-type", "empty-claim"],
)
def test_invalid_repair_schema_is_rejected(mode, message):
    payload = _payload()
    if mode == "missing_reason":
        payload.pop("reason")
    elif mode == "incorrect_type":
        payload["repaired_claim"] = 12
    else:
        payload["repaired_claim"] = ""

    with pytest.raises(RepairResponseError, match=message) as error:
        parse_repair_response(json.dumps(payload), ORIGINAL_CLAIM)

    assert error.value.stage == "schema_validation"


def test_invalid_evidence_quote_is_rejected_before_verification():
    output = parse_repair_response(
        json.dumps(
            _payload(evidence_quote="This sentence is not in the evidence.")
        ),
        ORIGINAL_CLAIM,
    )

    with pytest.raises(RepairResponseError, match="Evidence validation failed") as error:
        validate_supporting_evidence(output, _evidence())

    assert error.value.stage == "evidence_validation"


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
