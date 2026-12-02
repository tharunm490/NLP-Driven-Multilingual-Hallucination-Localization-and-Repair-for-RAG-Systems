"""Tests for evidence-grounded iterative hallucination repair."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Sequence

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_hallucination_repair_service
from app.core.config import Settings
from app.core.errors import GenerationRateLimitError, RepairError
from app.schemas.hallucination import (
    HallucinationCheckResponse,
    HallucinationClaimResult,
    HallucinationEvidenceResult,
    HallucinationSummary,
    HallucinationTimings,
)
from app.schemas.rag import RagQueryResponse, RagSource, RagVerificationInfo
from app.schemas.verification import (
    VerificationEvidenceInput,
    VerificationResult,
)
from app.services.generator import GenerationResult, Generator
from app.services.hallucination_repair_service import (
    HallucinationRepairService,
    build_hallucination_repair_service,
)
from app.services.hallucination_service import HallucinationCheckService
from app.services.rag_result_store import RagResultStore
from app.services.rag_verification_service import RagVerificationService
from tests.hallucination_support import (
    FakeHallucinationDetector,
    nli_result,
    rag_response,
    source,
)
from tests.verification_support import StubVerificationEngine

ANSWER = (
    "Acme Corporation was founded in 2015. "
    "Beta Corporation was founded in 2020."
)
ACME = "Acme Corporation was founded in 2015."
BETA = "Beta Corporation was founded in 2020."
ACME_EVIDENCE = source(
    "e1",
    "Acme Corporation was founded in 2015 in Paris. Related records also "
    "reference years 2021 and 2022.",
)
BETA_EVIDENCE = source(
    "e2",
    "Beta Corporation was founded in 2020 in Lyon. Related records also "
    "reference years 2021, 2022, and 2023.",
    page_number=8,
)
EVIDENCE = [ACME_EVIDENCE, BETA_EVIDENCE]


@dataclass
class ScriptedGenerator:
    responses: list[str]
    provider: str = "test"
    model: str = "test-repair-model"
    calls: list[list[object]] = field(default_factory=list)

    def generate(self, messages: Sequence[object]) -> GenerationResult:
        self.calls.append(list(messages))
        index = min(len(self.calls) - 1, len(self.responses) - 1)
        return GenerationResult(
            text=self.responses[index],
            provider=self.provider,
            model=self.model,
        )


@dataclass
class QueuedGenerator:
    outcomes: list[str | Exception]
    provider: str = "groq"
    model: str = "test-repair-model"
    calls: list[list[object]] = field(default_factory=list)

    def generate(self, messages: Sequence[object]) -> GenerationResult:
        self.calls.append(list(messages))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return GenerationResult(
            text=outcome,
            provider=self.provider,
            model=self.model,
        )


class CandidateNliEngine:
    enabled = True

    def __init__(
        self,
        supported_marker: str = "2021",
        contradicted_marker: str | None = None,
    ) -> None:
        self._supported_marker = supported_marker
        self._contradicted_marker = contradicted_marker
        self.calls: list[tuple[str, list[VerificationEvidenceInput]]] = []

    def verify(
        self,
        answer: str,
        evidence: Sequence[VerificationEvidenceInput],
        *,
        deadline: float | None = None,
        cancel_event: object | None = None,
    ) -> VerificationResult:
        self.calls.append((answer, list(evidence)))
        if self._contradicted_marker and self._contradicted_marker in answer:
            status = "contradicted"
        elif self._supported_marker in answer:
            status = "supported"
        else:
            status = "neutral"
        return nli_result(answer, [(answer, status, 0.9)])


def repair_json(
    status: str,
    original: str,
    *,
    repaired: str | None = None,
    quote: str | None = None,
) -> str:
    has_candidate = status in {"REPAIRED", "QUALIFIED"}
    payload: dict[str, object] = {
        "corrected_claim": repaired if has_candidate else None,
        "correction_summary": (
            "test correction" if has_candidate else "No supported correction."
        ),
        "changed_aspects": (
            ["Corrected unsupported detail"] if has_candidate else []
        ),
        "evidence_support": "",
        "status": (
            "candidate_generated" if has_candidate else "no_valid_candidate"
        ),
    }
    if quote is not None:
        payload["evidence_support"] = quote
    return json.dumps(payload)


def original_result(
    answer: str = ANSWER,
    sources: Sequence[RagSource] = EVIDENCE,
    *,
    result_id: str = "result-1",
) -> RagQueryResponse:
    statuses = [(ACME, "supported", 0.9), (BETA, "contradicted", 0.9)]
    return rag_response(
        answer,
        sources,
        verification=nli_result(answer, statuses),
        result_id=result_id,
    )


def build_repair_service(
    settings: Settings,
    *,
    result: RagQueryResponse,
    detector: FakeHallucinationDetector,
    generator: Generator,
    nli_engine: CandidateNliEngine | None = None,
    check_service: HallucinationCheckService | None = None,
) -> tuple[object, FakeHallucinationDetector]:
    check = check_service or HallucinationCheckService(settings, detector)
    engine = nli_engine or CandidateNliEngine()
    service = build_hallucination_repair_service(
        settings=settings,
        verification_engine=engine,
        rag_verification_service=RagVerificationService(
            settings=settings,
            verification_engine=engine,
        ),
        hallucination_service=check,
        detector=detector,
        generator=generator,
    )
    return service, detector


def test_repair_preparation_does_not_run_missing_nli_or_change_ask_result(
    settings: Settings,
):
    result = rag_response(
        ACME, [ACME_EVIDENCE], result_id="result-pending-nli"
    ).model_copy(
        update={
            "verification": RagVerificationInfo(status="pending"),
            "answer_status": "verification_pending",
        }
    )
    original_snapshot = result.model_dump()
    nli_engine = CandidateNliEngine(supported_marker="2015")
    service, _ = build_repair_service(
        settings,
        result=result,
        detector=FakeHallucinationDetector(default=0.9),
        generator=ScriptedGenerator([]),
        nli_engine=nli_engine,
    )

    source_response = service.get_source(result)

    assert nli_engine.calls == []
    assert source_response.overview.supported == 1
    assert source_response.overview.selected_for_repair == 0
    assert source_response.original.verification.status == "pending"
    assert result.model_dump() == original_snapshot


def test_repair_retries_until_guard_supports_the_candidate(
    settings: Settings,
):
    detector = FakeHallucinationDetector(
        default=0.9,
        by_claim={
            "founded in 2021": 0.9,
            "founded in 2022": 0.1,
            BETA: 0.1,
        },
    )
    generator = ScriptedGenerator(
        [
            repair_json(
                "REPAIRED",
                BETA,
                repaired="Beta Corporation was founded in 2022.",
                quote=BETA_EVIDENCE.text,
            ),
            repair_json(
                "REPAIRED",
                BETA,
                repaired="Beta Corporation was founded in 2021.",
                quote=BETA_EVIDENCE.text,
            ),
        ]
    )
    nli_engine = CandidateNliEngine(supported_marker="2021")
    service, _ = build_repair_service(
        settings,
        result=original_result(),
        detector=detector,
        generator=generator,
        nli_engine=nli_engine,
    )

    repair = service.run(original_result())

    assert repair.status == "FULLY_VERIFIED"
    assert repair.max_attempts == 2
    beta_claim = next(claim for claim in repair.claims if claim.original_claim == BETA)
    assert beta_claim.status == "VERIFIED"
    assert [attempt.status for attempt in beta_claim.attempts] == [
        "RETRY_REQUIRED",
        "VERIFIED",
    ]
    assert beta_claim.attempts[0].verification is not None
    assert beta_claim.attempts[0].verification.nli_status is None
    assert beta_claim.attempts[1].verification is not None
    assert beta_claim.attempts[1].verification.accepted_by_guard is True
    assert nli_engine.calls == []
    expected_evidence = [
        evidence.text for evidence in beta_claim.selected_evidence
    ]
    assert all(
        [evidence.text for evidence in supplied] == expected_evidence
        for _, supplied in nli_engine.calls
    )
    assert detector.calls[-2:] == [
        [
            (text, "Beta Corporation was founded in 2022.")
            for text in expected_evidence
        ],
        [
            (text, "Beta Corporation was founded in 2021.")
            for text in expected_evidence
        ],
    ]
    assert len(generator.calls) == 2
    assert BETA in generator.calls[0][1].content
    assert ACME not in generator.calls[0][1].content
    assert "PREVIOUS ATTEMPT" in generator.calls[1][1].content
    assert repair.final_answer == (
        "Acme Corporation was founded in 2015. "
        "Beta Corporation was founded in 2021."
    )
    assert [item.verdict for item in repair.final_claims] == [
        "verified",
        "verified",
    ]
    assert repair.omissions == []


def test_near_identical_candidate_is_rejected_and_prompt_targets_unsupported_part(
    settings: Settings,
):
    near_duplicate = BETA
    corrected = "Beta Corporation was founded in 2021."
    detector = FakeHallucinationDetector(
        default=0.9,
        by_claim={
            BETA: 0.1,
            corrected: 0.9,
        },
    )
    generator = ScriptedGenerator(
        [
            repair_json(
                "REPAIRED",
                BETA,
                repaired=near_duplicate,
                quote=BETA_EVIDENCE.text,
            ),
            repair_json(
                "REPAIRED",
                BETA,
                repaired=corrected,
                quote=BETA_EVIDENCE.text,
            ),
        ]
    )
    nli_engine = CandidateNliEngine(supported_marker="2021")
    service, _ = build_repair_service(
        settings,
        result=original_result(),
        detector=detector,
        generator=generator,
        nli_engine=nli_engine,
    )

    repair = service.run(original_result(), max_attempts=2)

    beta_claim = next(claim for claim in repair.claims if claim.original_claim == BETA)
    assert [attempt.status for attempt in beta_claim.attempts] == [
        "RETRY_REQUIRED",
        "VERIFIED",
    ]
    assert "unchanged or near-identical" in beta_claim.attempts[0].failure_reason
    assert "RECONSIDER THE UNSUPPORTED PORTION" in generator.calls[1][1].content
    assert "do not merely paraphrase" in generator.calls[1][1].content.lower()
    assert "ALL PREVIOUS GENERATED CANDIDATES" in generator.calls[1][1].content
    assert near_duplicate in generator.calls[1][1].content
    assert beta_claim.attempts[1].repaired_claim == corrected


def test_duplicate_candidate_is_rejected_before_both_verifiers(
    settings: Settings,
):
    result = rag_response(
        ANSWER,
        EVIDENCE,
        verification=nli_result(
            ANSWER,
            [(ACME, "supported", 0.9), (BETA, "neutral", 0.9)],
        ),
    )
    detector = FakeHallucinationDetector(default=0.9, by_claim={BETA: 0.1})
    generator = ScriptedGenerator(
        [
            repair_json(
                "REPAIRED",
                BETA,
                repaired=BETA,
                quote=BETA_EVIDENCE.text,
            )
        ]
    )
    nli_engine = CandidateNliEngine(supported_marker="2020")
    service, _ = build_repair_service(
        settings,
        result=result,
        detector=detector,
        generator=generator,
        nli_engine=nli_engine,
    )

    repair = service.run(result, max_attempts=1)

    beta_claim = next(
        claim for claim in repair.claims if claim.original_claim == BETA
    )
    assert beta_claim.status == "UNRESOLVED"
    assert beta_claim.attempts[0].status == "RETRY_REQUIRED"
    assert beta_claim.attempts[0].verification is None
    assert "Candidate validation failed" in beta_claim.attempts[0].failure_reason
    assert nli_engine.calls == []
    assert len(detector.calls) == 1


def test_unsupported_new_candidate_fact_is_rejected_before_verification(
    settings: Settings,
):
    result = rag_response(
        ANSWER,
        EVIDENCE,
        verification=nli_result(
            ANSWER,
            [(ACME, "supported", 0.9), (BETA, "neutral", 0.9)],
        ),
    )
    detector = FakeHallucinationDetector(default=0.9, by_claim={BETA: 0.1})
    candidate = (
        "Beta Corporation employed 2050 people and was founded in 2020."
    )
    generator = ScriptedGenerator(
        [
            repair_json(
                "REPAIRED",
                BETA,
                repaired=candidate,
                quote=BETA_EVIDENCE.text,
            )
        ]
    )
    nli_engine = CandidateNliEngine(supported_marker="2050")
    service, _ = build_repair_service(
        settings,
        result=result,
        detector=detector,
        generator=generator,
        nli_engine=nli_engine,
    )

    repair = service.run(result, max_attempts=1)

    beta_claim = next(
        claim for claim in repair.claims if claim.original_claim == BETA
    )
    assert beta_claim.status == "UNRESOLVED"
    assert beta_claim.attempts[0].failure_stage == "candidate_validation"
    assert beta_claim.attempts[0].verification is None
    assert nli_engine.calls == []
    assert len(detector.calls) == 1
    assert nli_engine.calls == []


def test_nli_summary_confidence_matches_the_reported_verdict():
    mixed_result = nli_result(
        "The first claim. The second claim.",
        [
            ("The first claim.", "contradicted", 0.62),
            ("The second claim.", "supported", 0.96),
        ],
    )
    neutral_result = nli_result(
        "The first claim. The second claim.",
        [
            ("The first claim.", "supported", 0.96),
            ("The second claim.", "neutral", 0.41),
        ],
    )

    assert HallucinationRepairService._nli_result_summary(mixed_result)[:2] == (
        "contradicted",
        0.62,
    )
    assert HallucinationRepairService._nli_result_summary(neutral_result)[:2] == (
        "neutral",
        0.41,
    )


def test_repair_replaces_only_a_verified_claim_and_preserves_supported_claims(
    settings: Settings,
):
    detector = FakeHallucinationDetector(
        default=0.9,
        by_claim={"founded in 2021": 0.9, BETA: 0.1},
    )
    generator = ScriptedGenerator(
        [
            repair_json(
                "QUALIFIED",
                BETA,
                repaired="Beta Corporation was founded in 2021.",
                quote=BETA_EVIDENCE.text,
            )
        ]
    )
    service, _ = build_repair_service(
        settings,
        result=original_result(),
        detector=detector,
        generator=generator,
    )

    repair = service.run(original_result())

    assert repair.final_answer.startswith(ACME)
    assert BETA not in repair.final_answer
    assert "Beta Corporation was founded in 2021." in repair.final_answer
    assert repair.claims[0].claim_id != repair.claims[1].claim_id
    assert repair.claims[0].status == "ORIGINAL"
    assert repair.claims[0].included_in_final is True
    assert repair.claims[1].final_decision == "REPAIRED"
    assert repair.status == "FULLY_VERIFIED"


def test_repair_requests_one_claim_at_a_time_in_source_order(settings: Settings):
    answer = f"{ACME} {BETA}"
    result = rag_response(
        answer,
        EVIDENCE,
        verification=nli_result(
            answer,
            [(ACME, "contradicted", 0.9), (BETA, "contradicted", 0.9)],
        ),
    )
    generator = QueuedGenerator(
        [
            repair_json("REMOVED", ACME),
            repair_json("REMOVED", BETA),
        ]
    )
    service, _ = build_repair_service(
        settings,
        result=result,
        detector=FakeHallucinationDetector(default=0.1),
        generator=generator,
    )

    repair = service.run(result)

    assert len(generator.calls) == 2
    first_request = generator.calls[0][1].content
    second_request = generator.calls[1][1].content
    assert ACME in first_request
    assert BETA not in first_request
    assert BETA in second_request
    assert ACME not in second_request
    assert repair.iterations[0].submitted_claim_ids == [
        claim.claim_id for claim in repair.claims
    ]


def test_429_retries_respect_retry_after_without_consuming_repair_attempt(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
):
    result = original_result()
    beta_repair = "Beta Corporation was founded in 2021."
    generator = QueuedGenerator(
        [
            GenerationRateLimitError("rate limited", retry_after="8"),
            repair_json(
                "REPAIRED",
                BETA,
                repaired=beta_repair,
                quote=BETA_EVIDENCE.text,
            ),
        ]
    )
    delays: list[float] = []
    monkeypatch.setattr(
        "app.services.hallucination_repair_service.time.sleep",
        delays.append,
    )
    service, _ = build_repair_service(
        settings,
        result=result,
        detector=FakeHallucinationDetector(
            default=0.9,
            by_claim={BETA: 0.1, "founded in 2021": 0.9},
        ),
        generator=generator,
        nli_engine=CandidateNliEngine(supported_marker="2021"),
    )

    repair = service.run(result)

    beta_claim = next(claim for claim in repair.claims if claim.original_claim == BETA)
    assert len(generator.calls) == 2
    assert delays == [8.0]
    assert len(beta_claim.attempts) == 1
    assert beta_claim.attempts[0].attempt_number == 1
    assert beta_claim.attempts[0].api_retry_count == 1
    assert beta_claim.api_requests[0].status == "SUCCEEDED"
    assert beta_claim.api_requests[0].api_retry_count == 1
    assert beta_claim.api_requests[0].retry_delays_seconds == [8.0]


def test_exhausted_429_retries_record_api_error_without_verification_or_attempt(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
):
    result = original_result()
    generator = QueuedGenerator(
        [
            GenerationRateLimitError("rate limited", retry_after="0")
            for _ in range(4)
        ]
    )
    delays: list[float] = []
    monkeypatch.setattr(
        "app.services.hallucination_repair_service.time.sleep",
        delays.append,
    )
    detector = FakeHallucinationDetector(
        default=0.9,
        by_claim={BETA: 0.1},
    )
    nli_engine = CandidateNliEngine(supported_marker="2021")
    service, _ = build_repair_service(
        settings,
        result=result,
        detector=detector,
        generator=generator,
        nli_engine=nli_engine,
    )
    service.get_source(result)
    detector.calls.clear()
    nli_engine.calls.clear()

    repair = service.run(result)

    beta_claim = next(claim for claim in repair.claims if claim.original_claim == BETA)
    assert len(generator.calls) == 4
    assert delays == [5.0, 10.0, 20.0]
    assert beta_claim.attempts == []
    assert beta_claim.status == "REPAIR_ERROR"
    assert beta_claim.api_requests[0].status == "RATE_LIMITED"
    assert beta_claim.api_requests[0].api_retry_count == 3
    assert detector.calls == []
    assert nli_engine.calls == []


@pytest.mark.parametrize("max_attempts", [1, 2])
def test_malformed_model_json_is_a_processing_error_not_a_verification(
    settings: Settings, max_attempts: int
):
    result = original_result()
    generator = QueuedGenerator(["invalid json", "invalid json", "invalid json"])
    detector = FakeHallucinationDetector(
        default=0.9,
        by_claim={BETA: 0.1},
    )
    nli_engine = CandidateNliEngine(supported_marker="2021")
    service, _ = build_repair_service(
        settings,
        result=result,
        detector=detector,
        generator=generator,
        nli_engine=nli_engine,
    )
    service.get_source(result)
    detector.calls.clear()
    nli_engine.calls.clear()

    repair = service.run(result, max_attempts=max_attempts)

    beta_claim = next(claim for claim in repair.claims if claim.original_claim == BETA)
    assert repair.max_attempts == max_attempts
    assert len(beta_claim.attempts) == max_attempts
    assert all(attempt.error for attempt in beta_claim.attempts)
    assert all(attempt.failure_stage == "json_parse" for attempt in beta_claim.attempts)
    assert all(attempt.repaired_claim is None for attempt in beta_claim.attempts)
    assert all(attempt.verification is None for attempt in beta_claim.attempts)
    assert all(request.status == "SUCCEEDED" for request in beta_claim.api_requests)
    assert detector.calls == []
    assert nli_engine.calls == []


def test_invalid_evidence_quote_is_not_verified(settings: Settings):
    result = original_result()
    generator = QueuedGenerator(
        [
            repair_json(
                "REPAIRED",
                BETA,
                repaired="Oranges grow under the ocean.",
                quote="This quotation is not in the supplied evidence.",
            )
        ]
        * 3
    )
    detector = FakeHallucinationDetector(default=0.9, by_claim={BETA: 0.1})
    nli_engine = CandidateNliEngine(supported_marker="2021")
    service, _ = build_repair_service(
        settings,
        result=result,
        detector=detector,
        generator=generator,
        nli_engine=nli_engine,
    )
    service.get_source(result)
    detector.calls.clear()
    nli_engine.calls.clear()

    repair = service.run(result)

    beta_claim = next(claim for claim in repair.claims if claim.original_claim == BETA)
    assert all(attempt.failure_stage == "evidence_validation" for attempt in beta_claim.attempts)
    assert all(attempt.repaired_claim for attempt in beta_claim.attempts)
    assert all(attempt.status == "RETRY_REQUIRED" for attempt in beta_claim.attempts)
    assert all(attempt.decision is None for attempt in beta_claim.attempts)
    assert all(attempt.error is None for attempt in beta_claim.attempts)
    assert all(attempt.verification is None for attempt in beta_claim.attempts)
    assert detector.calls == []
    assert nli_engine.calls == []


def test_paraphrased_quote_uses_verbatim_relevant_evidence(settings: Settings):
    result = original_result()
    candidate = "Beta Corporation was established in Lyon."
    generator = ScriptedGenerator(
        [
            repair_json(
                "REPAIRED",
                BETA,
                repaired=candidate,
                quote="The evidence describes Beta's establishment in Lyon.",
            )
        ]
    )
    service, _ = build_repair_service(
        settings,
        result=result,
        detector=FakeHallucinationDetector(default=0.9, by_claim={BETA: 0.1}),
        generator=generator,
    )

    repair = service.run(result, max_attempts=1)

    beta_claim = next(claim for claim in repair.claims if claim.original_claim == BETA)
    attempt = beta_claim.attempts[0]
    assert attempt.status == "VERIFIED"
    assert attempt.repaired_claim == candidate
    assert attempt.supporting_evidence[0].evidence_quote == (
        "Beta Corporation was founded in 2020 in Lyon."
    )
    assert beta_claim.final_claim == candidate


def test_guard_supported_nli_neutral_claim_bypasses_repair_and_uses_demo_nli(
    settings: Settings,
):
    answer = "Acme Corporation was founded in 2015."
    result = rag_response(
        answer,
        [ACME_EVIDENCE],
        verification=nli_result(answer, [(answer, "neutral", 0.6)]),
        result_id="result-disagreement",
    )
    original_snapshot = result.model_dump()
    generator = ScriptedGenerator([])
    service, _ = build_repair_service(
        settings,
        result=result,
        detector=FakeHallucinationDetector(default=0.9),
        generator=generator,
        nli_engine=CandidateNliEngine(supported_marker="2021"),
    )

    repair = service.run(result)

    assert repair.status == "NO_REPAIR_NEEDED"
    assert result.model_dump() == original_snapshot
    assert repair.original_answer == answer
    assert repair.original_verification == result.verification
    assert repair.overview.nli_disagreements == 1
    assert repair.claims[0].original_nli_disagrees is True
    assert repair.claims[0].requires_repair is False
    assert repair.claims[0].original_overall_status == "supported_by_guard"
    assert repair.claims[0].original_nli_status == "neutral"
    assert repair.claims[0].attempts == []
    assert generator.calls == []
    assert repair.final_answer == answer


def test_guard_supported_claim_is_never_sent_to_groq(settings: Settings):
    result = rag_response(
        ACME,
        [ACME_EVIDENCE],
        verification=nli_result(ACME, [(ACME, "supported", 0.95)]),
        result_id="result-supported-by-both",
    )
    generator = ScriptedGenerator([])
    service, _ = build_repair_service(
        settings,
        result=result,
        detector=FakeHallucinationDetector(default=0.9),
        generator=generator,
    )

    repair = service.run(result)

    assert repair.claims[0].original_overall_status == "supported_by_guard"
    assert repair.claims[0].requires_repair is False
    assert repair.claims[0].attempts == []
    assert generator.calls == []
    assert repair.final_answer == ACME


@pytest.mark.parametrize(
    ("guard_verdict", "expected"),
    [
        ("supported", "supported_by_guard"),
        ("potentially_hallucinated", "unsupported"),
    ],
)
def test_overall_classification_uses_only_guard(guard_verdict, expected):
    assert HallucinationRepairService._overall_classification(
        guard_verdict
    ) == expected


def test_nli_only_supported_claim_is_selected_for_repair(
    settings: Settings,
):
    answer = "Acme Corporation was founded in 2015."
    result = rag_response(
        answer,
        [ACME_EVIDENCE],
        verification=nli_result(answer, [(answer, "supported", 0.951)]),
        result_id="result-nli-only",
    )
    repaired = "Acme Corporation was founded in 2021."
    generator = ScriptedGenerator(
        [
            repair_json(
                "REPAIRED",
                answer,
                repaired=repaired,
                quote=ACME_EVIDENCE.text,
            )
        ]
    )
    service, _ = build_repair_service(
        settings,
        result=result,
        detector=FakeHallucinationDetector(
            default=0.1,
            by_claim={
                answer: 0.1,
                repaired: 0.9,
            },
        ),
        generator=generator,
        nli_engine=CandidateNliEngine(supported_marker="2021"),
    )

    repair = service.run(result)

    assert repair.status == "FULLY_VERIFIED"
    assert repair.claims[0].requires_repair is True
    assert repair.claims[0].original_overall_status == "unsupported"
    assert repair.claims[0].attempts[0].verification.nli_status is None
    assert repair.claims[0].attempts[0].verification.accepted_by_guard is True
    assert repair.overview.successfully_repaired == 1
    assert len(generator.calls) == 1
    assert repair.final_answer == repaired


def test_guard_supported_original_bypasses_repair_despite_nli_contradiction(
    settings: Settings,
):
    answer = "Acme Corporation was founded in 2015."
    result = rag_response(
        answer,
        [ACME_EVIDENCE],
        verification=nli_result(answer, [(answer, "contradicted", 0.91)]),
        result_id="result-conflicting",
    )
    generator = ScriptedGenerator(
        [
            repair_json(
                "REPAIRED",
                answer,
                repaired="Acme Corporation was founded in 2022.",
                quote=ACME_EVIDENCE.text,
            ),
            repair_json(
                "REPAIRED",
                answer,
                repaired="Acme Corporation was founded in 2021.",
                quote=ACME_EVIDENCE.text,
            ),
        ]
    )
    service, _ = build_repair_service(
        settings,
        result=result,
        detector=FakeHallucinationDetector(default=0.9),
        generator=generator,
        nli_engine=CandidateNliEngine(supported_marker="2021"),
    )

    repair = service.run(result)

    claim = repair.claims[0]
    assert claim.original_overall_status == "supported_by_guard"
    assert claim.requires_repair is False
    assert claim.status == "ORIGINAL"
    assert claim.attempts == []
    assert generator.calls == []
    assert claim.final_overall_status == "supported_by_guard"
    assert repair.overview.supported == 1
    assert repair.overview.selected_for_repair == 0
    assert repair.overview.successfully_repaired == 0
    assert repair.overview.unresolved == 0
    assert repair.final_answer == answer


def test_repaired_candidate_without_both_supports_is_unresolved_after_two_attempts(
    settings: Settings,
):
    generator = ScriptedGenerator(
        [
            repair_json(
                "REPAIRED",
                BETA,
                repaired="Beta Corporation was founded in 2021.",
                quote=BETA_EVIDENCE.text,
            )
        ]
    )
    service, _ = build_repair_service(
        settings,
        result=original_result(),
        detector=FakeHallucinationDetector(
            default=0.9,
            by_claim={
                BETA: 0.1,
                "founded in 2021": 0.1,
            },
        ),
        generator=generator,
        nli_engine=CandidateNliEngine(supported_marker="2021"),
    )

    repair = service.run(original_result())

    beta_claim = next(claim for claim in repair.claims if claim.original_claim == BETA)
    assert beta_claim.status == "UNRESOLVED"
    assert beta_claim.attempts[0].verification.overall_status == "unsupported"
    assert beta_claim.attempts[0].verification.guard_verdict == "potentially_hallucinated"
    assert beta_claim.final_overall_status == "unsupported"
    assert [attempt.attempt_number for attempt in beta_claim.attempts] == [1, 2]
    assert beta_claim.attempts[0].verification is not None
    assert beta_claim.attempts[0].verification.nli_status is None
    assert beta_claim.attempts[1].verification is None
    assert "repeats a previous candidate" in beta_claim.attempts[1].failure_reason
    assert repair.overview.successfully_repaired == 0
    assert repair.overview.unresolved == 1
    assert "Beta Corporation was founded in 2021." not in repair.final_answer
    assert BETA not in repair.final_answer


def test_guard_supported_candidate_is_accepted_without_fresh_nli(
    settings: Settings,
):
    generator = ScriptedGenerator(
        [
            repair_json(
                "REPAIRED",
                BETA,
                repaired="Beta Corporation was founded in 2022.",
                quote=BETA_EVIDENCE.text,
            ),
            repair_json(
                "REPAIRED",
                BETA,
                repaired="Beta Corporation was founded in 2021.",
                quote=BETA_EVIDENCE.text,
            ),
        ]
    )
    service, _ = build_repair_service(
        settings,
        result=original_result(),
        detector=FakeHallucinationDetector(default=0.9, by_claim={BETA: 0.1}),
        generator=generator,
        nli_engine=CandidateNliEngine(
            supported_marker="2021",
            contradicted_marker="2022",
        ),
    )

    repair = service.run(original_result())

    beta_claim = next(claim for claim in repair.claims if claim.original_claim == BETA)
    assert [attempt.status for attempt in beta_claim.attempts] == ["VERIFIED"]
    assert beta_claim.attempts[0].verification.nli_status is None
    assert beta_claim.attempts[0].verification.guard_verdict == "supported"
    assert beta_claim.final_overall_status == "supported_by_guard"
    assert repair.overview.supported == 1
    assert repair.overview.selected_for_repair == 1
    assert repair.overview.successfully_repaired == 1


def test_removed_claim_is_excluded_from_the_final_answer(settings: Settings):
    answer = (
        "- Acme Corporation was founded in 2015.\n"
        "- Beta Corporation was founded in 2020.\n"
        "- Acme Corporation is based in Paris."
    )
    acme_two = "Acme Corporation is based in Paris."
    sources = [
        ACME_EVIDENCE,
        BETA_EVIDENCE,
        source("e3", "Acme Corporation is based in Paris."),
    ]
    result = rag_response(
        answer,
        sources,
        verification=nli_result(
            answer,
            [
                (ACME, "supported", 0.9),
                (BETA, "contradicted", 0.9),
                (acme_two, "supported", 0.9),
            ],
        ),
    )
    detector = FakeHallucinationDetector(default=0.9, by_claim={BETA: 0.1})
    generator = ScriptedGenerator(
        [repair_json("REMOVED", BETA)]
    )
    service, _ = build_repair_service(
        settings,
        result=result,
        detector=detector,
        generator=generator,
    )

    repair = service.run(result)

    assert repair.final_answer == (
        "- Acme Corporation was founded in 2015.\n"
        "- Acme Corporation is based in Paris."
    )
    beta_claim = next(claim for claim in repair.claims if claim.original_claim == BETA)
    assert beta_claim.status == "INSUFFICIENT_EVIDENCE"
    assert beta_claim.included_in_final is False
    assert BETA not in repair.final_answer
    assert len(repair.omissions) == 1
    assert repair.status == "PARTIALLY_VERIFIED"


def test_repair_without_evidence_keeps_the_claim_visible(settings: Settings):
    result = original_result()
    detector = FakeHallucinationDetector(default=0.9, by_claim={BETA: 0.1})
    check = HallucinationCheckResponse(
        check_id="check-1",
        result_id="result-1",
        question=result.question,
        model_name="test/hallucination-guard",
        support_threshold=0.5,
        review_margin=0.1,
        claims=[
            HallucinationClaimResult(
                claim_id="hc1",
                sentence_index=1,
                sentence=ACME,
                claim=ACME,
                claim_start=0,
                claim_end=len(ACME),
                verdict="supported",
                raw_model_label="SUPPORTED",
                support_probability=0.9,
                explanation="test",
                evidence=[hallu_evidence(ACME_EVIDENCE, 0.9)],
            ),
            HallucinationClaimResult(
                claim_id="hc2",
                sentence_index=2,
                sentence=BETA,
                claim=BETA,
                claim_start=ANSWER.index(BETA),
                claim_end=ANSWER.index(BETA) + len(BETA),
                verdict="potentially_hallucinated",
                raw_model_label="UNSUPPORTED",
                support_probability=0.1,
                explanation="test",
                evidence=[],
            ),
        ],
        summary=HallucinationSummary(
            claims_total=2,
            supported=1,
            potentially_hallucinated=1,
            nli_disagreements=0,
            evidence_total=1,
            pairs_evaluated=1,
        ),
        timings=HallucinationTimings(),
    )

    class StubCheckService:
        def check(self, result, *, deadline=None, cancel_event=None):
            return check

    StubCheckService.detector = detector

    generator = ScriptedGenerator([repair_json("REMOVED", BETA)])
    service = build_hallucination_repair_service(
        settings=settings,
        verification_engine=CandidateNliEngine(),
        rag_verification_service=RagVerificationService(
            settings=settings,
            verification_engine=StubVerificationEngine(result.verification.details),
        ),
        hallucination_service=StubCheckService(),
        detector=detector,
        generator=generator,
    )

    repair = service.run(result)

    beta_claim = next(claim for claim in repair.claims if claim.original_claim == BETA)
    assert beta_claim.status == "INSUFFICIENT_EVIDENCE"
    assert beta_claim.attempts == []
    assert generator.calls == []
    assert repair.final_answer == ACME
    assert BETA not in repair.final_answer
    assert beta_claim.included_in_final is False
    assert repair.status == "PARTIALLY_VERIFIED"
    assert len(repair.omissions) == 1


def test_unresolved_claim_is_excluded_after_two_attempts(settings: Settings):
    candidates = [
        "Beta Corporation was founded in 2022.",
        "Beta Corporation was founded in 2023.",
    ]
    generator = ScriptedGenerator(
        [
            repair_json(
                "REPAIRED", BETA, repaired=candidate, quote=BETA_EVIDENCE.text
            )
            for candidate in candidates
        ]
    )
    detector = FakeHallucinationDetector(
        default=0.9,
        by_claim={
            BETA: 0.1,
            "founded in 2022": 0.1,
            "founded in 2023": 0.1,
        },
    )
    service, _ = build_repair_service(
        settings,
        result=original_result(),
        detector=detector,
        generator=generator,
        nli_engine=CandidateNliEngine(supported_marker="2021"),
    )

    repair = service.run(original_result())

    beta_claim = next(claim for claim in repair.claims if claim.original_claim == BETA)
    assert beta_claim.status == "UNRESOLVED"
    assert repair.max_attempts == 2
    assert len(beta_claim.attempts) == 2
    assert all(
        attempt.verification is not None
        and attempt.verification.accepted_by_guard is False
        for attempt in beta_claim.attempts
    )
    assert beta_claim.included_in_final is False
    assert BETA not in repair.final_answer
    assert all(candidate not in repair.final_answer for candidate in candidates)
    assert repair.final_answer == ACME
    assert len(repair.omissions) == 1
    assert repair.status == "PARTIALLY_VERIFIED"


def test_repair_prompt_keeps_complete_long_evidence(settings: Settings):
    long_evidence = (
        "Beta Corporation was founded in 2020 in Lyon. "
        + ("Additional context remains in this paragraph. " * 180)
        + "The source conclusion is preserved at the end of the passage. "
        + "A separate record references the year 2021."
    )
    long_source = source("e99", long_evidence, page_number=12)
    result = rag_response(
        answer=BETA,
        sources=[long_source],
        verification=nli_result(BETA, [(BETA, "contradicted", 0.9)]),
        result_id="long-evidence-result",
    )
    detector = FakeHallucinationDetector(
        default=0.9,
        by_claim={"founded in 2021": 0.9, BETA: 0.1},
    )
    generator = ScriptedGenerator(
        [
            repair_json(
                "REPAIRED",
                BETA,
                repaired="Beta Corporation was founded in 2021.",
                quote="The source conclusion is preserved at the end of the passage.",
            )
        ]
    )
    service, _ = build_repair_service(
        settings,
        result=result,
        detector=detector,
        generator=generator,
    )

    repair = service.run(result)

    assert repair.status == "FULLY_VERIFIED"
    prompt = generator.calls[0][1].content
    assert long_evidence in prompt
    assert "truncated" not in "\n".join(repair.warnings).lower()


def test_repair_is_idempotent_and_reuses_the_cached_result(settings: Settings):
    detector = FakeHallucinationDetector(
        default=0.9,
        by_claim={"founded in 2021": 0.9, BETA: 0.1},
    )
    generator = ScriptedGenerator(
        [
            repair_json(
                "REPAIRED",
                BETA,
                repaired="Beta Corporation was founded in 2021.",
                quote=BETA_EVIDENCE.text,
            )
        ]
    )
    service, _ = build_repair_service(
        settings,
        result=original_result(),
        detector=detector,
        generator=generator,
    )

    first = service.run(original_result())
    second = service.run(original_result())

    assert first.repair_id == second.repair_id
    assert len(generator.calls) == 1


def test_repair_retries_malformed_json(settings: Settings):
    detector = FakeHallucinationDetector(
        default=0.9,
        by_claim={"founded in 2021": 0.9, BETA: 0.1},
    )
    generator = ScriptedGenerator(
        [
            "not json",
            repair_json(
                "REPAIRED",
                BETA,
                repaired="Beta Corporation was founded in 2021.",
                quote=BETA_EVIDENCE.text,
            ),
        ]
    )
    service, _ = build_repair_service(
        settings,
        result=original_result(),
        detector=detector,
        generator=generator,
    )

    repair = service.run(original_result())

    beta_claim = next(claim for claim in repair.claims if claim.original_claim == BETA)
    assert [attempt.status for attempt in beta_claim.attempts] == [
        "REPAIR_ERROR",
        "VERIFIED",
    ]
    assert repair.status == "FULLY_VERIFIED"


def test_repair_can_be_disabled(settings: Settings):
    disabled = settings.model_copy(update={"repair_enabled": False})
    detector = FakeHallucinationDetector(default=0.9)
    service, _ = build_repair_service(
        disabled,
        result=original_result(),
        detector=detector,
        generator=ScriptedGenerator([repair_json("REMOVED", BETA)]),
    )

    with pytest.raises(RepairError, match="disabled"):
        service.run(original_result())


def test_repair_api_builds_source_runs_and_returns_cached_result(
    api_client: TestClient,
    settings: Settings,
    rag_result_store: RagResultStore,
):
    detector = FakeHallucinationDetector(
        default=0.9,
        by_claim={"founded in 2021": 0.9, BETA: 0.1},
    )
    generator = ScriptedGenerator(
        [
            repair_json(
                "REPAIRED",
                BETA,
                repaired="Beta Corporation was founded in 2021.",
                quote=BETA_EVIDENCE.text,
            )
        ]
    )
    result = original_result()
    rag_result_store.put(result)
    service, _ = build_repair_service(
        settings,
        result=result,
        detector=detector,
        generator=generator,
    )
    api_client.app.dependency_overrides[get_hallucination_repair_service] = (
        lambda: service
    )

    source_response = api_client.get(f"/api/repair/source/{result.result_id}")
    assert source_response.status_code == 200, source_response.json()
    source_body = source_response.json()
    assert source_body["result_id"] == result.result_id
    assert source_body["repair"] is None
    assert source_body["overview"]["selected_for_repair"] == 1
    assert source_body["max_attempts"] == 2

    invalid_run = api_client.post(
        "/api/repair/run",
        json={"result_id": result.result_id, "max_attempts": 3},
    )
    assert invalid_run.status_code == 422
    run_response = api_client.post(
        "/api/repair/run",
        json={"result_id": result.result_id, "max_attempts": 1},
    )
    assert run_response.status_code == 200, run_response.json()
    repair = run_response.json()
    assert repair["max_attempts"] == 1
    assert repair["status"] == "FULLY_VERIFIED"
    assert repair["final_answer"].endswith(
        "Beta Corporation was founded in 2021."
    )

    second_run = api_client.post(
        "/api/repair/run",
        json={"result_id": result.result_id, "max_attempts": 2},
    )
    assert second_run.status_code == 200
    assert second_run.json()["repair_id"] == repair["repair_id"]
    assert second_run.json()["max_attempts"] == 1
    assert len(generator.calls) == 1

    refreshed_source = api_client.get(
        f"/api/repair/source/{result.result_id}"
    )
    assert refreshed_source.status_code == 200
    assert refreshed_source.json()["repair"]["max_attempts"] == 1

    cached = api_client.get(f"/api/repair/results/{result.result_id}")
    assert cached.status_code == 200
    assert cached.json()["repair_id"] == repair["repair_id"]


def test_repair_api_rejects_missing_result(api_client: TestClient):
    class UnusedService:
        pass

    api_client.app.dependency_overrides[get_hallucination_repair_service] = (
        lambda: UnusedService()
    )
    response = api_client.get("/api/repair/source/missing")
    assert response.status_code == 404
    assert "no longer available" in response.json()["detail"].lower()


def hallu_evidence(
    item: RagSource, probability: float
) -> HallucinationEvidenceResult:
    return HallucinationEvidenceResult(
        evidence_id=item.chunk_id,
        document_id=item.document_id,
        filename=item.filename,
        chunk_id=item.chunk_id,
        chunk_index=item.chunk_index,
        page_number=item.page_number,
        retrieval_score=item.retrieval_score,
        retrieval_similarity=item.similarity,
        support_probability=probability,
        raw_model_label="SUPPORTED" if probability >= 0.5 else "UNSUPPORTED",
    )
