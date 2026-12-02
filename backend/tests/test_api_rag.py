"""API tests for POST /api/rag/query."""

from __future__ import annotations

from typing import Sequence

from fastapi.testclient import TestClient

from app.api.deps import (
    get_rag_response_cache,
    get_rag_service,
    get_rag_verification_service,
)
from app.core.config import Settings
from app.core.errors import GenerationError
from tests.rag_support import FixedEvidenceAssessor

from app.services.generator import (
    ChatMessage,
    GenerationResult,
    MockGenerator,
    UnconfiguredGenerator,
)
from app.services.prompt_builder import PromptBuilder
from app.services.query_language_detection import QueryLanguageDetector
from app.services.rag_service import RagService
from app.services.rag_response_cache import RagResponseCache
from app.services.rag_result_store import RagResultStore
from app.services.rag_verification_service import RagVerificationService
from app.services.retrieval_service import RetrievalService
from tests.verification_support import StubVerificationEngine

DOCUMENT_TEXT = (
    "Acme Corporation is a technology company founded in 2015 in Paris, France."
)
QUESTION = "When was Acme Corporation founded?"


class FailingGenerator:
    provider = "stub"
    model = "stub"

    def generate(self, messages: Sequence[ChatMessage]) -> GenerationResult:
        raise GenerationError("simulated provider outage")


def upload(client: TestClient, text: str, name: str = "acme.txt") -> dict:
    response = client.post(
        "/api/documents/upload",
        files={"files": (name, text.encode("utf-8"), "text/plain")},
    )
    result = response.json()["results"][0]
    assert result["status"] == "completed", result
    return result


def test_rag_query_happy_path(api_client: TestClient):
    document = upload(api_client, DOCUMENT_TEXT)
    response = api_client.post("/api/rag/query", json={"question": QUESTION})
    assert response.status_code == 200
    body = response.json()

    assert body["question"] == QUESTION
    assert body["detected_language"] == "en"
    assert body["answer_mode"] == "verification_pending"
    assert body["answer_status"] == "verification_pending"
    assert body["evidence_state"] == "sufficient_evidence"
    assert body["verification"]["claim_level_verification"] is False
    assert body["verification"]["status"] == "pending"
    assert body["verification"]["details"] is None
    assert body["timings"]["verification_ms"] == 0.0
    assert body["answer"]
    assert body["sources"]
    source = body["sources"][0]
    assert source["document_id"] == document["document_id"]
    assert source["filename"] == "acme.txt"
    assert source["chunk_id"]
    assert "retrieval_score" in source
    assert "similarity" in source
    assert body["retrieval"]["returned_chunks"] == len(body["sources"])
    assert body["retrieval"]["sufficient_evidence"] is True
    assert body["generation"]["used_llm"] is True
    assert body["generation"]["provider"] == "mock"
    assert body["timings"]["total_ms"] >= 0
    assert body["result_id"]

    shared = api_client.get(f"/api/rag/results/{body['result_id']}")
    assert shared.status_code == 200
    assert shared.json()["answer"] == body["answer"]
    assert shared.json()["sources"] == body["sources"]
    assert shared.json()["question"] == QUESTION


def test_rag_query_uses_persistent_cache_for_same_question_and_scope(
    api_client: TestClient,
    mock_generator: MockGenerator,
    retrieval_service: RetrievalService,
    settings: Settings,
    monkeypatch,
):
    upload(api_client, DOCUMENT_TEXT)
    search_calls = 0
    original_search = retrieval_service.search

    def tracked_search(*args, **kwargs):
        nonlocal search_calls
        search_calls += 1
        return original_search(*args, **kwargs)

    monkeypatch.setattr(retrieval_service, "search", tracked_search)
    first = api_client.post("/api/rag/query", json={"question": QUESTION})
    assert first.status_code == 200
    first_body = first.json()
    initial_generation_calls = len(mock_generator.calls)

    restarted_cache = RagResponseCache(
        settings.resolved_registry_path,
        max_entries=settings.rag_result_cache_size,
        ttl_seconds=settings.rag_result_ttl_seconds,
    )
    api_client.app.dependency_overrides[get_rag_response_cache] = (
        lambda: restarted_cache
    )
    second = api_client.post(
        "/api/rag/query",
        json={"question": f"  {QUESTION.upper()}  "},
    )

    assert second.status_code == 200
    second_body = second.json()
    assert second_body["cache_hit"] is True
    assert second_body["answer"] == first_body["answer"]
    assert second_body["sources"] == first_body["sources"]
    assert second_body["generation"] == first_body["generation"]
    assert second_body["retrieval"] == first_body["retrieval"]
    assert second_body["assessment"] == first_body["assessment"]
    assert second_body["result_id"] == first_body["result_id"]
    assert search_calls == 1
    assert len(mock_generator.calls) == initial_generation_calls

    different_question = api_client.post(
        "/api/rag/query",
        json={"question": "What country is Acme Corporation in?"},
    )
    assert different_question.status_code == 200
    assert different_question.json()["cache_hit"] is False
    assert search_calls == 2
    assert len(mock_generator.calls) > initial_generation_calls


def test_rag_response_cache_separates_document_scopes_and_invalidates_changes(
    api_client: TestClient,
):
    first_document = upload(api_client, DOCUMENT_TEXT, "acme.txt")
    second_document = upload(
        api_client,
        "Beta Corporation was founded in 2020 in Lyon, France.",
        "beta.txt",
    )
    first = api_client.post(
        "/api/rag/query",
        json={"question": QUESTION, "document_ids": [first_document["document_id"]]},
    )
    same_scope = api_client.post(
        "/api/rag/query",
        json={"question": QUESTION, "document_ids": [first_document["document_id"]]},
    )
    other_scope = api_client.post(
        "/api/rag/query",
        json={"question": QUESTION, "document_ids": [second_document["document_id"]]},
    )

    assert first.status_code == same_scope.status_code == other_scope.status_code == 200
    assert first.json()["cache_hit"] is False
    assert same_scope.json()["cache_hit"] is True
    assert other_scope.json()["cache_hit"] is False

    initial_all_scope = api_client.post(
        "/api/rag/query",
        json={"question": QUESTION},
    )
    upload(api_client, "A new document changes the available document scope.", "new.txt")
    changed_all_scope = api_client.post("/api/rag/query", json={"question": QUESTION})

    assert initial_all_scope.status_code == 200
    assert changed_all_scope.status_code == 200
    assert initial_all_scope.json()["cache_hit"] is False
    assert changed_all_scope.json()["cache_hit"] is False


def test_clear_rag_response_cache_keeps_existing_result_available(
    api_client: TestClient,
    rag_result_store: RagResultStore,
    mock_generator: MockGenerator,
):
    upload(api_client, DOCUMENT_TEXT)
    first = api_client.post("/api/rag/query", json={"question": QUESTION})
    result_id = first.json()["result_id"]
    initial_generation_calls = len(mock_generator.calls)

    cleared = api_client.delete(
        "/api/rag/cache",
        params={"preserve_result_id": result_id},
    )
    rag_result_store.clear()
    repeated = api_client.post("/api/rag/query", json={"question": QUESTION})
    restored = api_client.get(f"/api/rag/results/{result_id}")

    assert cleared.status_code == 200
    assert cleared.json()["cleared_entries"] == 1
    assert repeated.status_code == 200
    assert repeated.json()["cache_hit"] is False
    assert repeated.json()["result_id"] != result_id
    assert len(mock_generator.calls) > initial_generation_calls
    assert restored.status_code == 200


def test_failed_rag_response_is_not_cached(
    api_client: TestClient,
    settings: Settings,
    retrieval_service: RetrievalService,
    query_language_detector: QueryLanguageDetector,
    mock_generator: MockGenerator,
):
    upload(api_client, DOCUMENT_TEXT)
    failing_service = RagService(
        settings=settings,
        retrieval_service=retrieval_service,
        generator=FailingGenerator(),
        language_detector=query_language_detector,
        prompt_builder=PromptBuilder(),
        evidence_assessor=FixedEvidenceAssessor(),
    )
    api_client.app.dependency_overrides[get_rag_service] = lambda: failing_service
    failed = api_client.post("/api/rag/query", json={"question": QUESTION})

    working_service = RagService(
        settings=settings,
        retrieval_service=retrieval_service,
        generator=mock_generator,
        language_detector=query_language_detector,
        prompt_builder=PromptBuilder(),
        evidence_assessor=FixedEvidenceAssessor(),
    )
    api_client.app.dependency_overrides[get_rag_service] = lambda: working_service
    retried = api_client.post("/api/rag/query", json={"question": QUESTION})

    assert failed.status_code == 502
    assert retried.status_code == 200
    assert retried.json()["cache_hit"] is False


def test_rag_query_never_runs_claim_verification(
    api_client: TestClient,
    settings: Settings,
):
    upload(api_client, DOCUMENT_TEXT)
    engine = StubVerificationEngine()
    api_client.app.dependency_overrides[get_rag_verification_service] = (
        lambda: RagVerificationService(
            settings=settings,
            verification_engine=engine,
        )
    )

    response = api_client.post("/api/rag/query", json={"question": QUESTION})

    assert response.status_code == 200
    assert response.json()["verification"]["status"] == "pending"
    assert engine.calls == []


def test_rag_shared_result_is_not_found_after_restart(api_client: TestClient):
    response = api_client.get("/api/rag/results/missing-result")
    assert response.status_code == 404
    assert "no longer available" in response.json()["detail"].lower()


def test_rag_empty_store_returns_insufficient_evidence(api_client: TestClient):
    response = api_client.post("/api/rag/query", json={"question": QUESTION})
    assert response.status_code == 200
    body = response.json()
    assert body["answer_mode"] == "insufficient_evidence"
    assert body["retrieval"]["sufficient_evidence"] is False
    assert body["sources"] == []
    assert body["generation"]["used_llm"] is False


def test_rag_rejects_blank_question(api_client: TestClient):
    assert api_client.post("/api/rag/query", json={"question": ""}).status_code == 422
    assert api_client.post("/api/rag/query", json={"question": "   "}).status_code == 422


def test_rag_rejects_top_k_out_of_range(api_client: TestClient):
    response = api_client.post("/api/rag/query", json={"question": "hi", "top_k": 999})
    assert response.status_code == 422


def test_rag_rejects_overlong_question(api_client: TestClient):
    response = api_client.post("/api/rag/query", json={"question": "a" * 500})
    assert response.status_code == 400
    assert "too long" in response.json()["detail"].lower()


def test_rag_returns_503_when_llm_unconfigured(
    api_client: TestClient,
    settings: Settings,
    retrieval_service: RetrievalService,
    query_language_detector: QueryLanguageDetector,
):
    upload(api_client, DOCUMENT_TEXT)
    service = RagService(
        settings=settings,
        retrieval_service=retrieval_service,
        generator=UnconfiguredGenerator("No LLM provider is configured."),
        language_detector=query_language_detector,
        prompt_builder=PromptBuilder(),
        evidence_assessor=FixedEvidenceAssessor(),
    )
    api_client.app.dependency_overrides[get_rag_service] = lambda: service

    response = api_client.post("/api/rag/query", json={"question": QUESTION})
    assert response.status_code == 503
    assert "LLM" in response.json()["detail"]


def test_rag_returns_502_on_provider_error(
    api_client: TestClient,
    settings: Settings,
    retrieval_service: RetrievalService,
    query_language_detector: QueryLanguageDetector,
):
    upload(api_client, DOCUMENT_TEXT)
    service = RagService(
        settings=settings,
        retrieval_service=retrieval_service,
        generator=FailingGenerator(),
        language_detector=query_language_detector,
        prompt_builder=PromptBuilder(),
        evidence_assessor=FixedEvidenceAssessor(),
    )
    api_client.app.dependency_overrides[get_rag_service] = lambda: service

    response = api_client.post("/api/rag/query", json={"question": QUESTION})
    assert response.status_code == 502
    assert "outage" in response.json()["detail"]


def test_rag_filters_by_document(
    api_client: TestClient,
    settings: Settings,
    retrieval_service: RetrievalService,
    query_language_detector: QueryLanguageDetector,
):
    first = upload(api_client, DOCUMENT_TEXT, "acme.txt")
    upload(api_client, "Completely unrelated document about gardening tools.", "garden.txt")
    service = RagService(
        settings=settings.model_copy(update={"rag_distance_filter_enabled": False}),
        retrieval_service=retrieval_service,
        generator=MockGenerator(),
        language_detector=query_language_detector,
        prompt_builder=PromptBuilder(),
        evidence_assessor=FixedEvidenceAssessor(),
    )
    api_client.app.dependency_overrides[get_rag_service] = lambda: service

    response = api_client.post(
        "/api/rag/query",
        json={"question": QUESTION, "document_ids": [first["document_id"]]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["sources"]
    assert all(source["document_id"] == first["document_id"] for source in body["sources"])
