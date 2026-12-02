"""RAG question-answering endpoint (Phase 3).

Pipeline: language detection -> conservative preprocessing -> query embedding
(same model as ingestion) -> ChromaDB top-K retrieval -> evidence policy ->
LLM answer grounded in the retrieved evidence. This endpoint does not verify
or localize hallucinations; that is a later phase.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3

from fastapi import APIRouter, Depends, Query

from app.api.deps import (
    get_document_registry,
    get_rag_result_store,
    get_rag_response_cache,
    get_rag_service,
    get_request_limiter,
)
from app.core.config import Settings, get_settings
from app.core.errors import RagResultNotFoundError
from app.schemas.rag import RagQueryRequest, RagQueryResponse
from app.services.document_registry import DocumentRegistry
from app.services.rag_response_cache import RagResponseCache
from app.services.rag_result_store import RagResultStore
from app.services.rag_service import RagService
from app.services.request_limiter import RequestLimiter

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post("/query", response_model=RagQueryResponse)
async def query(
    payload: RagQueryRequest,
    service: RagService = Depends(get_rag_service),
    limiter: RequestLimiter = Depends(get_request_limiter),
    result_store: RagResultStore = Depends(get_rag_result_store),
    response_cache: RagResponseCache = Depends(get_rag_response_cache),
    registry: DocumentRegistry = Depends(get_document_registry),
    settings: Settings = Depends(get_settings),
) -> RagQueryResponse:
    """Answer a question using retrieved document chunks as evidence.

    The answer and its sources are returned immediately. Claim-level NLI is
    intentionally not run here; use the stored result's verification endpoint.
    ``sources[].retrieval_score`` is a ChromaDB cosine distance (lower is more
    similar) and is not a probability or a factual-verification result.
    """

    def run() -> RagQueryResponse:
        cache_key = response_cache.make_key(
            question=payload.question,
            document_ids=payload.document_ids,
            documents=registry.list(),
            top_k=payload.top_k if payload.top_k is not None else settings.top_k,
            settings=settings,
        )
        try:
            cached = response_cache.get(cache_key)
        except sqlite3.Error:
            logger.exception(
                "Could not read the persistent Ask response cache; "
                "continuing with the normal query pipeline."
            )
            cached = None
        if cached is not None:
            stored_result = (
                result_store.get(cached.result_id)
                if cached.result_id
                else None
            )
            result = stored_result or result_store.put(cached)
            logger.info("Ask response cache hit.")
            return result_store.put(result.model_copy(update={"cache_hit": True}))

        with limiter.slot():
            response = service.answer(
                question=payload.question,
                top_k=payload.top_k,
                document_ids=payload.document_ids,
            )
        stored = result_store.put(response)
        if response_cache.is_cacheable(stored):
            try:
                response_cache.put(cache_key, stored)
            except sqlite3.Error:
                logger.exception(
                    "Could not persist the completed Ask response in the "
                    "cache; returning the original result."
                )
        return stored.model_copy(update={"cache_hit": False})

    loop = asyncio.get_running_loop()
    response = await loop.run_in_executor(None, run)
    return response


@router.delete("/cache", response_model=dict[str, int])
def clear_cache(
    preserve_result_id: str | None = Query(default=None, max_length=128),
    response_cache: RagResponseCache = Depends(get_rag_response_cache),
) -> dict[str, int]:
    """Clear reusable Ask responses while optionally preserving the current result."""
    return {
        "cleared_entries": response_cache.clear(
            preserve_result_id=preserve_result_id
        )
    }


@router.get("/results/{result_id}", response_model=RagQueryResponse)
def get_result(
    result_id: str,
    result_store: RagResultStore = Depends(get_rag_result_store),
    response_cache: RagResponseCache = Depends(get_rag_response_cache),
) -> RagQueryResponse:
    """Restore a completed Ask result without rerunning retrieval or generation."""
    result = result_store.get(result_id)
    if result is None:
        result = response_cache.get_result(result_id)
        if result is None:
            raise RagResultNotFoundError(
                "That Ask result is no longer available. Run the question again "
                "from Ask Documents."
            )
        result = result_store.put(result)
    return result
