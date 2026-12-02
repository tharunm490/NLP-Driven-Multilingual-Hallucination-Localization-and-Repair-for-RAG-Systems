"""Persistent cache for completed Ask Documents responses."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

from pydantic import ValidationError

from app.core.config import Settings
from app.schemas.rag import RagQueryResponse
from app.services.document_registry import DocumentRecord

logger = logging.getLogger(__name__)

_CACHE_VERSION = 1


class RagResponseCache:
    def __init__(
        self,
        path: Path,
        *,
        max_entries: int = 32,
        ttl_seconds: float = 3600.0,
        clock=time.time,
    ) -> None:
        self._path = path
        self._max_entries = max(1, max_entries)
        self._ttl_seconds = max(1.0, ttl_seconds)
        self._clock = clock
        self._write_lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._initialise()

    @staticmethod
    def make_key(
        *,
        question: str,
        document_ids: list[str] | None,
        documents: Sequence[DocumentRecord],
        top_k: int,
        settings: Settings,
    ) -> str:
        by_id = {record.document_id: record for record in documents}
        if document_ids is None:
            scope: dict[str, object] = {
                "kind": "all",
                "documents": [
                    _document_fingerprint(record)
                    for record in sorted(documents, key=lambda item: item.document_id)
                ],
            }
        else:
            requested_ids = sorted(set(document_ids))
            scope = {
                "kind": "selected",
                "documents": [
                    _document_fingerprint(by_id[document_id])
                    if document_id in by_id
                    else {"document_id": document_id, "missing": True}
                    for document_id in requested_ids
                ],
            }

        key_data = {
            "cache_version": _CACHE_VERSION,
            "question": _normalise_question(question),
            "scope": scope,
            "top_k": top_k,
            "provider": settings.llm_provider_normalised or settings.llm_provider,
            "model": settings.llm_model,
            "base_url": settings.llm_base_url,
            "temperature": settings.llm_temperature,
            "max_output_tokens": settings.llm_max_output_tokens,
            "embedding_model": settings.embedding_model_name,
            "language_settings": {
                "detection_enabled": settings.language_detection_enabled,
                "min_chars": settings.query_language_min_chars,
                "min_confidence": settings.query_language_min_confidence,
                "min_margin": settings.query_language_min_margin,
                "fallback_language": settings.query_language_fallback,
            },
            "verification_enabled": settings.verification_enabled,
            "rag_settings": {
                "max_question_length": settings.rag_max_question_length,
                "min_evidence_chunks": settings.rag_min_evidence_chunks,
                "distance_filter_enabled": settings.rag_distance_filter_enabled,
                "max_distance": settings.rag_max_distance,
                "generation_without_evidence": settings.rag_generation_without_evidence,
                "assessment_mode": settings.rag_evidence_assessment_mode,
                "assessment_fallback_enabled": (
                    settings.rag_evidence_assessment_fallback_enabled
                ),
                "assessment_max_chunks": settings.rag_assessment_max_chunks,
                "assessment_max_evidence_chars": (
                    settings.rag_assessment_max_evidence_chars
                ),
                "lexical_sufficient_coverage": (
                    settings.rag_lexical_sufficient_coverage
                ),
                "lexical_partial_coverage": (
                    settings.rag_lexical_partial_coverage
                ),
            },
        }
        encoded = json.dumps(
            key_data,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def is_cacheable(response: RagQueryResponse) -> bool:
        incomplete_finish_reasons = {"length", "max_tokens"}
        finish_reason = (response.generation.finish_reason or "").casefold()
        return (
            bool(response.answer.strip())
            and not response.diagnostics.errors
            and response.verification.status != "error"
            and finish_reason not in incomplete_finish_reasons
        )

    def get(self, cache_key: str) -> RagQueryResponse | None:
        now = self._clock()
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT response_json, expires_at
                FROM rag_response_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_at"]) <= now:
                connection.execute(
                    "DELETE FROM rag_response_cache WHERE cache_key = ?",
                    (cache_key,),
                )
                return None
            try:
                return RagQueryResponse.model_validate_json(row["response_json"])
            except (ValidationError, ValueError) as exc:
                logger.warning(
                    "Discarding invalid cached Ask response (%s).",
                    type(exc).__name__,
                )
                connection.execute(
                    "DELETE FROM rag_response_cache WHERE cache_key = ?",
                    (cache_key,),
                )
                return None

    def get_result(self, result_id: str) -> RagQueryResponse | None:
        now = self._clock()
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT response_json, expires_at
                FROM rag_response_results
                WHERE result_id = ?
                """,
                (result_id,),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_at"]) <= now:
                connection.execute(
                    "DELETE FROM rag_response_results WHERE result_id = ?",
                    (result_id,),
                )
                return None
            try:
                return RagQueryResponse.model_validate_json(row["response_json"])
            except (ValidationError, ValueError) as exc:
                logger.warning(
                    "Discarding invalid persistent Ask result (%s).",
                    type(exc).__name__,
                )
                connection.execute(
                    "DELETE FROM rag_response_results WHERE result_id = ?",
                    (result_id,),
                )
                return None

    def put(self, cache_key: str, response: RagQueryResponse) -> None:
        stored_response = response.model_copy(
            update={"cache_hit": False},
            deep=True,
        )
        response_json = stored_response.model_dump_json()
        now = self._clock()
        with self._write_lock, self._connect() as connection:
            if stored_response.result_id:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO rag_response_results (
                        result_id, stored_at, expires_at, response_json
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (
                        stored_response.result_id,
                        now,
                        now + self._ttl_seconds,
                        response_json,
                    ),
                )
            connection.execute(
                """
                INSERT OR REPLACE INTO rag_response_cache (
                    cache_key, stored_at, expires_at, response_json
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    cache_key,
                    now,
                    now + self._ttl_seconds,
                    response_json,
                ),
            )
            connection.execute(
                "DELETE FROM rag_response_cache WHERE expires_at <= ?",
                (now,),
            )
            excess = connection.execute(
                """
                SELECT cache_key
                FROM rag_response_cache
                ORDER BY stored_at DESC, cache_key
                LIMIT -1 OFFSET ?
                """,
                (self._max_entries,),
            ).fetchall()
            if excess:
                connection.executemany(
                    "DELETE FROM rag_response_cache WHERE cache_key = ?",
                    [(row["cache_key"],) for row in excess],
                )
            excess_results = connection.execute(
                """
                SELECT result_id
                FROM rag_response_results
                ORDER BY stored_at DESC, result_id
                LIMIT -1 OFFSET ?
                """,
                (self._max_entries,),
            ).fetchall()
            if excess_results:
                connection.executemany(
                    "DELETE FROM rag_response_results WHERE result_id = ?",
                    [(row["result_id"],) for row in excess_results],
                )

    def clear(self, *, preserve_result_id: str | None = None) -> int:
        with self._write_lock, self._connect() as connection:
            cursor = connection.execute("DELETE FROM rag_response_cache")
            if preserve_result_id is None:
                connection.execute("DELETE FROM rag_response_results")
            else:
                connection.execute(
                    "DELETE FROM rag_response_results WHERE result_id != ?",
                    (preserve_result_id,),
                )
            return cursor.rowcount

    def _initialise(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_response_cache (
                    cache_key TEXT PRIMARY KEY,
                    stored_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    response_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_rag_response_cache_expiry "
                "ON rag_response_cache (expires_at)"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_response_results (
                    result_id TEXT PRIMARY KEY,
                    stored_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    response_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_rag_response_results_expiry "
                "ON rag_response_results (expires_at)"
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self._path, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA busy_timeout=30000")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()


def _normalise_question(question: str) -> str:
    normalised = unicodedata.normalize("NFKC", question).casefold()
    return " ".join(normalised.split())


def _document_fingerprint(record: DocumentRecord) -> dict[str, object]:
    return {
        "document_id": record.document_id,
        "checksum": record.checksum,
        "status": record.status,
        "chunks_stored": record.chunks_stored,
        "filename": record.filename,
        "updated_at": record.updated_at,
    }
