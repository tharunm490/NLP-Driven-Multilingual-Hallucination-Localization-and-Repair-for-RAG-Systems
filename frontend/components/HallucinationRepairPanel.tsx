"use client";

import {
  ChevronDown,
  ChevronUp,
  Quote,
  RefreshCw,
  Sparkles,
  Wrench,
} from "lucide-react";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";

import {
  ApiError,
  RequestCancelledError,
  checkHallucinations,
  getRepairResult,
  getRepairSource,
  runRepair,
} from "@/lib/api";
import {
  claimVerificationStatusLabel,
  claimVerificationStatusTone,
  formatDateTime,
  formatNumber,
  hallucinationVerdictLabel,
  hallucinationVerdictTone,
  type Tone,
} from "@/lib/format";
import type {
  FinalAnswerClaim,
  HallucinationCheckResponse,
  RagQueryResponse,
  RepairApiRequest,
  RepairAttempt,
  RepairClaimResult,
  RepairClaimStatus,
  RepairDecision,
  RepairOverallClaimStatus,
  RepairOverallStatus,
  RepairOverview,
  RepairResult,
  RepairSourceResponse,
} from "@/lib/types";

import EmptyState from "./EmptyState";
import ProcessingStatus from "./ProcessingStatus";
import StatusBadge from "./StatusBadge";
import { HallucinationHighlightedAnswer } from "./HallucinationCheckPanel";
import { useWorkspace } from "./WorkspaceProvider";
import styles from "./HallucinationRepairPanel.module.css";

const REPAIR_STATUS_META: Record<
  RepairClaimStatus,
  { label: string; tone: Tone }
> = {
  ORIGINAL: { label: "No repair required", tone: "success" },
  REPAIRING: { label: "Repairing", tone: "info" },
  REPAIRED_PENDING_VERIFICATION: {
    label: "Verifying candidate",
    tone: "info",
  },
  VERIFIED: { label: "Successfully Repaired", tone: "success" },
  RETRY_REQUIRED: { label: "Retry required", tone: "warning" },
  UNRESOLVED: { label: "Unresolved", tone: "error" },
  REMOVED: { label: "Removed", tone: "neutral" },
  INSUFFICIENT_EVIDENCE: {
    label: "Insufficient evidence",
    tone: "warning",
  },
  REPAIR_ERROR: { label: "Processing failure", tone: "error" },
};

const DECISION_META: Record<RepairDecision, { label: string; tone: Tone }> = {
  REPAIRED: { label: "Repaired", tone: "success" },
  QUALIFIED: { label: "Qualified", tone: "info" },
  REMOVED: { label: "Removed", tone: "neutral" },
  INSUFFICIENT_EVIDENCE: {
    label: "Insufficient evidence",
    tone: "warning",
  },
};

const OVERALL_META: Record<
  RepairOverallStatus,
  { label: string; tone: Tone }
> = {
  FULLY_VERIFIED: { label: "All Claims Supported", tone: "success" },
  PARTIALLY_VERIFIED: { label: "Partially Supported", tone: "warning" },
  REPAIR_INCOMPLETE: { label: "Repair incomplete", tone: "error" },
  NO_REPAIR_NEEDED: { label: "No repair needed", tone: "info" },
};

const OVERALL_CLAIM_META: Record<
  RepairOverallClaimStatus,
  { label: string; tone: Tone }
> = {
  supported_by_both: { label: "Supported by Both", tone: "success" },
  supported_by_nli: { label: "Supported by NLI Only", tone: "success" },
  supported_by_guard: {
    label: "Supported by Hallucination Guard Only",
    tone: "success",
  },
  unsupported: { label: "Unsupported", tone: "error" },
  conflicting_signals: {
    label: "Conflicting Signals — Requires Review",
    tone: "warning",
  },
};

interface FinalSegment {
  text: string;
  claim?: FinalAnswerClaim;
}

export function buildFinalSegments(
  answer: string,
  claims: FinalAnswerClaim[],
): FinalSegment[] {
  const valid = claims
    .filter(
      (claim) =>
        Number.isInteger(claim.start) &&
        Number.isInteger(claim.end) &&
        claim.start >= 0 &&
        claim.end > claim.start &&
        claim.end <= answer.length,
    )
    .sort((left, right) => left.start - right.start);

  if (valid.length === 0) {
    return [{ text: answer }];
  }

  const segments: FinalSegment[] = [];
  let cursor = 0;
  for (const claim of valid) {
    if (claim.start < cursor) {
      continue;
    }
    if (claim.start > cursor) {
      segments.push({ text: answer.slice(cursor, claim.start) });
    }
    if (claim.verdict === "verified") {
      segments.push({ text: answer.slice(claim.start, claim.end), claim });
    }
    cursor = claim.end;
  }
  if (cursor < answer.length) {
    segments.push({ text: answer.slice(cursor) });
  }
  const first = segments.findIndex(
    (segment) => segment.claim || segment.text.trim().length > 0,
  );
  if (first === -1) {
    return [];
  }
  let last = segments.length - 1;
  while (last > first && !segments[last].claim && !segments[last].text.trim()) {
    last -= 1;
  }
  const visible = segments.slice(first, last + 1);
  if (!visible[0].claim) {
    visible[0] = { ...visible[0], text: visible[0].text.trimStart() };
  }
  if (!visible[visible.length - 1].claim) {
    const final = visible[visible.length - 1];
    visible[visible.length - 1] = {
      ...final,
      text: final.text.trimEnd(),
    };
  }
  return visible;
}

const FALLBACK_REPAIR_MAX_ATTEMPTS = 2;

function probability(value: number | null | undefined): string {
  return value == null ? "—" : `${(value * 100).toFixed(1)}%`;
}

function isMissingEndpoint(caught: unknown): boolean {
  return (
    caught instanceof ApiError &&
    caught.status === 404 &&
    caught.message.trim().toLowerCase() === "not found"
  );
}

function buildStoredOverview(
  result: RagQueryResponse,
  check: HallucinationCheckResponse,
): RepairOverview {
  const summary = result.verification?.details?.summary;
  const statuses = check.claims.map((claim) => {
    if (
      claim.nli_status === "contradicted" &&
      claim.verdict === "supported"
    ) {
      return "conflicting_signals";
    }
    if (claim.nli_status === "supported" && claim.verdict === "supported") {
      return "supported_by_both";
    }
    if (claim.nli_status === "supported") {
      return "supported_by_nli";
    }
    if (claim.verdict === "supported") {
      return "supported_by_guard";
    }
    return "unsupported";
  });
  const supportedByBoth = statuses.filter(
    (status) => status === "supported_by_both",
  ).length;
  const supportedByNliOnly = statuses.filter(
    (status) => status === "supported_by_nli",
  ).length;
  const supportedByGuardOnly = statuses.filter(
    (status) => status === "supported_by_guard",
  ).length;
  const unsupported = statuses.filter(
    (status) => status === "unsupported",
  ).length;
  const conflictingSignals = statuses.filter(
    (status) => status === "conflicting_signals",
  ).length;
  const supported =
    supportedByBoth + supportedByNliOnly + supportedByGuardOnly;
  return {
    claims_total: check.summary.claims_total,
    supported,
    potentially_hallucinated: unsupported + conflictingSignals,
    supported_by_both: supportedByBoth,
    supported_by_nli_only: supportedByNliOnly,
    supported_by_guard_only: supportedByGuardOnly,
    unsupported,
    conflicting_signals: conflictingSignals,
    successfully_repaired: 0,
    unresolved: 0,
    neutral: summary?.neutral ?? result.verification?.neutral ?? 0,
    nli_disagreements: statuses.filter(
      (status) =>
        status === "supported_by_nli" ||
        status === "supported_by_guard" ||
        status === "conflicting_signals",
    ).length,
    claims_unevaluable:
      summary?.claims_unevaluable ?? result.verification?.claims_unevaluable ?? 0,
    invalid_fragments_skipped: summary?.invalid_fragments_skipped ?? 0,
    evidence_total: check.summary.evidence_total,
  };
}

async function prepareRepairSource(
  result: RagQueryResponse,
  signal: AbortSignal,
): Promise<RepairSourceResponse> {
  const resultId = result.result_id;
  if (!resultId) {
    throw new ApiError("The Ask result has no identifier. Run the question again.");
  }

  try {
    return await getRepairSource(resultId, { signal });
  } catch (caught) {
    if (!isMissingEndpoint(caught)) {
      throw caught;
    }
  }

  const check = await checkHallucinations({ result_id: resultId }, { signal });
  let repair: RepairResult | null = null;
  try {
    repair = await getRepairResult(resultId, { signal });
  } catch (caught) {
    if (!(caught instanceof ApiError && caught.status === 404)) {
      throw caught;
    }
  }

  return {
    result_id: resultId,
    original: result,
    hallucination: check,
    overview: buildStoredOverview(result, check),
    repair,
    max_attempts: FALLBACK_REPAIR_MAX_ATTEMPTS,
  };
}

function formatSourceError(caught: unknown): string {
  if (!(caught instanceof ApiError)) {
    return "Could not prepare the repair source.";
  }
  if (caught.status === 404) {
    return isMissingEndpoint(caught)
      ? "The repair preparation endpoint is unavailable. Restart the backend so the repair routes are loaded."
      : caught.message;
  }
  if (caught.status === 422) {
    return `The repair preparation request was rejected: ${caught.message}`;
  }
  if (caught.status >= 500) {
    return `The backend could not prepare the repair source: ${caught.message}`;
  }
  return caught.message;
}

function formatRunError(caught: unknown): string {
  if (!(caught instanceof ApiError)) {
    return "Unexpected error while repairing the answer.";
  }
  if (caught.status === 422) {
    return `The repair request was rejected: ${caught.message}`;
  }
  if (caught.status >= 500) {
    return `The backend could not complete the repair: ${caught.message}`;
  }
  return caught.message;
}

function finalClaimClass(claim: FinalAnswerClaim): string {
  const tone =
    claim.verdict === "verified"
      ? "supported"
      : "potentially_hallucinated";
  if (claim.verdict === "insufficient_evidence") {
    return styles.insufficientEvidenceMark;
  }
  return `hallucination-mark hallucination-mark-${
    tone
  }`;
}

function RepairOverviewCard({
  overview,
  check,
}: {
  overview: RepairOverview;
  check: HallucinationCheckResponse;
}) {
  const excluded =
    overview.claims_unevaluable + overview.invalid_fragments_skipped;
  const stats = [
    ["Supported by Both", overview.supported_by_both],
    ["Supported by NLI Only", overview.supported_by_nli_only],
    ["Supported by Hallucination Guard Only", overview.supported_by_guard_only],
    ["Unsupported", overview.unsupported],
    ["Conflicting Signals", overview.conflicting_signals],
    ["Successfully Repaired", overview.successfully_repaired],
    ["Unresolved", overview.unresolved],
  ] as const;
  return (
    <section className="card">
      <div className="card-header">
        <div>
          <h2>Repair overview</h2>
          <p className="section-description">
            A claim bypasses repair only when both models support it. Every
            other claim is selected for repair; model results remain separate.
          </p>
        </div>
        <StatusBadge tone="info">
          {overview.claims_total} claim(s) inspected
        </StatusBadge>
      </div>

      <div className="stat-grid">
        {stats.map(([label, count]) => (
          <div key={label} className="stat-card">
            <span className="stat-label">{label}</span>
            <p className="stat-value">{count}</p>
          </div>
        ))}
      </div>

      <p className="note">
        NLI confidence and Hallucination Guard support probability are shown
        independently. The original Ask result and its stored verification are
        never modified.
      </p>
      <p className="muted">
        Guard model: {check.model_name} · {check.summary.pairs_evaluated}{" "}
        comparison(s) across {check.summary.evidence_total} evidence chunk(s)
        {" "}· {overview.neutral} NLI neutral · {excluded} excluded fragment(s)
      </p>
      {check.warnings.filter(
        (warning) =>
          !warning.endsWith(
            "heading or incomplete fragment(s) were excluded from Hallucination Guard verification.",
          ),
      ).length > 0 && (
        <div className="stack" style={{ marginTop: 12 }}>
          {check.warnings.filter(
            (warning) =>
              !warning.endsWith(
                "heading or incomplete fragment(s) were excluded from Hallucination Guard verification.",
              ),
          ).map((warning) => (
            <ProcessingStatus
              key={warning}
              status="warning"
              message={warning}
            />
          ))}
        </div>
      )}
    </section>
  );
}

function RepairResultView({ repair }: { repair: RepairResult }) {
  const meta = OVERALL_META[repair.status];
  const segments = buildFinalSegments(repair.final_answer, repair.final_claims);
  const claimsById = new Map(
    repair.claims.map((claim) => [claim.claim_id, claim]),
  );
  const successfullyRepaired = repair.claims.filter(
    (claim) => claim.requires_repair && claim.status === "VERIFIED",
  ).length;
  const supportedByBothNotSent = repair.claims.filter(
    (claim) =>
      !claim.requires_repair &&
      claim.original_overall_status === "supported_by_both",
  ).length;
  const claimsSentToGroq = repair.claims.filter(
    (claim) => claim.attempts.length > 0,
  ).length;
  const groqRepairAttempts = repair.claims.reduce(
    (total, claim) => total + claim.attempts.length,
    0,
  );
  const unresolved = repair.claims.filter(
    (claim) => claim.status === "UNRESOLVED",
  ).length;
  const excludedClaims = repair.claims.filter(
    (claim) => claim.requires_repair && !claim.included_in_final,
  );

  return (
    <section className="card">
      <div className="card-header">
        <div>
          <h2>Repaired Answer</h2>
          <p className="section-description">
            Contains unchanged claims supported by both models and corrected
            claims accepted only after both models support them.
          </p>
        </div>
        <StatusBadge tone={meta.tone}>{meta.label}</StatusBadge>
        <StatusBadge tone="neutral">
          Attempt limit: {repair.max_attempts}
        </StatusBadge>
      </div>

      <div className="answer">
        <p className={`answer-text ${styles.finalAnswerText}`}>
          {segments.length === 0 ? (
            <span className="muted">No text remains after repair.</span>
          ) : (
            segments.map((segment, index) =>
              segment.claim ? (
                <span
                  key={`${segment.claim.claim_id}-${index}`}
                  className={finalClaimClass(segment.claim)}
                >
                  {segment.text}
                </span>
              ) : (
                <span key={`gap-${index}`}>{segment.text}</span>
              ),
            )
          )}
        </p>
      </div>

      <div className={styles.legend}>
        <span className={styles.legendItem}>
          <StatusBadge tone="success">Supported</StatusBadge>
          <span className="muted">
            both NLI and Hallucination Guard support it
          </span>
        </span>
        <span className={styles.legendItem}>
          <StatusBadge tone="warning">Unresolved</StatusBadge>
          <span className="muted">
            did not meet the support rule within the attempt limit
          </span>
        </span>
        <span className={styles.legendItem}>
          <StatusBadge tone="warning">Insufficient evidence</StatusBadge>
          <span className="muted">
            could not be established from the evidence
          </span>
        </span>
      </div>

      <div className="stat-grid" style={{ marginTop: 16 }}>
        <div className="stat-card">
          <span className="stat-label">Total claims inspected</span>
          <p className="stat-value">{repair.claims.length}</p>
        </div>
        <div className="stat-card">
          <span className="stat-label">Supported by both (not sent)</span>
          <p className="stat-value">{supportedByBothNotSent}</p>
        </div>
        <div className="stat-card">
          <span className="stat-label">Claims sent to Groq</span>
          <p className="stat-value">{claimsSentToGroq}</p>
        </div>
        <div className="stat-card">
          <span className="stat-label">Successfully repaired</span>
          <p className="stat-value">{successfullyRepaired}</p>
        </div>
        <div className="stat-card">
          <span className="stat-label">Unresolved</span>
          <p className="stat-value">
            {unresolved}
          </p>
        </div>
        <div className="stat-card">
          <span className="stat-label">NLI disagreements</span>
          <p className="stat-value">{repair.overview.nli_disagreements}</p>
        </div>
        <div className="stat-card">
          <span className="stat-label">Actual Groq repair attempts</span>
          <p className="stat-value">{groqRepairAttempts}</p>
        </div>
      </div>
      {repair.claims.some(
        (claim) =>
          claim.status === "REMOVED" ||
          claim.status === "INSUFFICIENT_EVIDENCE" ||
          claim.status === "REPAIR_ERROR",
      ) && (
        <p className="note">
          Some claims were removed, lacked evidence, or encountered a
          processing failure; they are excluded from the repaired answer.
        </p>
      )}

      {(repair.iterations ?? []).length > 0 && (
        <div style={{ marginTop: 16 }}>
          <h3>Iteration history</h3>
          <div className="stack">
            {(repair.iterations ?? []).map((iteration) => (
              <div key={iteration.iteration_number} className="source">
                <div className="source-head">
                  <strong>Iteration {iteration.iteration_number}</strong>
                  <span className="muted">
                    {iteration.submitted_claim_ids.length} claim(s) submitted
                  </span>
                </div>
                <p className="muted">
                  Verified: {iteration.verified_claim_ids.length} · Queued for
                  next attempt: {iteration.remaining_claim_ids.length}
                </p>
                <div className="stack">
                  {iteration.submitted_claim_ids.map((claimId, index) => {
                    const claim = claimsById.get(claimId);
                    const attempt = claim?.attempts.find(
                      (item) =>
                        item.attempt_number === iteration.iteration_number,
                    );
                    const apiRequest = claim?.api_requests.find(
                      (item) =>
                        item.repair_attempt_number ===
                        iteration.iteration_number,
                    );
                    return (
                      <div
                        key={`${iteration.iteration_number}-${claimId}`}
                        className="source"
                      >
                        <div className="source-head">
                          <strong>
                            Iteration {iteration.iteration_number} – Request{" "}
                            {index + 1} of {iteration.submitted_claim_ids.length}{" "}
                            – Claim {claimId}
                          </strong>
                        </div>
                        {attempt && claim ? (
                          <ol className={styles.attemptList}>
                            <AttemptItem
                              key={`${iteration.iteration_number}-${claimId}`}
                              attempt={attempt}
                              apiRequest={apiRequest}
                              claimId={claimId}
                              provider={repair.model_provider}
                              finalClaimStatus={claim.status}
                              finalAttempt={
                                attempt.attempt_number ===
                                claim.attempts.length
                              }
                            />
                          </ol>
                        ) : apiRequest ? (
                          <ol className={styles.attemptList}>
                            <ApiRequestItem
                              request={apiRequest}
                              provider={repair.model_provider}
                            />
                          </ol>
                        ) : (
                          <p className={styles.emptyBlock}>
                            No attempt-level response was stored for this
                            iteration.
                          </p>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {repair.status === "NO_REPAIR_NEEDED" && (
        <p className="note">
          Both models supported every extracted claim, so the final answer
          keeps the original text.
        </p>
      )}
      {repair.status === "REPAIR_INCOMPLETE" && (
        <ProcessingStatus
          status="error"
          message="At least one claim encountered a non-recoverable repair error."
          detail="The affected claim is not presented as a verified fact."
        />
      )}

      {repair.omissions.length > 0 && (
        <div style={{ marginTop: 14 }}>
          <h3>Unresolved and excluded claims</h3>
          <ul className={styles.omissionList}>
            {repair.omissions.map((omission) => (
              <li key={omission.claim_id} className={styles.omission}>
                <strong>{omission.original_claim}</strong>
                <span className="muted">{omission.reason}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {excludedClaims.length > 0 && (
        <section className="card" style={{ marginTop: 16 }}>
          <div className="card-header">
            <div>
              <h2>Unresolved Claims</h2>
              <p className="section-description">
                These claims are not included in the repaired answer. Inspect
                their attempts and evidence in the repair history below.
              </p>
            </div>
            <StatusBadge tone="warning">
              {excludedClaims.length} excluded
            </StatusBadge>
          </div>
          <ul className={styles.omissionList}>
            {excludedClaims.map((claim) => {
              const status = REPAIR_STATUS_META[claim.status];
              const overall = OVERALL_CLAIM_META[
                claim.final_overall_status
              ];
              return (
                <li key={claim.claim_id} className={styles.omission}>
                  <strong>{claim.original_claim}</strong>
                  <span>
                    <StatusBadge tone={overall.tone}>
                      {overall.label}
                    </StatusBadge>{" "}
                    <StatusBadge tone={status.tone}>{status.label}</StatusBadge>
                  </span>
                </li>
              );
            })}
          </ul>
        </section>
      )}

      <section className="card" style={{ marginTop: 16 }}>
        <h2>Original Answer</h2>
        <details className="source-text">
          <summary>Show the unmodified Ask answer</summary>
          <p className="answer-text">{repair.original_answer}</p>
        </details>
      </section>

      {repair.warnings.length > 0 && (
        <div className="stack" style={{ marginTop: 12 }}>
          {repair.warnings.map((warning) => (
            <ProcessingStatus
              key={warning}
              status="warning"
              message={warning}
            />
          ))}
        </div>
      )}

      <div className={styles.resultMeta}>
        <span>Maximum repair attempts: 3</span>
        <span>
          {repair.model_provider ?? "unknown provider"} ·{" "}
          {repair.model_name ?? "unknown model"}
        </span>
        <span>{formatNumber(repair.timings.total_ms)} ms</span>
        <span>{formatDateTime(repair.created_at)}</span>
      </div>
    </section>
  );
}

function AttemptItem({
  attempt,
  apiRequest,
  claimId,
  provider,
  finalClaimStatus,
  finalAttempt,
}: {
  attempt: RepairAttempt;
  apiRequest: RepairApiRequest | undefined;
  claimId: string;
  provider: string | null;
  finalClaimStatus: RepairClaimStatus;
  finalAttempt: boolean;
}) {
  const status = REPAIR_STATUS_META[attempt.status];
  const decision =
    attempt.decision &&
    !["REPAIRED", "QUALIFIED"].includes(attempt.decision)
      ? DECISION_META[attempt.decision]
      : null;
  const verification = attempt.verification;
  const nliDisagrees = Boolean(
    verification?.nli_status != null &&
      verification.guard_verdict != null &&
      ((verification.nli_status === "supported" &&
        verification.guard_verdict !== "supported") ||
        (verification.nli_status !== "supported" &&
          verification.guard_verdict === "supported")),
  );

  return (
    <li className={styles.attempt}>
      <div className={styles.attemptHead}>
        <span className={styles.attemptTitle}>
          Attempt {attempt.attempt_number}
        </span>
        <StatusBadge tone={status.tone}>{status.label}</StatusBadge>
        {decision && (
          <StatusBadge tone={decision.tone}>{decision.label}</StatusBadge>
        )}
        <span className={styles.attemptMeta}>
          {formatNumber(attempt.duration_ms)} ms
        </span>
      </div>

      {apiRequest && (
        <ApiRequestSummary request={apiRequest} provider={provider} />
      )}
      {attempt.repaired_claim && (
        <div className={styles.generatedClaim}>
          <strong>Generated claim</strong>
          <blockquote>{attempt.repaired_claim}</blockquote>
        </div>
      )}
      {attempt.reason && (
        <p className="muted">
          <span className={styles.attemptLabel}>Model reason: </span>
          {attempt.reason}
        </p>
      )}
      {(attempt.response_format || attempt.finish_reason) && (
        <p className="muted">
          <span className={styles.attemptLabel}>Response: </span>
          {attempt.response_format ?? "format unavailable"}
          {attempt.finish_reason
            ? ` · finish reason: ${attempt.finish_reason}`
            : ""}
        </p>
      )}
      {attempt.failure_reason && (
        <p className="muted">
          <span className={styles.attemptLabel}>Verification: </span>
          {attempt.failure_reason}
        </p>
      )}
      {attempt.error && (
        <p className="muted">
          <span className={styles.attemptLabel}>
            {attempt.failure_stage
              ? `${attempt.failure_stage.replaceAll("_", " ")}: `
              : "Error: "}
          </span>
          {attempt.error}
        </p>
      )}

      {verification && (
        <dl className={`details-grid details-grid-2 ${styles.attemptVerification}`}>
          <div>
            <dt>NLI Verification</dt>
            <dd>
              {verification.nli_status ? (
                <>
                  <StatusBadge
                    tone={claimVerificationStatusTone(verification.nli_status)}
                  >
                    {claimVerificationStatusLabel(verification.nli_status)}
                  </StatusBadge>
                  {verification.nli_confidence != null
                    ? ` · Confidence ${probability(verification.nli_confidence)}`
                    : ""}
                </>
              ) : (
                <span className="muted">Unavailable</span>
              )}
            </dd>
          </div>
          <div>
            <dt>Hallucination Guard Verification</dt>
            <dd>
              {verification.guard_verdict ? (
                <>
                  <StatusBadge
                    tone={hallucinationVerdictTone(verification.guard_verdict)}
                  >
                    {hallucinationVerdictLabel(verification.guard_verdict)}
                  </StatusBadge>
                  {verification.guard_support_probability != null
                    ? ` · Confidence ${probability(
                        verification.guard_support_probability,
                      )}`
                    : ""}
                </>
              ) : (
                <span className="muted">Unavailable</span>
              )}
            </dd>
          </div>
          <div>
            <dt>Overall result</dt>
            <dd>
              <StatusBadge
                tone={OVERALL_CLAIM_META[verification.overall_status].tone}
              >
                {OVERALL_CLAIM_META[verification.overall_status].label}
              </StatusBadge>
              {nliDisagrees && (
                <span className={styles.subtle}>NLI Disagreement</span>
              )}
            </dd>
          </div>
        </dl>
      )}
      {!verification && !attempt.error && (
        <p className="muted">No verification result was stored for this attempt.</p>
      )}
      {finalAttempt && (
        <p className="muted">
          <span className={styles.attemptLabel}>Final decision: </span>
          {finalClaimStatus === "VERIFIED"
            ? "Successfully Repaired"
            : finalClaimStatus === "UNRESOLVED"
              ? "Unresolved"
              : REPAIR_STATUS_META[finalClaimStatus].label}
        </p>
      )}
      {!finalAttempt && attempt.status === "RETRY_REQUIRED" && (
        <p className="muted">
          Overall decision: Not accepted; sent for the next repair attempt.
        </p>
      )}
      {!finalAttempt && attempt.status === "REPAIR_ERROR" && (
        <p className="muted">
          Processing failed; the claim was sent for another repair attempt.
        </p>
      )}

      {attempt.supporting_evidence.length > 0 && (
        <ul className={styles.quoteList}>
          {attempt.supporting_evidence.map((reference, index) => (
            <li
              key={`${claimId}-${attempt.attempt_number}-quote-${index}`}
              className={styles.quote}
            >
              <cite>
                {reference.source}
                {reference.page != null ? `, page ${reference.page}` : ""}
              </cite>
              “{reference.evidence_quote}”
            </li>
          ))}
        </ul>
      )}
    </li>
  );
}

function ApiRequestSummary({
  request,
  provider,
}: {
  request: RepairApiRequest;
  provider: string | null;
}) {
  const providerName =
    provider?.toLowerCase() === "groq"
      ? "Groq"
      : provider ?? "LLM provider";
  const statusLabel =
    request.status === "SUCCEEDED"
      ? "Succeeded"
      : request.status === "RATE_LIMITED"
        ? "Rate limited"
        : "Failed";

  return (
    <div className={styles.apiRequest}>
      <p>
        <span className={styles.attemptLabel}>API request: </span>
        {statusLabel} · {request.api_retry_count} API-level retry(s)
      </p>
      {request.retry_delays_seconds.map((delay, index) => (
        <p key={`${request.repair_attempt_number}-retry-${index}`}>
          Rate limited by {providerName}. Retrying in{" "}
          {Number.isInteger(delay) ? delay : delay.toFixed(1)} seconds...
        </p>
      ))}
      {request.error && (
        <p>
          <span className={styles.attemptLabel}>API error: </span>
          {request.error}
        </p>
      )}
    </div>
  );
}

function ApiRequestItem({
  request,
  provider,
}: {
  request: RepairApiRequest;
  provider: string | null;
}) {
  return (
    <li className={styles.attempt}>
      <div className={styles.attemptHead}>
        <span className={styles.attemptTitle}>
          Request for repair attempt {request.repair_attempt_number}
        </span>
        <StatusBadge
          tone={
            request.status === "SUCCEEDED"
              ? "success"
              : request.status === "RATE_LIMITED"
                ? "warning"
                : "error"
          }
        >
          API {request.status === "SUCCEEDED" ? "Succeeded" : request.status}
        </StatusBadge>
      </div>
      <ApiRequestSummary request={request} provider={provider} />
    </li>
  );
}

function ClaimRow({
  claim,
  expanded,
  onToggle,
  provider,
}: {
  claim: RepairClaimResult;
  expanded: boolean;
  onToggle: () => void;
  provider: string | null;
}) {
  const status = REPAIR_STATUS_META[claim.status];
  const decision =
    claim.final_decision &&
    !["REPAIRED", "QUALIFIED"].includes(claim.final_decision)
    ? DECISION_META[claim.final_decision]
    : null;
  const overall = OVERALL_CLAIM_META[claim.original_overall_status];

  return (
    <>
      <tr>
        <td>
          <span className={styles.claimCell}>
            <span>{claim.original_claim}</span>
            {claim.original_context && (
              <span className={styles.subtle}>{claim.original_context}</span>
            )}
          </span>
        </td>
        <td>
          {claim.original_nli_status ? (
            <>
              <StatusBadge
                tone={claimVerificationStatusTone(claim.original_nli_status)}
              >
                {claimVerificationStatusLabel(claim.original_nli_status)}
              </StatusBadge>
              <div className={styles.subtle}>
                {probability(claim.original_nli_confidence)}
              </div>
            </>
          ) : (
            <span className="muted">Unavailable</span>
          )}
        </td>
        <td>
          <StatusBadge tone={hallucinationVerdictTone(claim.original_verdict)}>
            {hallucinationVerdictLabel(claim.original_verdict)}
          </StatusBadge>
          <div className={styles.subtle}>
            {probability(claim.original_support_probability)}
          </div>
        </td>
        <td>
          <StatusBadge tone={overall.tone}>{overall.label}</StatusBadge>
          {claim.original_nli_disagrees && (
            <div className={styles.subtle}>NLI Disagreement</div>
          )}
        </td>
        <td>
          <StatusBadge tone={status.tone}>{status.label}</StatusBadge>
          {decision && (
            <div className={styles.subtle}>{decision.label}</div>
          )}
        </td>
        <td>{claim.attempts.length}</td>
        <td className="table-actions-head">
          <button
            type="button"
            className="button button-secondary button-small"
            onClick={onToggle}
            aria-expanded={expanded}
          >
            {expanded ? (
              <ChevronUp size={14} aria-hidden="true" />
            ) : (
              <ChevronDown size={14} aria-hidden="true" />
            )}
            {expanded ? "Hide" : "Inspect"}
          </button>
        </td>
      </tr>
      {expanded && (
        <tr className="details-row">
          <td colSpan={7}>
            <p className="hallucination-expanded-claim">
              {claim.original_claim}
            </p>
            {claim.original_context && (
              <p className="muted">Section: {claim.original_context}</p>
            )}

            <dl className="details-grid details-grid-2">
              <div>
                <dt>Original NLI</dt>
                <dd>
                  {claim.original_nli_status ? (
                    <>
                      <StatusBadge
                        tone={claimVerificationStatusTone(
                          claim.original_nli_status,
                        )}
                      >
                        {claimVerificationStatusLabel(
                          claim.original_nli_status,
                        )}
                      </StatusBadge>
                      {claim.original_nli_confidence != null
                        ? ` · ${probability(claim.original_nli_confidence)}`
                        : ""}
                    </>
                  ) : (
                    <span className="muted">Unavailable</span>
                  )}
                </dd>
              </div>
              <div>
                <dt>Hallucination Guard model label</dt>
                <dd className="mono">{claim.original_raw_model_label}</dd>
              </div>
              <div>
                <dt>Original overall</dt>
                <dd>
                  <StatusBadge tone={overall.tone}>{overall.label}</StatusBadge>
                </dd>
              </div>
              <div>
                <dt>Repair selection</dt>
                <dd>
                  {claim.requires_repair
                    ? "Selected because at least one initial model did not return Supported."
                    : "Kept unchanged because both initial models returned Supported."}
                </dd>
              </div>
              <div>
                <dt>Final overall</dt>
                <dd>
                  <StatusBadge
                    tone={
                      OVERALL_CLAIM_META[claim.final_overall_status].tone
                    }
                  >
                    {OVERALL_CLAIM_META[claim.final_overall_status].label}
                  </StatusBadge>
                </dd>
              </div>
              <div>
                <dt>Final decision</dt>
                <dd>{decision?.label ?? "—"}</dd>
              </div>
              <div>
                <dt>Included in final answer</dt>
                <dd>{claim.included_in_final ? "Yes" : "No"}</dd>
              </div>
            </dl>

            {claim.final_claim && (
              <p style={{ marginTop: 12 }}>
                <span className={styles.attemptLabel}>Final claim: </span>
                {claim.final_claim}
              </p>
            )}

            <div style={{ marginTop: 14 }}>
              <h4>Claim-specific evidence</h4>
              {claim.selected_evidence.length === 0 ? (
                <p className={styles.emptyBlock}>
                  No claim-specific evidence was available.
                </p>
              ) : (
                <ol className="source-list">
                  {claim.selected_evidence.map((evidence) => (
                    <li key={evidence.evidence_id} className="source">
                      <div className="source-head">
                        <Quote size={13} aria-hidden="true" />
                        <span
                          className="result-file"
                          title={evidence.filename}
                        >
                          {evidence.filename}
                        </span>
                        {evidence.page_number != null && (
                          <span className="source-page">
                            page {evidence.page_number}
                          </span>
                        )}
                        <StatusBadge tone="neutral">
                          support{" "}
                          {probability(evidence.guard_support_probability)}
                        </StatusBadge>
                        <span className="muted mono">
                          {evidence.chunk_id}
                        </span>
                      </div>
                      <p className="result-meta">
                        retrieval score{" "}
                        {evidence.retrieval_score.toFixed(4)} · similarity{" "}
                        {evidence.retrieval_similarity.toFixed(4)}
                      </p>
                      <details className="source-text">
                        <summary>View evidence text</summary>
                        <p className="result-text">{evidence.text}</p>
                      </details>
                    </li>
                  ))}
                </ol>
              )}
            </div>

            <div style={{ marginTop: 14 }}>
              <h4>Attempt history</h4>
              {claim.attempts.length === 0 &&
              claim.api_requests.length === 0 ? (
                <p className={styles.emptyBlock}>
                  {claim.requires_repair
                    ? claim.selected_evidence.length === 0
                      ? "No Groq request was made because no claim-specific evidence was available."
                      : "No repair request was recorded for this claim."
                    : "No repair was attempted because both models supported this claim."}
                </p>
              ) : (
                <ol className={styles.attemptList}>
                  {claim.api_requests.map((request) => {
                    const attempt = claim.attempts.find(
                      (item) =>
                        item.attempt_number ===
                        request.repair_attempt_number,
                    );
                    return attempt ? (
                      <AttemptItem
                        key={`${claim.claim_id}-${attempt.attempt_number}`}
                        attempt={attempt}
                        apiRequest={request}
                        claimId={claim.claim_id}
                        provider={provider}
                        finalClaimStatus={claim.status}
                        finalAttempt={
                          attempt.attempt_number === claim.attempts.length
                        }
                      />
                    ) : (
                      <ApiRequestItem
                        key={`${claim.claim_id}-api-${request.repair_attempt_number}`}
                        request={request}
                        provider={provider}
                      />
                    );
                  })}
                  {claim.api_requests.length === 0 &&
                    claim.attempts.map((attempt, index) => (
                      <AttemptItem
                        key={`${claim.claim_id}-${attempt.attempt_number}`}
                        attempt={attempt}
                        apiRequest={undefined}
                        claimId={claim.claim_id}
                        provider={provider}
                        finalClaimStatus={claim.status}
                        finalAttempt={index === claim.attempts.length - 1}
                      />
                    ))}
                </ol>
              )}
            </div>
          </td>
        </tr>
      )}
    </>
  );
}

function ClaimTrail({ repair }: { repair: RepairResult }) {
  const [expandedClaimId, setExpandedClaimId] = useState<string | null>(null);

  return (
    <section className="card">
      <div className="card-header">
        <div>
          <h2>Claim-by-claim repair trail</h2>
          <p className="section-description">
            Inspect the evidence supplied to the repair model and every
            independently verified attempt.
          </p>
        </div>
        <StatusBadge tone="neutral">
          {repair.claims.length} claim(s)
        </StatusBadge>
      </div>

      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              <th>Original claim</th>
              <th>NLI</th>
              <th>Hallucination Guard</th>
              <th>Overall</th>
              <th>Repair result</th>
              <th>Attempts</th>
              <th className="table-actions-head">Details</th>
            </tr>
          </thead>
          <tbody>
            {repair.claims.map((claim) => (
              <ClaimRow
                key={claim.claim_id}
                claim={claim}
                provider={repair.model_provider}
                expanded={expandedClaimId === claim.claim_id}
                onToggle={() =>
                  setExpandedClaimId(
                    expandedClaimId === claim.claim_id
                      ? null
                      : claim.claim_id,
                  )
                }
              />
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export default function HallucinationRepairPanel() {
  const {
    latestRagResult,
    latestRagResultLoading,
    latestRagResultError,
    clearLatestRagResult,
  } = useWorkspace();
  const [source, setSource] = useState<Awaited<
    ReturnType<typeof getRepairSource>
  > | null>(null);
  const [repair, setRepair] = useState<RepairResult | null>(null);
  const [sourceLoading, setSourceLoading] = useState(false);
  const [sourceError, setSourceError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [maxAttempts, setMaxAttempts] = useState<1 | 2>(2);
  const [runError, setRunError] = useState<string | null>(null);
  const [reloadToken, setReloadToken] = useState(0);
  const sourceAbortRef = useRef<AbortController | null>(null);
  const runAbortRef = useRef<AbortController | null>(null);
  const runInFlightRef = useRef(false);

  const resultId = latestRagResult?.result_id ?? null;
  const hasAnswer = Boolean(latestRagResult?.generation.used_llm);
  const hasEvidence = (latestRagResult?.sources.length ?? 0) > 0;
  const canRepair = Boolean(resultId && hasAnswer && hasEvidence);

  useEffect(() => {
    sourceAbortRef.current?.abort();
    runAbortRef.current?.abort();
    sourceAbortRef.current = null;
    runAbortRef.current = null;
    runInFlightRef.current = false;
    setSource(null);
    setRepair(null);
    setSourceError(null);
    setRunError(null);
    setSourceLoading(false);
    setRunning(false);

    if (!resultId || !canRepair || !latestRagResult) {
      return;
    }

    const controller = new AbortController();
    sourceAbortRef.current = controller;
    setSourceLoading(true);

    void prepareRepairSource(latestRagResult, controller.signal)
      .then((response) => {
        if (sourceAbortRef.current !== controller) {
          return;
        }
        setSource(response);
        setRepair(response.repair);
        setMaxAttempts(response.repair?.max_attempts ?? 2);
      })
      .catch((caught: unknown) => {
        if (sourceAbortRef.current !== controller) {
          return;
        }
        if (caught instanceof RequestCancelledError) {
          return;
        }
        setSourceError(formatSourceError(caught));
      })
      .finally(() => {
        if (sourceAbortRef.current === controller) {
          sourceAbortRef.current = null;
          setSourceLoading(false);
        }
      });

    return () => {
      controller.abort();
      if (sourceAbortRef.current === controller) {
        sourceAbortRef.current = null;
      }
    };
  }, [canRepair, reloadToken, resultId]);

  useEffect(
    () => () => {
      sourceAbortRef.current?.abort();
      runAbortRef.current?.abort();
      sourceAbortRef.current = null;
      runAbortRef.current = null;
      runInFlightRef.current = false;
    },
    [],
  );

  async function handleRepair() {
    if (
      !resultId ||
      !source ||
      !canRepair ||
      repair ||
      running ||
      runInFlightRef.current
    ) {
      return;
    }
    runInFlightRef.current = true;
    const controller = new AbortController();
    runAbortRef.current = controller;
    setRunning(true);
    setRunError(null);
    try {
      const response = await runRepair(
        {
          result_id: resultId,
          max_attempts: maxAttempts,
        },
        { signal: controller.signal },
      );
      if (runAbortRef.current === controller) {
        setRepair(response);
        setMaxAttempts(response.max_attempts);
      }
    } catch (caught) {
      if (runAbortRef.current !== controller) {
        return;
      }
      if (caught instanceof RequestCancelledError) {
        setRunError("The repair request was cancelled.");
      } else {
        setRunError(formatRunError(caught));
      }
    } finally {
      if (runAbortRef.current === controller) {
        runAbortRef.current = null;
        runInFlightRef.current = false;
        setRunning(false);
      }
    }
  }

  function handleClear() {
    sourceAbortRef.current?.abort();
    runAbortRef.current?.abort();
    sourceAbortRef.current = null;
    runAbortRef.current = null;
    runInFlightRef.current = false;
    clearLatestRagResult();
  }

  if (latestRagResultLoading) {
    return (
      <section className="card">
        <ProcessingStatus
          status="loading"
          message="Restoring the latest Ask result..."
          detail="Only the opaque result identifier is kept in this browser."
        />
      </section>
    );
  }

  if (!latestRagResult) {
    return (
      <section className="card">
        {latestRagResultError && (
          <ProcessingStatus status="error" message={latestRagResultError} />
        )}
        <EmptyState
          icon={Sparkles}
          title="No Ask result to repair"
          description="Ask a question in Ask Documents first. Hallucination Repair reuses that exact answer, its verification, and its retrieved evidence without rerunning retrieval or answer generation."
          action={
            <Link className="button button-primary" href="/ask">
              Go to Ask Documents
            </Link>
          }
        />
      </section>
    );
  }

  const alreadyRepaired = repair !== null;
  const repairCandidateCount = source
    ? source.overview.claims_total - source.overview.supported_by_both
    : 0;
  const repairButtonLabel = running
    ? "Repairing claims..."
    : alreadyRepaired
      ? "Repair completed"
      : sourceLoading
        ? "Preparing..."
        : "Repair claims not supported by both";

  return (
    <div className="stack">
      <section className="card">
        <div className="card-header">
          <div>
            <h2>Repair source</h2>
            <p className="section-description">
              The repair layer reuses the latest Ask result and its retrieved
              evidence. It never reruns retrieval or the original generation.
            </p>
          </div>
          {repair ? (
            <StatusBadge tone={OVERALL_META[repair.status].tone}>
              {OVERALL_META[repair.status].label}
            </StatusBadge>
          ) : source ? (
            <StatusBadge
              tone={
                repairCandidateCount > 0
                  ? "error"
                  : "success"
              }
            >
              {repairCandidateCount} repair candidate(s)
            </StatusBadge>
          ) : (
            <StatusBadge tone="info">Preparing</StatusBadge>
          )}
        </div>

        <dl className="details-grid details-grid-2">
          <div>
            <dt>Question</dt>
            <dd>{latestRagResult.question}</dd>
          </div>
          <div>
            <dt>Answer model</dt>
            <dd>{latestRagResult.generation.model ?? "—"}</dd>
          </div>
          <div>
            <dt>Evidence chunks</dt>
            <dd>{latestRagResult.sources.length}</dd>
          </div>
          <div>
            <dt>Existing NLI</dt>
            <dd>
              {latestRagResult.verification?.status ?? "not_performed"} ·{" "}
              {latestRagResult.verification?.supported ?? 0} supported ·{" "}
              {latestRagResult.verification?.contradicted ?? 0} contradicted ·{" "}
              {latestRagResult.verification?.neutral ?? 0} neutral
            </dd>
          </div>
          <div>
            <dt>Ask result ID</dt>
            <dd className="mono">{resultId ?? "—"}</dd>
          </div>
        </dl>

        {!hasAnswer && (
          <ProcessingStatus
            status="warning"
            message="This result has no generated answer."
            detail="Ask Documents must return a generated answer before it can be repaired."
          />
        )}
        {!hasEvidence && (
          <ProcessingStatus
            status="warning"
            message="This result has no retrieved evidence."
            detail="There is no document evidence available to verify a correction."
          />
        )}

        <div className={styles.controls}>
          <label className={styles.attemptField}>
            Maximum repair attempts
            <select
              aria-label="Maximum repair attempts"
              value={maxAttempts}
              onChange={(event) => {
                const selected = Number(event.currentTarget.value);
                if (selected === 1 || selected === 2) {
                  setMaxAttempts(selected);
                }
              }}
              disabled={running || alreadyRepaired}
            >
              <option value={1}>1 attempt</option>
              <option value={2}>2 attempts</option>
            </select>
          </label>
          <div className={styles.controlsSpacer} />
          <button
            type="button"
            className="button button-primary"
            onClick={handleRepair}
            disabled={
              running ||
              sourceLoading ||
              !source ||
              !canRepair ||
              alreadyRepaired
            }
            aria-busy={running}
          >
            <Wrench size={15} aria-hidden="true" />
            {repairButtonLabel}
          </button>
          <button
            type="button"
            className="button"
            onClick={handleClear}
            disabled={running}
          >
            Clear shared result
          </button>
        </div>

        {sourceLoading && (
          <ProcessingStatus
            status="loading"
            message="Preparing repair source..."
            detail="Reusing the stored answer and evidence, then running the existing NLI and Hallucination Guard checks."
          />
        )}
        {sourceError && (
          <>
            <ProcessingStatus status="error" message={sourceError} />
            <div className="form-actions" style={{ marginTop: 10 }}>
              <button
                type="button"
                className="button button-secondary"
                onClick={() => setReloadToken((value) => value + 1)}
              >
                <RefreshCw size={14} aria-hidden="true" />
                Retry preparation
              </button>
            </div>
          </>
        )}
        {running && (
          <ProcessingStatus
            status="loading"
            message="Repairing claims not supported by both models..."
            detail={`Each candidate is regenerated from the supplied evidence and independently re-verified, up to ${maxAttempts} attempt(s).`}
          />
        )}
        {runError && <ProcessingStatus status="error" message={runError} />}
        {alreadyRepaired && (
          <p className="note">
            A repair result is already stored for this Ask result. It is reused
            when the page is refreshed; its {repair.max_attempts}-attempt limit
            is locked.
          </p>
        )}
        {!alreadyRepaired &&
          source &&
          repairCandidateCount === 0 && (
            <p className="note">
              Both models support every claim. Running repair confirms the
              answer without changing its text.
            </p>
          )}
      </section>

      {source && (
        <RepairOverviewCard
          overview={repair?.overview ?? source.overview}
          check={source.hallucination}
        />
      )}

      {source && (
        <HallucinationHighlightedAnswer
          key={source.hallucination.check_id}
          answer={source.original.answer}
          check={source.hallucination}
        />
      )}

      {repair && <RepairResultView key={repair.repair_id} repair={repair} />}
      {repair && <ClaimTrail repair={repair} />}
    </div>
  );
}
