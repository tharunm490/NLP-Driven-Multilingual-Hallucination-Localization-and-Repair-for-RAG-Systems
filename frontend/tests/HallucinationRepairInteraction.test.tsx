// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import HallucinationRepairPanel, {
  buildFinalSegments,
} from "../components/HallucinationRepairPanel";
import { useWorkspace } from "../components/WorkspaceProvider";
import { getRepairSource, runRepair } from "../lib/api";
import type {
  RagQueryResponse,
  RepairAttempt,
  RepairResult,
  RepairSourceResponse,
} from "../lib/types";

import { latestRagResult } from "./ragResultFixture";
import {
  repairResult,
  repairSource,
  repairSourceWithResult,
} from "./repairFixture";

vi.mock("../lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../lib/api")>();
  return {
    ...actual,
    getRepairSource: vi.fn(),
    runRepair: vi.fn(),
  };
});

vi.mock("../components/WorkspaceProvider", () => ({
  useWorkspace: vi.fn(),
}));

function workspaceState(result: RagQueryResponse | null) {
  return {
    health: null,
    healthLoading: false,
    healthError: null,
    refreshHealth: vi.fn(),
    documents: [],
    documentsLoading: false,
    documentsError: null,
    refreshDocuments: vi.fn(),
    latestRagResult: result,
    latestRagResultLoading: false,
    latestRagResultError: null,
    setLatestRagResult: vi.fn(),
    clearLatestRagResult: vi.fn(),
    refreshAll: vi.fn(),
    refreshing: false,
  };
}

const mockedGetRepairSource = vi.mocked(getRepairSource);
const mockedRunRepair = vi.mocked(runRepair);
const mockedWorkspace = vi.mocked(useWorkspace);

beforeEach(() => {
  vi.clearAllMocks();
  mockedWorkspace.mockReturnValue(workspaceState(latestRagResult));
});

afterEach(() => {
  cleanup();
});

test("does not render a non-verified final-answer claim", () => {
  const answer =
    "Acme was founded in 2016. [Potentially hallucinated] Acme was founded in 2015.";
  const segments = buildFinalSegments(answer, [
    {
      claim_id: "verified",
      text: "Acme was founded in 2016.",
      start: 0,
      end: "Acme was founded in 2016.".length,
      verdict: "verified",
    },
    {
      claim_id: "unresolved",
      text: "[Potentially hallucinated] Acme was founded in 2015.",
      start: "Acme was founded in 2016. ".length,
      end: answer.length,
      verdict: "unresolved",
    },
  ]);

  expect(segments.map((segment) => segment.text).join("")).toBe(
    "Acme was founded in 2016.",
  );
});

describe("HallucinationRepairPanel interaction", () => {
  test("shows an empty state when there is no Ask result", () => {
    mockedWorkspace.mockReturnValue(workspaceState(null));

    render(<HallucinationRepairPanel />);

    expect(screen.getByText("No Ask result to repair")).toBeTruthy();
    expect(mockedGetRepairSource).not.toHaveBeenCalled();
  });

  test("does not select a Guard-supported claim because its stored NLI is neutral", async () => {
    const sourceWithNeutralNli: RepairSourceResponse = {
      ...repairSource,
      hallucination: {
        ...repairSource.hallucination,
        claims: repairSource.hallucination.claims.map((claim) => ({
          ...claim,
          verdict: "supported",
          support_probability: 0.9,
          nli_status: "neutral",
          nli_confidence: 0.68,
          nli_disagrees: true,
        })),
        summary: {
          ...repairSource.hallucination.summary,
          supported: 1,
          potentially_hallucinated: 0,
          nli_disagreements: 1,
        },
      },
      overview: {
        ...repairSource.overview,
        supported: 1,
        selected_for_repair: 0,
        neutral: 1,
        nli_disagreements: 1,
      },
    };
    mockedGetRepairSource.mockResolvedValue(sourceWithNeutralNli);

    render(<HallucinationRepairPanel />);

    expect(await screen.findByText("0 repair candidate(s)")).toBeTruthy();
    expect(
      screen.getByRole("button", { name: "Confirm answer (no repair needed)" }),
    ).toBeTruthy();
    expect(
      screen.getByText(/NLI results are informational only/),
    ).toBeTruthy();
    expect(mockedRunRepair).not.toHaveBeenCalled();
  });

  test("loads the repair source and runs repair when requested", async () => {
    mockedGetRepairSource.mockResolvedValue(repairSource);
    mockedRunRepair.mockResolvedValue({ ...repairResult, max_attempts: 1 });

    render(<HallucinationRepairPanel />);

    expect(await screen.findByText("Repair overview")).toBeTruthy();
    expect(
      screen.getAllByText("Acme was founded in 2015.").length,
    ).toBeGreaterThan(0);
    expect(screen.getByText("1 repair candidate(s)")).toBeTruthy();
    expect(
      screen.getByRole("combobox", { name: "Maximum repair attempts" }),
    ).toHaveProperty("value", "2");
    fireEvent.change(
      screen.getByRole("combobox", { name: "Maximum repair attempts" }),
      { target: { value: "1" } },
    );
    expect(mockedGetRepairSource).toHaveBeenCalledWith(
      "result-1",
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    );

    fireEvent.click(
      screen.getByRole("button", {
        name: /repair claims flagged by hallucination guard/i,
      }),
    );

    expect(
      (await screen.findAllByText("Acme was founded in 2016.")).length,
    ).toBeGreaterThan(0);
    expect(mockedRunRepair).toHaveBeenCalledWith(
      { result_id: "result-1", max_attempts: 1 },
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    );
    expect(screen.getByText("Attempt limit: 1")).toBeTruthy();
    expect(screen.getAllByText("All Claims Supported").length).toBeGreaterThan(0);
    expect(screen.getByText("Claim-by-claim repair trail")).toBeTruthy();
    expect(screen.getByText("Original Answer")).toBeTruthy();
    expect(screen.getByText("Total claims inspected")).toBeTruthy();
    expect(
      screen.getAllByText("Supported by Hallucination Guard").length,
    ).toBeGreaterThan(0);
    expect(screen.getByText("Groq API requests")).toBeTruthy();
    expect(screen.getByText("Successful candidate attempts")).toBeTruthy();
    expect(
      screen.getByRole("columnheader", { name: "Actual NLI (mDeBERTa)" }),
    ).toBeTruthy();
    expect(
      screen.getByText(/NLI comparison \(informational only\)/),
    ).toBeTruthy();
    expect(
      screen.getByRole("columnheader", { name: "Hallucination Guard" }),
    ).toBeTruthy();
    expect(screen.getByRole("columnheader", { name: "Overall" })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /inspect/i }));

    expect(screen.getAllByText("Attempt 1").length).toBeGreaterThan(0);
    expect(
      screen.getAllByText("Supported by Hallucination Guard").length,
    ).toBeGreaterThan(0);
    expect(
      screen.getByText(/Selected because Hallucination Guard flagged this claim/),
    ).toBeTruthy();
    for (const candidate of [
      "Acme was founded in 2014.",
      "Acme was founded in 2016.",
    ]) {
      expect(screen.getAllByText(candidate).length).toBeGreaterThan(0);
    }
    expect(
      screen.getAllByText("Actual NLI (mDeBERTa)").length,
    ).toBeGreaterThanOrEqual(3);
    expect(screen.queryByText(/Simulated NLI|DEMO MODE/)).toBeNull();
    expect(
      screen.getAllByText("Hallucination Guard Verification").length,
    ).toBeGreaterThanOrEqual(3);
    expect(screen.getAllByText(/Confidence 93\.0%/).length).toBeGreaterThan(0);
    expect(
      screen.getAllByText("Rate limited by Groq. Retrying in 10 seconds...")
        .length,
    ).toBeGreaterThan(0);
    expect(
      screen.getAllByText(/Overall decision: Not accepted; sent for the next repair attempt/).length,
    ).toBeGreaterThan(0);
    expect(
      screen.getAllByText("Successfully Repaired").length,
    ).toBeGreaterThan(0);
  });

  test("shows an existing repair without running it again", async () => {
    mockedGetRepairSource.mockResolvedValue({
      ...repairSourceWithResult,
      repair: { ...repairResult, max_attempts: 1 },
    });

    render(<HallucinationRepairPanel />);

    expect(
      (await screen.findAllByText("Acme was founded in 2016.")).length,
    ).toBeGreaterThan(0);
    expect(screen.getByText("Repair completed")).toBeTruthy();
    expect(
      screen.getByRole("combobox", { name: "Maximum repair attempts" }),
    ).toHaveProperty("value", "1");
    expect(screen.getByRole("button", { name: /repair completed/i })).toHaveProperty(
      "disabled",
      true,
    );
    expect(mockedRunRepair).not.toHaveBeenCalled();
  });

  test("shows a stored repair error without inventing a generated claim", async () => {
    const failedAttempt: RepairAttempt = {
      ...repairResult.claims[0].attempts[0],
      attempt_number: 1,
      status: "REPAIR_ERROR",
      repaired_claim: null,
      changed_aspects: [],
      verification: null,
      error: "Malformed repair response: expected JSON.",
    };
    const failedRepair: RepairResult = {
      ...repairResult,
      claims: [
        {
          ...repairResult.claims[0],
          status: "REPAIR_ERROR",
          attempts: [failedAttempt],
          api_requests: [
            {
              repair_attempt_number: 1,
              status: "SUCCEEDED",
              api_retry_count: 0,
              retry_delays_seconds: [],
              error: null,
            },
          ],
          final_claim: null,
          included_in_final: false,
          final_overall_status: "unsupported",
        },
      ],
      final_answer: "",
      final_claims: [],
      iterations: [
        {
          iteration_number: 1,
          submitted_claim_ids: ["claim-1"],
          verified_claim_ids: [],
          remaining_claim_ids: ["claim-1"],
          status: "FAILED",
        },
      ],
      status: "REPAIR_INCOMPLETE",
    };
    mockedGetRepairSource.mockResolvedValue({
      ...repairSource,
      repair: failedRepair,
    });

    render(<HallucinationRepairPanel />);

    expect(
      (await screen.findAllByText("Malformed repair response: expected JSON."))
        .length,
    ).toBeGreaterThan(0);
    expect(screen.queryByText("Acme was founded in 2016.")).toBeNull();
  });

  test("does not label an unaccepted correction as Repaired", async () => {
    const retryAttempt: RepairAttempt = {
      ...repairResult.claims[0].attempts[0],
      status: "RETRY_REQUIRED",
      decision: "REPAIRED",
      failure_reason: "NLI returned neutral.",
    };
    const unresolvedRepair: RepairResult = {
      ...repairResult,
      claims: [
        {
          ...repairResult.claims[0],
          status: "UNRESOLVED",
          attempts: [retryAttempt],
          final_decision: "REPAIRED",
          final_claim: retryAttempt.repaired_claim,
          included_in_final: false,
        },
      ],
      final_answer: "",
      final_claims: [],
      status: "PARTIALLY_VERIFIED",
      overview: {
        ...repairResult.overview,
        successfully_repaired: 0,
        unresolved: 1,
      },
    };
    mockedGetRepairSource.mockResolvedValue({
      ...repairSource,
      repair: unresolvedRepair,
    });

    render(<HallucinationRepairPanel />);
    expect(await screen.findByText("Repaired Answer")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /inspect/i }));

    expect(screen.getAllByText("Unresolved").length).toBeGreaterThan(0);
    expect(screen.queryByText("Repaired", { exact: true })).toBeNull();
  });

  test("does not prepare a repair for a result without a generated answer", () => {
    mockedWorkspace.mockReturnValue(
      workspaceState({
        ...latestRagResult,
        generation: { ...latestRagResult.generation, used_llm: false },
      }),
    );

    render(<HallucinationRepairPanel />);

    expect(screen.getByText("This result has no generated answer.")).toBeTruthy();
    expect(mockedGetRepairSource).not.toHaveBeenCalled();
    expect(
      screen.getByRole("button", {
        name: /repair claims flagged by hallucination guard/i,
      }),
    ).toHaveProperty("disabled", true);
  });

  test("surfaces a source preparation error", async () => {
    mockedGetRepairSource.mockRejectedValue(new Error("source failed"));

    render(<HallucinationRepairPanel />);

    expect(
      await screen.findByText("Could not prepare the repair source."),
    ).toBeTruthy();
    expect(screen.getByRole("button", { name: /retry preparation/i })).toBeTruthy();
  });
});
