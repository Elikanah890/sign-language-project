import { describe, expect, it } from "vitest";
import { confidencePercent, confidenceTone, formatLatency, historyText, statusCopy } from "./format";

describe("format helpers", () => {
  it("maps statuses to human copy", () => {
    expect(statusCopy("no_hand")).toBe("No hand detected");
    expect(statusCopy("unknown")).toBe("Unknown sign");
  });

  it("formats and clamps confidence", () => {
    expect(confidencePercent(0.876)).toBe("88%");
    expect(confidencePercent(2)).toBe("100%");
    expect(confidencePercent(-1)).toBe("0%");
  });

  it("tone thresholds", () => {
    expect(confidenceTone(0.9)).toBe("high");
    expect(confidenceTone(0.6)).toBe("medium");
    expect(confidenceTone(0.2)).toBe("low");
  });

  it("formats latency and history", () => {
    expect(formatLatency(null)).toBe("—");
    expect(formatLatency(12.6)).toBe("13 ms");
    expect(historyText([{ sw: "asante" }, { sw: "karibu" }])).toBe("karibu asante");
  });
});
