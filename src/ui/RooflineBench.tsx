/**
 * BPR memory-vs-compute roofline microbench UI.
 *
 * Diagnoses whether BPR stage_1 (the dominant ~63 ms stage in the
 * production warm-cached pipeline) is memory-bound or compute-bound.
 * The answer drives the decision between Phase 5 (SoA layout, broad
 * memory-bandwidth win) and Phase 6 (LDS-cooperative redesign of BPR).
 *
 * See src/submission/miscellaneous/bpr_roofline_bench.ts for the
 * methodology and decision rules.
 */

/* eslint-disable @typescript-eslint/no-explicit-any */
import React, { useState } from "react";
import {
  runBprRoofline,
  BprRooflineReport,
} from "../submission/miscellaneous/bpr_roofline_bench";

interface Props {
  bufferPoints: Buffer;
  bufferScalars: Buffer;
  disabled: boolean;
}

const fmtMs = (ms: number) => (Number.isFinite(ms) ? ms.toFixed(2) : "—");
const fmtRate = (n: number) => {
  if (!Number.isFinite(n)) return "—";
  if (n > 1e9) return `${(n / 1e9).toFixed(2)} G/s`;
  if (n > 1e6) return `${(n / 1e6).toFixed(2)} M/s`;
  return `${n.toFixed(0)}/s`;
};
const fmtBytes = (n: number) => {
  if (!Number.isFinite(n)) return "—";
  if (n > 1e9) return `${(n / 1e9).toFixed(2)} GB/s`;
  if (n > 1e6) return `${(n / 1e6).toFixed(2)} MB/s`;
  return `${n.toFixed(0)} B/s`;
};

export const RooflineBench: React.FC<Props> = ({
  bufferPoints,
  bufferScalars,
  disabled,
}) => {
  const [running, setRunning] = useState(false);
  const [log, setLog] = useState<string[]>([]);
  const [report, setReport] = useState<BprRooflineReport | null>(null);

  const append = (line: string) => {
    console.log(line);
    setLog((prev) => [...prev, line]);
  };

  const run = async () => {
    setRunning(true);
    setLog([]);
    setReport(null);
    try {
      const all_sizes = [1 << 16, 1 << 17, 1 << 18];
      const have_points = bufferPoints.length / 64;
      const have_scalars = bufferScalars.length / 32;
      const have = Math.min(have_points, have_scalars);
      // BPR is meaningful only at chunk_size=16 (N >= 2^16). Below that
      // the production policy drops chunk_size to 4 and BPR becomes
      // trivial — the diagnosis we're after doesn't apply.
      if (have < (1 << 16)) {
        append(
          `ERROR: bench needs >= 2^16 points and scalars (BPR is trivial below ` +
            `that under the chunk_size policy). Loaded: points=${have_points}, ` +
            `scalars=${have_scalars}.`,
        );
        setRunning(false);
        return;
      }
      const sizes = all_sizes.filter((n) => n <= have);
      const skipped = all_sizes.filter((n) => n > have);
      if (skipped.length > 0) {
        append(
          `Note: skipping end-to-end at ${skipped
            .map((n) => `2^${Math.log2(n)}`)
            .join(", ")} (only ${have} points/scalars loaded). ` +
            `BPR variants and roofline still run at 2^16 — they don't depend on N beyond that.`,
        );
      }
      const r = await runBprRoofline(
        bufferPoints,
        bufferScalars,
        sizes,
        append,
      );
      setReport(r);
    } catch (e: any) {
      append(`ERROR: ${e?.message ?? e}`);
      console.error(e);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div style={{ marginTop: 12 }}>
      <button
        onClick={run}
        disabled={disabled || running}
        style={{ padding: "8px 16px", fontWeight: 700 }}
      >
        {running ? "Running BPR roofline bench…" : "Run BPR roofline bench"}
      </button>
      <div style={{ fontFamily: "monospace", fontSize: 11, marginTop: 8 }}>
        <div>
          Phase A: end-to-end wall time at N=2^16, 2^17, 2^18.
          <br />
          Phase B: BPR stage_1 variants (V0/V1/V2/V3/V_NULL) at N=2^16.
          <br />
          Phase C: standalone roofline references (R1 mont, R2 AoS/SoA).
          <br />
          Outputs decision rule for Phase 5 (SoA) vs Phase 6 (LDS-cooperative).
        </div>
      </div>

      {log.length > 0 && (
        <pre
          style={{
            fontFamily: "monospace",
            fontSize: 11,
            background: "#111",
            color: "#cfc",
            padding: 12,
            marginTop: 12,
            maxHeight: 400,
            overflow: "auto",
          }}
        >
          {log.join("\n")}
        </pre>
      )}

      {report && (
        <div style={{ marginTop: 12 }}>
          <h3 style={{ margin: "8px 0" }}>Phase A — end-to-end wall time</h3>
          <table style={{ borderCollapse: "collapse", fontSize: 12 }}>
            <thead>
              <tr style={{ background: "#eee" }}>
                <th style={{ padding: 4 }}>N</th>
                <th style={{ padding: 4 }}>median (ms)</th>
                <th style={{ padding: 4 }}>p10</th>
                <th style={{ padding: 4 }}>p90</th>
              </tr>
            </thead>
            <tbody>
              {report.end_to_end_at_size.map((row) => (
                <tr key={row.input_size}>
                  <td style={{ padding: 4 }}>2^{Math.log2(row.input_size)}</td>
                  <td style={{ padding: 4 }}>{fmtMs(row.wall_ms.median)}</td>
                  <td style={{ padding: 4 }}>{fmtMs(row.wall_ms.p10)}</td>
                  <td style={{ padding: 4 }}>{fmtMs(row.wall_ms.p90)}</td>
                </tr>
              ))}
            </tbody>
          </table>

          <h3 style={{ margin: "12px 0 8px" }}>
            Phase B — BPR stage_1 variants (N=2^16)
          </h3>
          <table style={{ borderCollapse: "collapse", fontSize: 12 }}>
            <thead>
              <tr style={{ background: "#eee" }}>
                <th style={{ padding: 4 }}>variant</th>
                <th style={{ padding: 4 }}>bpr_1 median (ms)</th>
                <th style={{ padding: 4 }}>p10</th>
                <th style={{ padding: 4 }}>p90</th>
                <th style={{ padding: 4 }}>fraction of V0</th>
                <th style={{ padding: 4 }}>wall median (ms)</th>
              </tr>
            </thead>
            <tbody>
              {(() => {
                const v0 = report.variants.find(
                  (v) => v.label === "V0 baseline",
                );
                const v0Median = v0 ? v0.bpr_1_ms.median : NaN;
                return report.variants.map((v) => (
                  <tr key={v.label}>
                    <td style={{ padding: 4 }}>{v.label}</td>
                    <td style={{ padding: 4 }}>{fmtMs(v.bpr_1_ms.median)}</td>
                    <td style={{ padding: 4 }}>{fmtMs(v.bpr_1_ms.p10)}</td>
                    <td style={{ padding: 4 }}>{fmtMs(v.bpr_1_ms.p90)}</td>
                    <td style={{ padding: 4 }}>
                      {Number.isFinite(v0Median)
                        ? `${((v.bpr_1_ms.median / v0Median) * 100).toFixed(0)}%`
                        : "—"}
                    </td>
                    <td style={{ padding: 4 }}>
                      {fmtMs(v.end_to_end_ms.median)}
                    </td>
                  </tr>
                ));
              })()}
            </tbody>
          </table>

          <h3 style={{ margin: "12px 0 8px" }}>
            Phase D — BPR inner-loop variants (real MSM, N=2^16)
          </h3>
          <table style={{ borderCollapse: "collapse", fontSize: 12 }}>
            <thead>
              <tr style={{ background: "#eee" }}>
                <th style={{ padding: 4 }}>variant</th>
                <th style={{ padding: 4 }}>bpr_1 median (ms)</th>
                <th style={{ padding: 4 }}>p10</th>
                <th style={{ padding: 4 }}>p90</th>
                <th style={{ padding: 4 }}>vs legacy bpr_1</th>
                <th style={{ padding: 4 }}>wall median (ms)</th>
                <th style={{ padding: 4 }}>vs legacy wall</th>
              </tr>
            </thead>
            <tbody>
              {(() => {
                const legacy = report.inner_loop_variants[0];
                const legacyBpr = legacy ? legacy.bpr_1_ms.median : NaN;
                const legacyWall = legacy ? legacy.end_to_end_ms.median : NaN;
                return report.inner_loop_variants.map((v, idx) => (
                  <tr
                    key={v.label}
                    style={
                      v.label.startsWith("assume_affine")
                        ? { background: "#e6ffe6" }
                        : {}
                    }
                  >
                    <td style={{ padding: 4 }}>{v.label}</td>
                    <td style={{ padding: 4 }}>{fmtMs(v.bpr_1_ms.median)}</td>
                    <td style={{ padding: 4 }}>{fmtMs(v.bpr_1_ms.p10)}</td>
                    <td style={{ padding: 4 }}>{fmtMs(v.bpr_1_ms.p90)}</td>
                    <td style={{ padding: 4 }}>
                      {idx === 0 || !Number.isFinite(legacyBpr)
                        ? "—"
                        : `-${(legacyBpr - v.bpr_1_ms.median).toFixed(1)} ms`}
                    </td>
                    <td style={{ padding: 4 }}>
                      {fmtMs(v.end_to_end_ms.median)}
                    </td>
                    <td style={{ padding: 4 }}>
                      {idx === 0 || !Number.isFinite(legacyWall)
                        ? "—"
                        : `-${(legacyWall - v.end_to_end_ms.median).toFixed(1)} ms`}
                    </td>
                  </tr>
                ));
              })()}
            </tbody>
          </table>

          <h3 style={{ margin: "12px 0 8px" }}>
            Phase C — roofline references
          </h3>
          <table style={{ borderCollapse: "collapse", fontSize: 12 }}>
            <thead>
              <tr style={{ background: "#eee" }}>
                <th style={{ padding: 4 }}>kernel</th>
                <th style={{ padding: 4 }}>median (ms)</th>
                <th style={{ padding: 4 }}>throughput</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td style={{ padding: 4 }}>R1 mont_throughput</td>
                <td style={{ padding: 4 }}>
                  {fmtMs(report.roofline.mont_throughput_ms.median)}
                </td>
                <td style={{ padding: 4 }}>
                  {fmtRate(report.roofline.mont_muls_per_sec)} mont muls
                </td>
              </tr>
              <tr>
                <td style={{ padding: 4 }}>R2-AoS bandwidth</td>
                <td style={{ padding: 4 }}>
                  {fmtMs(report.roofline.bandwidth_aos_ms.median)}
                </td>
                <td style={{ padding: 4 }}>
                  {fmtBytes(report.roofline.bw_aos_bytes_per_sec)}
                </td>
              </tr>
              <tr>
                <td style={{ padding: 4 }}>R2-SoA bandwidth</td>
                <td style={{ padding: 4 }}>
                  {fmtMs(report.roofline.bandwidth_soa_ms.median)}
                </td>
                <td style={{ padding: 4 }}>
                  {fmtBytes(report.roofline.bw_soa_bytes_per_sec)}
                </td>
              </tr>
              <tr>
                <td
                  style={{ padding: 4, fontWeight: 700, background: "#ffe" }}
                >
                  SoA / AoS speedup
                </td>
                <td style={{ padding: 4, background: "#ffe" }}>—</td>
                <td style={{ padding: 4, background: "#ffe" }}>
                  {report.roofline.bw_soa_speedup.toFixed(2)}× (Phase 5 upper
                  bound on memory-bound stages)
                </td>
              </tr>
            </tbody>
          </table>

          <h3 style={{ margin: "12px 0 8px" }}>Diagnosis</h3>
          <div
            style={{
              padding: 8,
              background: "#fffbe6",
              border: "1px solid #d8c450",
              fontFamily: "monospace",
              fontSize: 12,
              whiteSpace: "pre-wrap",
            }}
          >
            {report.diagnosis}
          </div>
        </div>
      )}
    </div>
  );
};
