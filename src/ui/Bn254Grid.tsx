/* eslint-disable react-hooks/exhaustive-deps */
/**
 * BN254 benchmark grid.
 *
 *   columns = MSM implementations (NobleJS, ffjavascript, bberg-st, bberg-mt,
 *             atheon WebGPU, This WebGPU)
 *   rows    = input sizes (2^16 .. 2^20)
 *
 * Click a column header → run all sizes that algorithm supports, 1 warm-up
 * + N timed runs each, report the median per cell. Click a row header → run
 * the whole row across every column. "Run all" populates the entire grid.
 *
 * "This (WebGPU)" uses the warm + cached-SRS + batch-affine path —
 * fresh GpuContext per column run, precompute bases once, then time the
 * cached batch-affine MSM loop.
 *
 * Fixture: a single consolidated `fixture-1048576.json` holds 2^20 random
 * points + scalars + per-prefix expectedResults; the loader fetches it once
 * and slices the buffer for any requested N. Falls back to per-size
 * fixture files if the consolidated file isn't built yet.
 *
 * Noble is single-run at 2^16 only (it's a JS reference, not competitive).
 */
import React, { useEffect, useState } from "react";
import {
  wasm_compute_bn254_msm,
  noble_compute_bn254_msm,
  wasm_compute_bn254_msm_bb_st,
  wasm_compute_bn254_msm_bb_mt,
} from "../reference/reference";
import {
  GpuContext,
  precompute_bn254_bases,
  compute_bn254_msm_batch_affine,
  compute_atheonxyz_bn254_msm,
  type ProfileCapture,
} from "../submission/submission";

type AlgoId = "noble" | "ffjs" | "bb-st" | "bb-mt" | "atheon" | "this";
type SizeExp = 16 | 17 | 18 | 19 | 20;

interface AlgoSpec {
  id: AlgoId;
  label: string;
  sublabel: string;
  flavor: "wasm" | "webgpu";
  // Sizes this algorithm actually runs at. Anything else gets "skipped".
  sizes: SizeExp[];
  // Number of timed runs after warm-up.
  timedRuns: number;
}

const ALGOS: AlgoSpec[] = [
  {
    id: "noble",
    label: "NobleJS",
    sublabel: "wasm-free JS",
    flavor: "wasm",
    sizes: [16],
    timedRuns: 1,
  },
  {
    id: "ffjs",
    label: "ffjavascript",
    sublabel: "wasm",
    flavor: "wasm",
    sizes: [16, 17, 18],
    timedRuns: 5,
  },
  {
    id: "bb-st",
    label: "Barretenberg",
    sublabel: "wasm · single thread",
    flavor: "wasm",
    sizes: [16, 17, 18],
    timedRuns: 5,
  },
  {
    id: "bb-mt",
    label: "Barretenberg",
    sublabel: "wasm · multi thread",
    flavor: "wasm",
    sizes: [16, 17, 18, 19, 20],
    timedRuns: 5,
  },
  {
    id: "atheon",
    label: "Atheon",
    sublabel: "WebGPU",
    flavor: "webgpu",
    sizes: [16, 17, 18, 19, 20],
    timedRuns: 5,
  },
  {
    id: "this",
    label: "This",
    sublabel: "WebGPU · warm + cached + batch-affine",
    flavor: "webgpu",
    sizes: [16, 17, 18, 19, 20],
    timedRuns: 5,
  },
];

const SIZES: SizeExp[] = [16, 17, 18, 19, 20];

const RUN_COUNTS = [5, 10, 20, 50] as const;
type RunCount = (typeof RUN_COUNTS)[number];

// Per-cell wall-clock budget for the timed loop (excludes warm-up and any
// per-algo setup like SRS precompute). Once a timed run finishes and
// elapsed > this, we stop and report whatever we have. Noble at 2^16
// regularly exceeds 20s on its own; that's fine — the cap is best-effort,
// applied between runs, not mid-run.
const TIME_BUDGET_MS = 20_000;

type CellState =
  | { status: "idle" }
  | { status: "running"; phase: string }
  | {
      status: "done";
      medianMs: number;
      runsMs: number[];
      correct: boolean;
    }
  | { status: "skipped" }
  | { status: "error"; message: string };

// Captured for `this` (WebGPU) only, one entry per timed run after the
// warm-up. Keyed by SizeExp; the breakdown UI medianises per-stage values
// across the array so a single noisy run can't shift the displayed
// number (clock-ramp artefacts on the first one or two runs are common).
type ProfileSnapshots = Partial<Record<SizeExp, ProfileCapture[]>>;

type Grid = Record<AlgoId, Record<SizeExp, CellState>>;

const blankGrid = (): Grid => {
  const g = {} as Grid;
  for (const a of ALGOS) {
    const row = {} as Record<SizeExp, CellState>;
    for (const s of SIZES) {
      row[s] = a.sizes.includes(s) ? { status: "idle" } : { status: "skipped" };
    }
    g[a.id] = row;
  }
  return g;
};

const median = (xs: number[]): number => {
  const s = xs.slice().sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
};

interface Fixture {
  bufferPoints: Buffer;
  bufferScalars: Buffer;
  expected: { x: bigint; y: bigint };
}

// Single consolidated fixture: all 2^maxExp points, all 2^maxExp scalars,
// and a per-prefix expectedResults map. Once parsed, prefixes are O(1)
// buffer slices.
interface ConsolidatedFixture {
  maxSize: number;
  bufferPointsAll: Buffer;
  bufferScalarsAll: Buffer;
  expectedByN: Map<number, { x: bigint; y: bigint }>;
  jsonBytes: number;
}

// Parse a 256-bit decimal string → 32-byte LE Uint8Array. Faster than
// going via BigInt + bigIntsToBufferLE for 2^20 entries (saves an
// allocate+copy round trip per element). Caller passes a pre-allocated
// buffer; we write 32 bytes at offset.
const writeDecLEInto = (
  out: Uint8Array | Buffer,
  offset: number,
  dec: string,
) => {
  let v = BigInt(dec);
  const mask = 0xffn;
  for (let i = 0; i < 32; i++) {
    out[offset + i] = Number(v & mask);
    v >>= 8n;
  }
};

const yieldToBrowser = () =>
  new Promise<void>((resolve) => setTimeout(resolve, 0));

// Module-level: once the user clicks "Load SRS" and parsing finishes,
// every cell can read prefixes synchronously off this object.
let loadedSrs: ConsolidatedFixture | null = null;

interface LoadProgress {
  phase: "idle" | "fetching" | "parsing-points" | "parsing-scalars" | "done";
  pct: number;
  bytes?: number;
}

// Fetch + parse the consolidated fixture, calling onProgress at each
// phase boundary and ~16k iterations during parsing so the UI can render
// a progress bar without freezing.
const loadConsolidatedSrs = async (
  onProgress: (p: LoadProgress) => void,
): Promise<ConsolidatedFixture> => {
  onProgress({ phase: "fetching", pct: 0 });
  const url = `/test-data/bn254/fixture-${1 << 20}.json`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`fetch ${url} → ${res.status}`);
  const text = await res.text();
  const bytes = text.length;
  onProgress({ phase: "fetching", pct: 100, bytes });
  // Parsing the JSON itself is non-trivial (~5s for 250 MB) but happens
  // synchronously. There's no way to chunk JSON.parse — accept the
  // freeze for that step and yield right after.
  const json = JSON.parse(text);
  await yieldToBrowser();
  if (!json?.expectedResults || !json?.points || !json?.scalars) {
    throw new Error("fixture missing points/scalars/expectedResults");
  }
  const n = json.size ?? json.points.length;

  const bufferPointsAll = Buffer.alloc(n * 64);
  const bufferScalarsAll = Buffer.alloc(n * 32);

  // Parse points in chunks, yielding so the progress bar can paint.
  const chunk = 16384;
  for (let base = 0; base < n; base += chunk) {
    const end = Math.min(base + chunk, n);
    for (let i = base; i < end; i++) {
      writeDecLEInto(bufferPointsAll, i * 64, json.points[i].x);
      writeDecLEInto(bufferPointsAll, i * 64 + 32, json.points[i].y);
    }
    onProgress({
      phase: "parsing-points",
      pct: (end / n) * 100,
      bytes,
    });
    await yieldToBrowser();
  }

  for (let base = 0; base < n; base += chunk) {
    const end = Math.min(base + chunk, n);
    for (let i = base; i < end; i++) {
      writeDecLEInto(bufferScalarsAll, i * 32, json.scalars[i]);
    }
    onProgress({
      phase: "parsing-scalars",
      pct: (end / n) * 100,
      bytes,
    });
    await yieldToBrowser();
  }

  const expectedByN = new Map<number, { x: bigint; y: bigint }>();
  for (const k of Object.keys(json.expectedResults)) {
    const e = json.expectedResults[k];
    expectedByN.set(parseInt(k, 10), { x: BigInt(e.x), y: BigInt(e.y) });
  }

  const result: ConsolidatedFixture = {
    maxSize: n,
    bufferPointsAll,
    bufferScalarsAll,
    expectedByN,
    jsonBytes: bytes,
  };
  loadedSrs = result;
  onProgress({ phase: "done", pct: 100, bytes });
  return result;
};

// Synchronous prefix slice — only safe to call once `loadedSrs !== null`.
// Throws otherwise, but cells are gated on `srsState.status === "ready"`
// before they call.
const sliceFixture = (exp: SizeExp): Fixture => {
  if (!loadedSrs) throw new Error("SRS not loaded — click Load SRS first");
  const N = 2 ** exp;
  if (loadedSrs.maxSize < N) {
    throw new Error(
      `loaded SRS has only ${loadedSrs.maxSize} points; need ${N}`,
    );
  }
  const expected = loadedSrs.expectedByN.get(N);
  if (!expected) {
    throw new Error(
      `loaded SRS has no expectedResults[${N}] — regenerate fixture with that prefix`,
    );
  }
  return {
    bufferPoints: loadedSrs.bufferPointsAll.subarray(0, N * 64) as Buffer,
    bufferScalars: loadedSrs.bufferScalarsAll.subarray(0, N * 32) as Buffer,
    expected,
  };
};

const eqAffine = (
  a: { x: bigint; y: bigint } | null,
  b: { x: bigint; y: bigint } | null,
): boolean => !!a && !!b && a.x === b.x && a.y === b.y;

/**
 * Run a single (algo, size) cell and return the resulting state.
 * Each cell does 1 warm-up + algo.timedRuns timed runs, median reported.
 *
 * For 'this' (warm + cached SRS) we build a fresh GpuContext + precompute
 * bases for this N, then run the cached MSM in a tight loop. Context is
 * destroyed at the end. This matches the WarmBn254Benchmark protocol.
 */
async function runCell(
  algo: AlgoSpec,
  size: SizeExp,
  runCount: RunCount,
  onPhase: (phase: string) => void,
  // For algo === "this", populated with one ProfileCapture per timed run
  // (after the warm-up). The downstream UI medianises across these to
  // smooth out first-run noise (GPU clock ramp, instruction-cache cold,
  // pipeline-state warm-up). Other algos leave it untouched.
  profileOut?: { snapshots: ProfileCapture[] | null },
): Promise<CellState> {
  if (!algo.sizes.includes(size)) return { status: "skipped" };

  let fixture: Fixture;
  try {
    fixture = sliceFixture(size);
  } catch (e) {
    return { status: "error", message: `fixture: ${e}` };
  }

  // Noble keeps its single-run protocol regardless of the slider — it's a
  // JS reference, not a contender, and a single run already takes ~30s.
  const targetRuns = algo.id === "noble" ? 1 : runCount;

  try {
    if (algo.id === "this") {
      onPhase("init context");
      const ctx = await GpuContext.create();
      try {
        onPhase("precompute SRS");
        const cached = await precompute_bn254_bases(
          ctx,
          fixture.bufferPoints,
          false,
        );
        try {
          onPhase("warm-up");
          await compute_bn254_msm_batch_affine(
            ctx,
            cached,
            fixture.bufferScalars,
            false,
          );
          const runs: number[] = [];
          const captures: ProfileCapture[] = [];
          let last: { x: bigint; y: bigint } | null = null;
          const budgetStart = performance.now();
          for (let i = 0; i < targetRuns; i++) {
            onPhase(`run ${i + 1}/${targetRuns}`);
            const t0 = performance.now();
            // Capture a structured profile every run so the UI can
            // medianise across them. Console [gpu-profile]/[cpu-phases]
            // dump still fires only on i=0 to avoid log spam — the
            // structured `capture` is the source of truth for the
            // breakdown table.
            const capture: ProfileCapture = { profile: null };
            last = await compute_bn254_msm_batch_affine(
              ctx,
              cached,
              fixture.bufferScalars,
              i === 0,
              {},
              capture,
            );
            captures.push(capture);
            const t1 = performance.now();
            runs.push(t1 - t0);
            if (t1 - budgetStart > TIME_BUDGET_MS) break;
          }
          if (profileOut !== undefined && captures.length > 0) {
            profileOut.snapshots = captures;
          }
          return {
            status: "done",
            medianMs: median(runs),
            runsMs: runs,
            correct: eqAffine(last, fixture.expected),
          };
        } finally {
          cached.destroy();
        }
      } finally {
        ctx.destroy();
      }
    }

    // Generic path: just call the function. For wasm + atheon, no cached
    // setup — the function manages its own state internally.
    const fn = (() => {
      switch (algo.id) {
        case "noble":
          return noble_compute_bn254_msm;
        case "ffjs":
          return wasm_compute_bn254_msm;
        case "bb-st":
          return wasm_compute_bn254_msm_bb_st;
        case "bb-mt":
          return wasm_compute_bn254_msm_bb_mt;
        case "atheon":
          return compute_atheonxyz_bn254_msm;
      }
    })();

    // Noble is a special case — single-run, skip warm-up (it's not racing).
    if (algo.id === "noble") {
      onPhase("running");
      const t0 = performance.now();
      const r = await fn(fixture.bufferPoints, fixture.bufferScalars);
      const t1 = performance.now();
      return {
        status: "done",
        medianMs: t1 - t0,
        runsMs: [t1 - t0],
        correct: eqAffine(r, fixture.expected),
      };
    }

    onPhase("warm-up");
    await fn(fixture.bufferPoints, fixture.bufferScalars);
    const runs: number[] = [];
    let last: { x: bigint; y: bigint } | null = null;
    const budgetStart = performance.now();
    for (let i = 0; i < targetRuns; i++) {
      onPhase(`run ${i + 1}/${targetRuns}`);
      const t0 = performance.now();
      last = await fn(fixture.bufferPoints, fixture.bufferScalars);
      const t1 = performance.now();
      runs.push(t1 - t0);
      if (t1 - budgetStart > TIME_BUDGET_MS) break;
    }
    return {
      status: "done",
      medianMs: median(runs),
      runsMs: runs,
      correct: eqAffine(last, fixture.expected),
    };
  } catch (e) {
    return { status: "error", message: String(e) };
  }
}

const formatMs = (ms: number): string =>
  ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${ms.toFixed(0)} ms`;

const STORAGE_KEY = "bn254-grid-v1";

type SrsState =
  | { status: "idle" }
  | { status: "loading"; progress: LoadProgress; startedAt: number }
  | {
      status: "ready";
      maxSize: number;
      bytes: number;
      loadMs: number;
    }
  | { status: "error"; message: string };

const formatBytes = (n: number): string => {
  if (n >= 1 << 30) return `${(n / (1 << 30)).toFixed(2)} GB`;
  if (n >= 1 << 20) return `${(n / (1 << 20)).toFixed(1)} MB`;
  if (n >= 1 << 10) return `${(n / (1 << 10)).toFixed(0)} KB`;
  return `${n} B`;
};

const phaseLabel = (phase: LoadProgress["phase"]): string => {
  switch (phase) {
    case "fetching":
      return "fetching JSON";
    case "parsing-points":
      return "parsing points";
    case "parsing-scalars":
      return "parsing scalars";
    case "done":
      return "done";
    default:
      return "preparing";
  }
};

export const Bn254Grid: React.FC = () => {
  const [grid, setGrid] = useState<Grid>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as Grid;
        // Sanity-check shape and replace any 'running' entries with idle.
        const fresh = blankGrid();
        for (const a of ALGOS) {
          for (const s of SIZES) {
            const cell = parsed?.[a.id]?.[s];
            if (cell && cell.status !== "running") fresh[a.id][s] = cell;
          }
        }
        return fresh;
      }
    } catch {
      // ignore
    }
    return blankGrid();
  });
  const [busy, setBusy] = useState<string | null>(null);
  const [runCount, setRunCount] = useState<RunCount>(5);
  // Captured GPU profile / CPU phases / readback decomposition for the
  // 'this' (WebGPU batch-affine) algorithm only. Populated on the first
  // (profiled) run of each N. Used to render the breakdown table below
  // the main grid.
  const [profiles, setProfiles] = useState<ProfileSnapshots>({});
  const [srs, setSrs] = useState<SrsState>(() =>
    loadedSrs
      ? {
          status: "ready",
          maxSize: loadedSrs.maxSize,
          bytes: loadedSrs.jsonBytes,
          loadMs: 0,
        }
      : { status: "idle" },
  );

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(grid));
    } catch {
      // ignore
    }
  }, [grid]);

  const ready = srs.status === "ready";

  const loadSrs = async () => {
    if (srs.status === "loading") return;
    const startedAt = performance.now();
    setSrs({
      status: "loading",
      progress: { phase: "fetching", pct: 0 },
      startedAt,
    });
    try {
      const result = await loadConsolidatedSrs((progress) => {
        setSrs({ status: "loading", progress, startedAt });
      });
      setSrs({
        status: "ready",
        maxSize: result.maxSize,
        bytes: result.jsonBytes,
        loadMs: performance.now() - startedAt,
      });
    } catch (e) {
      setSrs({ status: "error", message: String(e) });
    }
  };

  const setCell = (algo: AlgoId, size: SizeExp, cell: CellState) => {
    setGrid((g) => ({ ...g, [algo]: { ...g[algo], [size]: cell } }));
  };

  // Run a single cell, opt-in profile capture for the 'this' algorithm,
  // and merge the captured snapshot into state. Wraps the bare runCell
  // so callers don't have to repeat the boilerplate at three sites.
  const runCellAndCapture = async (
    algo: AlgoSpec,
    s: SizeExp,
    onPhase: (phase: string) => void,
  ): Promise<CellState> => {
    const profileOut: { snapshots: ProfileCapture[] | null } | undefined =
      algo.id === "this" ? { snapshots: null } : undefined;
    const result = await runCell(algo, s, runCount, onPhase, profileOut);
    if (profileOut?.snapshots && profileOut.snapshots.length > 0) {
      const snaps = profileOut.snapshots;
      setProfiles((p) => ({ ...p, [s]: snaps }));
    }
    return result;
  };

  const runColumn = async (algoId: AlgoId) => {
    if (busy || !ready) return;
    const algo = ALGOS.find((a) => a.id === algoId);
    if (!algo) return;
    setBusy(algo.label);
    try {
      for (const s of SIZES) {
        if (!algo.sizes.includes(s)) {
          setCell(algoId, s, { status: "skipped" });
          continue;
        }
        setCell(algoId, s, { status: "running", phase: "queued" });
        const result = await runCellAndCapture(algo, s, (phase) =>
          setCell(algoId, s, { status: "running", phase }),
        );
        setCell(algoId, s, result);
      }
    } finally {
      setBusy(null);
    }
  };

  const runRow = async (size: SizeExp) => {
    if (busy || !ready) return;
    setBusy(`row 2^${size}`);
    try {
      for (const algo of ALGOS) {
        if (!algo.sizes.includes(size)) {
          setCell(algo.id, size, { status: "skipped" });
          continue;
        }
        setCell(algo.id, size, { status: "running", phase: "queued" });
        const result = await runCellAndCapture(algo, size, (phase) =>
          setCell(algo.id, size, { status: "running", phase }),
        );
        setCell(algo.id, size, result);
      }
    } finally {
      setBusy(null);
    }
  };

  const runAll = async () => {
    if (busy || !ready) return;
    setBusy("everything");
    try {
      for (const algo of ALGOS) {
        for (const s of SIZES) {
          if (!algo.sizes.includes(s)) {
            setCell(algo.id, s, { status: "skipped" });
            continue;
          }
          setCell(algo.id, s, { status: "running", phase: "queued" });
          const result = await runCellAndCapture(algo, s, (phase) =>
            setCell(algo.id, s, { status: "running", phase }),
          );
          setCell(algo.id, s, result);
        }
      }
    } finally {
      setBusy(null);
    }
  };

  const clearAll = () => {
    if (busy) return;
    setGrid(blankGrid());
    setProfiles({});
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch {
      // ignore
    }
  };

  // Per row, find the fastest 'done' cell so we can highlight the winner.
  const rowWinner = {} as Record<SizeExp, AlgoId | null>;
  for (const s of SIZES) rowWinner[s] = null;
  for (const s of SIZES) {
    let best: { id: AlgoId; ms: number } | null = null;
    for (const a of ALGOS) {
      const cell = grid[a.id][s];
      if (cell.status === "done" && cell.correct) {
        if (best === null || cell.medianMs < best.ms) {
          best = { id: a.id, ms: cell.medianMs };
        }
      }
    }
    rowWinner[s] = best?.id ?? null;
  }

  // Compute speedup of "this" vs bb-mt per row, for the headline badge.
  const speedupVsBbMt = {} as Record<SizeExp, number | null>;
  for (const s of SIZES) speedupVsBbMt[s] = null;
  for (const s of SIZES) {
    const ours = grid["this"][s];
    const bb = grid["bb-mt"][s];
    if (
      ours.status === "done" &&
      ours.correct &&
      bb.status === "done" &&
      bb.correct
    ) {
      speedupVsBbMt[s] = bb.medianMs / ours.medianMs;
    }
  }

  return (
    <div className="px-6 py-4">
      <SrsPanel srs={srs} onLoad={loadSrs} />

      <div className="flex items-center gap-3 mb-2 flex-wrap">
        <button
          onClick={runAll}
          disabled={busy !== null || !ready}
          className="px-4 py-2 rounded-lg bg-[#D4FF28] text-[#2E0700] font-bold shadow-lg shadow-[#D4FF28]/30 hover:shadow-[#D4FF28]/60 hover:brightness-110 transition disabled:opacity-40 disabled:cursor-not-allowed disabled:shadow-none disabled:hover:brightness-100"
        >
          {busy ? `Running ${busy}…` : "Run all"}
        </button>
        <button
          onClick={clearAll}
          disabled={busy !== null}
          className="px-3 py-2 rounded-lg bg-[#5C1C4C]/40 text-[#F2EEE1]/75 hover:bg-[#5C1C4C]/50 border border-[#5C1C4C]/50 transition disabled:opacity-40"
        >
          Clear
        </button>
        <div className="flex items-center gap-2 ml-2">
          <span className="text-[#F2EEE1]/60 text-xs uppercase tracking-wider">
            Runs
          </span>
          <div className="inline-flex rounded-lg border border-[#5C1C4C]/50 bg-[#2E0700]/60 overflow-hidden">
            {RUN_COUNTS.map((n) => (
              <button
                key={n}
                onClick={() => setRunCount(n)}
                disabled={busy !== null}
                className={`px-3 py-1.5 text-sm font-mono transition disabled:opacity-40 disabled:cursor-not-allowed ${
                  runCount === n
                    ? "bg-[#D4FF28] text-[#2E0700] font-bold"
                    : "text-[#F2EEE1]/75 hover:bg-[#5C1C4C]/40"
                }`}
              >
                {n}
              </button>
            ))}
          </div>
        </div>
      </div>
      <div className="text-[#F2EEE1]/50 text-xs mb-4">
        {ready
          ? `Click a column for one algorithm × all sizes, or a row for all algorithms × one size. 1 warm-up + N timed runs per cell, median reported. Each cell capped at ${TIME_BUDGET_MS / 1000}s — slow cells (large N, more runs) finish fewer iterations than requested.`
          : "Load the SRS above to enable benchmark buttons"}
      </div>

      <div className="overflow-x-auto rounded-xl border border-[#5C1C4C]/40 bg-[#2E0700]/60 backdrop-blur shadow-2xl shadow-black/40">
        <table className="w-full border-collapse text-sm">
          <thead>
            <tr>
              <th className="sticky left-0 bg-[#470B00]/80 border-b border-r border-[#5C1C4C]/40 px-4 py-3 text-left text-[#F2EEE1]/60 font-medium uppercase tracking-wider text-xs">
                Size
              </th>
              {ALGOS.map((a) => {
                const isOurs = a.id === "this";
                return (
                  <th
                    key={a.id}
                    className={`border-b border-r border-[#5C1C4C]/40 p-0 ${
                      isOurs ? "bg-[#D4FF28]/10" : "bg-[#470B00]/60"
                    }`}
                  >
                    <button
                      onClick={() => runColumn(a.id)}
                      disabled={busy !== null || !ready}
                      className={`w-full h-full px-4 py-3 text-left transition disabled:cursor-not-allowed disabled:opacity-50 ${
                        isOurs
                          ? "hover:bg-[#D4FF28]/20"
                          : "hover:bg-[#5C1C4C]/30"
                      }`}
                    >
                      <div
                        className={`font-bold tracking-tight ${
                          isOurs ? "text-[#D4FF28]" : "text-[#F2EEE1]"
                        }`}
                      >
                        {a.label}
                        {isOurs && (
                          <span className="ml-1 text-[#D4FF28]">★</span>
                        )}
                      </div>
                      <div
                        className={`text-[11px] mt-0.5 font-normal ${
                          a.flavor === "webgpu"
                            ? "text-[#D4FF28]/80"
                            : "text-[#F2EEE1]/70/70"
                        }`}
                      >
                        {a.sublabel}
                      </div>
                    </button>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {SIZES.map((s, rowIdx) => (
              <tr
                key={s}
                className={
                  rowIdx % 2 === 0 ? "bg-[#2E0700]/40" : "bg-[#2E0700]/30"
                }
              >
                <th className="sticky left-0 bg-[#470B00]/80 border-b border-r border-[#5C1C4C]/40 p-0 text-left">
                  <button
                    onClick={() => runRow(s)}
                    disabled={busy !== null || !ready}
                    className="w-full h-full px-4 py-4 text-left hover:bg-[#5C1C4C]/30 transition disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <div className="font-bold text-[#F2EEE1] text-base">
                      2<sup>{s}</sup>
                    </div>
                    <div className="text-[11px] text-[#F2EEE1]/50 font-normal">
                      {(2 ** s).toLocaleString()} pts
                    </div>
                    {(() => {
                      const sp = speedupVsBbMt[s];
                      if (sp === null) return null;
                      const color =
                        sp >= 3
                          ? "text-[#D4FF28]"
                          : sp >= 1
                            ? "text-[#F2EEE1]/70"
                            : "text-red-400";
                      return (
                        <div
                          className={`text-[11px] mt-1 font-semibold ${color}`}
                        >
                          {sp.toFixed(2)}× vs bb-mt
                        </div>
                      );
                    })()}
                  </button>
                </th>
                {ALGOS.map((a) => {
                  const cell = grid[a.id][s];
                  const isWinner = rowWinner[s] === a.id;
                  const isOurs = a.id === "this";
                  return (
                    <td
                      key={a.id}
                      className={`border-b border-r border-[#5C1C4C]/40 px-4 py-3 align-top transition ${
                        isWinner
                          ? "ring-1 ring-[#D4FF28]/50 bg-[#D4FF28]/10"
                          : ""
                      } ${isOurs ? "bg-[#D4FF28]/5" : ""}`}
                    >
                      <CellView
                        cell={cell}
                        isOurs={isOurs}
                        isWinner={isWinner}
                        bbMtMs={
                          isOurs && grid["bb-mt"][s].status === "done"
                            ? (
                                grid["bb-mt"][s] as Extract<
                                  CellState,
                                  { status: "done" }
                                >
                              ).medianMs
                            : null
                        }
                      />
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="mt-4 flex flex-wrap gap-x-6 gap-y-2 text-xs text-[#F2EEE1]/50">
        <span>
          <span className="text-[#D4FF28]">●</span> WebGPU
        </span>
        <span>
          <span className="text-[#F2EEE1]/70">●</span> WASM
        </span>
        <span>
          <span className="text-[#D4FF28]">✓</span> result matches expected
        </span>
        <span>
          <span className="text-[#D4FF28]">▢</span> fastest in row
        </span>
      </div>

      <ProfileBreakdown profiles={profiles} />
    </div>
  );
};

// ---- profile breakdown table ----------------------------------------
//
// Renders the top-5 GPU stages, top-5 CPU phases, and the GPU readback
// decomposition for each N in SIZES. Pulls structured data from the
// `profiles` state populated by runCellAndCapture for the 'this' algo.

const fmtMs = (ms: number): string =>
  ms >= 100 ? ms.toFixed(1) : ms >= 10 ? ms.toFixed(2) : ms.toFixed(3);

const ProfileBreakdown: React.FC<{ profiles: ProfileSnapshots }> = ({
  profiles,
}) => {
  const populated = SIZES.filter((s) => (profiles[s]?.length ?? 0) > 0);
  if (populated.length === 0) {
    return (
      <div className="mt-6 text-xs text-[#F2EEE1]/40">
        Run the <span className="text-[#D4FF28]">This (WebGPU)</span> column
        or any of its cells to see the per-stage breakdown.
      </div>
    );
  }

  // Aggregation strategy: for each N, we have an array of ProfileCaptures
  // (one per timed run). We compute per-run aggregated values (e.g.
  // family sums for GPU, phase ms for CPU, readback fields), then take
  // the *median* of those values across runs. This smooths first-run
  // noise (clock ramp, instruction-cache cold) while still surfacing
  // sustained shifts from optimisations.

  // GPU per-pass: for each run, group entries by stage family
  // (everything before "[") and sum. Then median-per-family across runs.
  const gpuFamiliesMedian = (caps: ProfileCapture[]) => {
    const perRun = caps
      .filter((c) => c.profile !== null)
      .map((c) => {
        const m = new Map<string, number>();
        for (const e of c.profile!) {
          const family = e.label.split("[", 1)[0];
          m.set(family, (m.get(family) ?? 0) + e.ms);
        }
        return m;
      });
    if (perRun.length === 0) return [];
    const families = new Set<string>();
    for (const m of perRun) for (const k of m.keys()) families.add(k);
    return Array.from(families)
      .map((family) => ({
        family,
        ms: median(perRun.map((m) => m.get(family) ?? 0)),
      }))
      .sort((a, b) => b.ms - a.ms);
  };

  // CPU phases: per-run map { label -> ms }; median per label, sorted desc.
  const cpuPhasesMedian = (caps: ProfileCapture[]) => {
    const perRun = caps
      .filter((c) => c.cpu_phases !== undefined)
      .map((c) => {
        const m = new Map<string, number>();
        for (const p of c.cpu_phases!.phases) m.set(p.label, p.ms);
        return m;
      });
    if (perRun.length === 0) return [];
    const labels = new Set<string>();
    for (const m of perRun) for (const k of m.keys()) labels.add(k);
    return Array.from(labels)
      .map((label) => ({
        label,
        ms: median(perRun.map((m) => m.get(label) ?? 0)),
      }))
      .sort((a, b) => b.ms - a.ms);
  };

  // Readback decomposition: same fixed field set as before; median each.
  // Order is preserved to match the previous render (gpu_compute_wall
  // first, then breakdown, then totals).
  const readbackMedian = (caps: ProfileCapture[]) => {
    const rs = caps
      .map((c) => c.gpu_readback)
      .filter((r): r is NonNullable<ProfileCapture["gpu_readback"]> => r !== undefined);
    if (rs.length === 0) return [];
    const med = (vals: (number | undefined)[]): number | undefined => {
      const defined = vals.filter((v): v is number => v !== undefined);
      return defined.length > 0 ? median(defined) : undefined;
    };
    const rows: { label: string; ms: number; isTotal?: boolean }[] = [];
    const wall = med(rs.map((r) => r.gpu_compute_wall));
    if (wall !== undefined) rows.push({ label: "gpu_compute_wall", ms: wall, isTotal: true });
    const profiled = med(rs.map((r) => r.profiled_passes_sum));
    if (profiled !== undefined) rows.push({ label: "  profiled passes", ms: profiled });
    const untimed = med(rs.map((r) => r.untimestamped));
    if (untimed !== undefined) rows.push({ label: "  untimestamped", ms: untimed });
    const map = med(rs.map((r) => r.mapasync_overhead));
    if (map !== undefined) rows.push({ label: "mapasync_overhead", ms: map });
    const rb = med(rs.map((r) => r.readback_total));
    if (rb !== undefined) rows.push({ label: "readback_total", ms: rb });
    return rows;
  };

  const TOP = 5;

  // Pre-compute medianised maps per N (full, not just top-5). The row
  // labels come from the union of "top-5 per N" so the row set is stable
  // across N — every row label has a slot in every column, and a missing
  // value just renders as "—".
  const gpuMap: Record<number, Map<string, number>> = {};
  const cpuMap: Record<number, Map<string, number>> = {};
  const rbMap: Record<number, Map<string, number>> = {};
  // Denominators for percentages — gpu_compute_wall for GPU + readback,
  // cpu_phases.total_wall_ms for CPU. Median across runs.
  const gpuWall: Record<number, number> = {};
  const cpuWall: Record<number, number> = {};
  // Run-count per N — shown in the header so it's clear how many samples
  // contributed to the median.
  const runCountPerN: Record<number, number> = {};
  for (const s of SIZES) {
    const caps = profiles[s];
    if (!caps || caps.length === 0) continue;
    runCountPerN[s] = caps.length;
    const gSorted = gpuFamiliesMedian(caps);
    const cSorted = cpuPhasesMedian(caps);
    const rRows = readbackMedian(caps);
    gpuMap[s] = new Map(gSorted.map((r) => [r.family, r.ms]));
    cpuMap[s] = new Map(cSorted.map((r) => [r.label, r.ms]));
    rbMap[s] = new Map(rRows.map((r) => [r.label, r.ms]));
    const wall = rbMap[s].get("gpu_compute_wall");
    if (wall !== undefined) gpuWall[s] = wall;
    const cpuWalls = caps
      .map((c) => c.cpu_phases?.total_wall_ms)
      .filter((v): v is number => v !== undefined);
    if (cpuWalls.length > 0) cpuWall[s] = median(cpuWalls);
  }

  // Build the union of "top-N labels across all N values" for a section.
  // Sort the union by max ms across N descending — labels that ever spike
  // appear near the top, while consistently-small labels sink. Stable
  // ordering: ties broken by the label string.
  const unionTopLabels = (
    perN: Record<number, Map<string, number>>,
    topN: number,
  ): string[] => {
    const set = new Set<string>();
    for (const s of SIZES) {
      const m = perN[s];
      if (!m) continue;
      const sorted = Array.from(m.entries())
        .sort((a, b) => b[1] - a[1])
        .slice(0, topN)
        .map(([k]) => k);
      for (const l of sorted) set.add(l);
    }
    return Array.from(set).sort((a, b) => {
      const aMax = Math.max(...SIZES.map((s) => perN[s]?.get(a) ?? 0));
      const bMax = Math.max(...SIZES.map((s) => perN[s]?.get(b) ?? 0));
      if (bMax !== aMax) return bMax - aMax;
      return a.localeCompare(b);
    });
  };

  const gpuRowLabels = unionTopLabels(gpuMap, TOP);
  const cpuRowLabels = unionTopLabels(cpuMap, TOP);
  // Readback rows are a fixed decomposition (gpu_compute_wall first, then
  // its sub-components, then orthogonal totals). No top-N selection.
  const readbackRowLabels = [
    "gpu_compute_wall",
    "  profiled passes",
    "  untimestamped",
    "mapasync_overhead",
    "readback_total",
  ];

  // Cell renderer: ms in lime, % of denom in muted grey/parens. Right-aligned
  // so the eye scans the timing column regardless of label length.
  const fmtCell = (
    ms: number | undefined,
    denom: number | undefined,
  ): React.ReactNode => {
    if (ms === undefined) return <span className="text-[#F2EEE1]/30">—</span>;
    const pct = denom !== undefined && denom > 0 ? (ms / denom) * 100 : undefined;
    return (
      <div className="flex items-baseline justify-end gap-2">
        <span className="text-[#D4FF28] font-mono whitespace-nowrap">
          {fmtMs(ms)} ms
        </span>
        {pct !== undefined && (
          <span className="text-[#F2EEE1]/40 font-mono text-[10px] whitespace-nowrap">
            ({pct.toFixed(1)}%)
          </span>
        )}
      </div>
    );
  };

  // Render one section: a header row + one row per row label, with the
  // label in column 0 and per-N cells in the remaining columns. `denomFor`
  // is the per-N percentage denominator (gpu_compute_wall for GPU/readback,
  // total_wall_ms for CPU); pass () => undefined to suppress percentages.
  const renderSection = (
    title: string,
    rowLabels: string[],
    valueFor: (s: SizeExp, label: string) => number | undefined,
    denomFor: (s: SizeExp) => number | undefined,
    isTotalRow: (label: string) => boolean = () => false,
  ) => (
    <>
      <tr className="bg-[#5C1C4C]/20">
        <td
          colSpan={1 + SIZES.length}
          className="px-4 py-2 text-[11px] uppercase tracking-wider text-[#F2EEE1]/70 font-semibold"
        >
          {title}
        </td>
      </tr>
      {rowLabels.length === 0 && (
        <tr className="bg-[#2E0700]/40">
          <td
            colSpan={1 + SIZES.length}
            className="px-4 py-1 text-[11px] text-[#F2EEE1]/30 italic"
          >
            no data
          </td>
        </tr>
      )}
      {rowLabels.map((label, idx) => {
        const total = isTotalRow(label);
        return (
          <tr
            key={`${title}-${label}`}
            className={idx % 2 === 0 ? "bg-[#2E0700]/40" : "bg-[#2E0700]/30"}
          >
            <td
              className={`border-r border-[#5C1C4C]/30 px-3 py-1 align-top text-xs font-mono whitespace-nowrap ${total ? "text-[#F2EEE1] font-semibold" : "text-[#F2EEE1]/80"}`}
            >
              {label}
            </td>
            {SIZES.map((s) => (
              <td
                key={s}
                className="border-r border-[#5C1C4C]/30 px-3 py-1 align-top text-xs"
              >
                {fmtCell(valueFor(s, label), denomFor(s))}
              </td>
            ))}
          </tr>
        );
      })}
    </>
  );

  return (
    <div className="mt-6">
      <div className="text-[#F2EEE1]/70 text-sm font-semibold mb-2">
        WebGPU profile breakdown — union of top {TOP} stages per N
        <span className="text-[#F2EEE1]/40 font-normal ml-2 text-xs">
          (median across all timed runs per N — % of gpu_compute_wall for
          GPU/readback, % of cpu wall for CPU)
        </span>
      </div>
      <div className="overflow-x-auto rounded-xl border border-[#5C1C4C]/40 bg-[#2E0700]/60 backdrop-blur shadow-2xl shadow-black/40">
        <table className="w-full border-collapse text-xs">
          <thead>
            <tr>
              <th className="bg-[#470B00]/80 border-b border-r border-[#5C1C4C]/40 px-3 py-2 text-left text-[#F2EEE1]/60 font-medium uppercase tracking-wider text-[10px]">
                Stage
              </th>
              {SIZES.map((s) => (
                <th
                  key={s}
                  className="bg-[#470B00]/80 border-b border-r border-[#5C1C4C]/40 px-3 py-2 text-left text-[#F2EEE1]/80 font-bold"
                >
                  N=2<sup>{s}</sup>
                  {runCountPerN[s] !== undefined && (
                    <span className="ml-2 font-normal text-[10px] text-[#F2EEE1]/40">
                      n={runCountPerN[s]}
                    </span>
                  )}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {renderSection(
              "GPU compute (per-pass families)",
              gpuRowLabels,
              (s, label) => gpuMap[s]?.get(label),
              (s) => gpuWall[s],
            )}
            {renderSection(
              "CPU phases",
              cpuRowLabels,
              (s, label) => cpuMap[s]?.get(label),
              (s) => cpuWall[s],
            )}
            {renderSection(
              "GPU readback decomposition",
              readbackRowLabels,
              (s, label) => rbMap[s]?.get(label),
              (s) => gpuWall[s],
              (label) => label === "gpu_compute_wall",
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
};

interface CellViewProps {
  cell: CellState;
  isOurs: boolean;
  isWinner: boolean;
  bbMtMs: number | null;
}

const CellView: React.FC<CellViewProps> = ({ cell, isOurs, bbMtMs }) => {
  if (cell.status === "idle") {
    return <div className="text-[#F2EEE1]/40 text-sm font-mono">—</div>;
  }
  if (cell.status === "skipped") {
    return (
      <div className="text-[#F2EEE1]/40 text-xs font-mono italic">skipped</div>
    );
  }
  if (cell.status === "running") {
    return (
      <div className="flex items-center gap-2">
        <div className="w-3 h-3 border-t-2 border-[#D4FF28] rounded-full animate-spin" />
        <div className="text-[#D4FF28] text-xs font-mono">{cell.phase}</div>
      </div>
    );
  }
  if (cell.status === "error") {
    return (
      <div
        className="text-red-400 text-xs font-mono truncate max-w-[180px]"
        title={cell.message}
      >
        ✗ {cell.message.slice(0, 32)}
      </div>
    );
  }
  // done
  const speedup = isOurs && bbMtMs !== null ? bbMtMs / cell.medianMs : null;
  return (
    <div className="flex flex-col gap-0.5">
      <div className="flex items-baseline gap-2">
        <div
          className={`font-mono font-bold text-base ${
            isOurs ? "text-[#D4FF28]" : "text-[#F2EEE1]"
          }`}
        >
          {formatMs(cell.medianMs)}
        </div>
        <div className={cell.correct ? "text-[#D4FF28]" : "text-red-400"}>
          {cell.correct ? "✓" : "✗"}
        </div>
      </div>
      {cell.runsMs.length > 1 && cell.runsMs.length <= 5 && (
        <div className="text-[10px] text-[#F2EEE1]/50 font-mono">
          [{cell.runsMs.map((m) => m.toFixed(0)).join(", ")}]
        </div>
      )}
      {cell.runsMs.length > 5 && (
        <div className="text-[10px] text-[#F2EEE1]/50 font-mono">
          n={cell.runsMs.length} · min/max{" "}
          {Math.min(...cell.runsMs).toFixed(0)}/
          {Math.max(...cell.runsMs).toFixed(0)} ms
        </div>
      )}
      {speedup !== null && (
        <div
          className={`text-[11px] font-semibold ${
            speedup >= 3
              ? "text-[#D4FF28]"
              : speedup >= 1
                ? "text-[#F2EEE1]/70"
                : "text-red-400"
          }`}
        >
          {speedup.toFixed(2)}× vs bb-mt
        </div>
      )}
    </div>
  );
};

interface SrsPanelProps {
  srs: SrsState;
  onLoad: () => void;
}

const SrsPanel: React.FC<SrsPanelProps> = ({ srs, onLoad }) => {
  if (srs.status === "ready") {
    return (
      <div className="mb-4 px-4 py-3 rounded-xl border border-[#D4FF28]/40 bg-gradient-to-r from-[#D4FF28]/15 via-[#D4FF28]/8 to-transparent flex items-center gap-3 text-sm">
        <div className="relative flex h-2.5 w-2.5">
          <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-[#D4FF28] opacity-60" />
          <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-[#D4FF28]" />
        </div>
        <span className="text-[#D4FF28] font-semibold">SRS loaded</span>
        <span className="text-[#F2EEE1]/60 font-mono">
          2<sup>{Math.log2(srs.maxSize)}</sup> = {srs.maxSize.toLocaleString()}{" "}
          points · {formatBytes(srs.bytes)}
          {srs.loadMs > 0
            ? ` · parsed in ${(srs.loadMs / 1000).toFixed(1)}s`
            : ""}
        </span>
        <button
          onClick={onLoad}
          className="ml-auto text-xs text-[#F2EEE1]/50 hover:text-[#F2EEE1]/75 underline underline-offset-4"
        >
          reload
        </button>
      </div>
    );
  }

  if (srs.status === "loading") {
    const { progress, startedAt } = srs;
    const elapsed = ((performance.now() - startedAt) / 1000).toFixed(1);
    return (
      <div className="mb-4 px-4 py-4 rounded-xl border border-[#D4FF28]/25 bg-gradient-to-r from-[#D4FF28]/15 via-[#5C1C4C]/30 to-transparent">
        <div className="flex items-baseline gap-3 mb-3">
          <div className="w-3 h-3 border-t-2 border-[#D4FF28] rounded-full animate-spin" />
          <span className="text-[#D4FF28] font-semibold">
            Loading SRS · {phaseLabel(progress.phase)}
          </span>
          <span className="text-[#F2EEE1]/60 text-sm font-mono ml-auto">
            {progress.bytes ? `${formatBytes(progress.bytes)} · ` : ""}
            {elapsed}s
          </span>
        </div>
        <div className="h-2 rounded-full bg-[#5C1C4C]/30 overflow-hidden relative">
          <div
            className="h-full bg-gradient-to-r from-[#D4FF28] via-[#80336A] to-[#D4FF28] transition-all duration-200"
            style={{ width: `${progress.pct.toFixed(1)}%` }}
          />
          <div
            className="absolute inset-0 bg-gradient-to-r from-transparent via-white/10 to-transparent animate-pulse"
            style={{ width: `${progress.pct.toFixed(1)}%` }}
          />
        </div>
        <div className="mt-2 text-xs text-[#F2EEE1]/50 font-mono">
          {progress.pct.toFixed(1)}% — {phaseLabel(progress.phase)}
        </div>
      </div>
    );
  }

  if (srs.status === "error") {
    return (
      <div className="mb-4 px-4 py-3 rounded-xl border border-red-900/60 bg-red-950/30 flex items-center gap-3">
        <span className="text-red-400 font-semibold">Failed to load SRS</span>
        <span className="text-[#F2EEE1]/60 text-sm font-mono truncate max-w-[60%]">
          {srs.message}
        </span>
        <button
          onClick={onLoad}
          className="ml-auto px-3 py-1 rounded-md bg-red-900/40 hover:bg-red-900/60 text-red-200 text-sm border border-red-800 transition"
        >
          Retry
        </button>
      </div>
    );
  }

  // idle
  return (
    <div className="mb-4 px-5 py-4 rounded-xl border border-[#5C1C4C]/40 bg-gradient-to-r from-[#470B00]/60 via-[#470B00]/40 to-[#2E0700]/50 flex items-center gap-4">
      <button
        onClick={onLoad}
        className="px-5 py-2.5 rounded-lg bg-[#D4FF28] text-[#2E0700] font-bold shadow-lg shadow-[#D4FF28]/30 hover:shadow-[#D4FF28]/60 hover:brightness-110 hover:-translate-y-px active:translate-y-0 transition"
      >
        Load SRS
      </button>
      <div className="text-sm">
        <div className="text-[#F2EEE1]/90 font-medium">
          One-time load · 2<sup>20</sup> points and scalars
        </div>
        <div className="text-[#F2EEE1]/50 text-xs mt-0.5">
          Benchmark buttons unlock once parsing finishes (~5–15 s on a fast
          machine)
        </div>
      </div>
    </div>
  );
};
