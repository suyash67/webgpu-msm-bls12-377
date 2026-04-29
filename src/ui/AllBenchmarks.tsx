/* eslint-disable react-hooks/exhaustive-deps */
/* eslint-disable @typescript-eslint/no-explicit-any */
import React, { useEffect, useState } from "react";
import { Benchmark } from "./Benchmark";
import {
  bigIntToU32Array,
  bigIntsToBufferLE,
  generateRandomFields,
} from "../reference/webgpu/utils";
import { BigIntPoint, U32ArrayPoint } from "../reference/types";
import {
  wasm_compute_bl12_377_msm_buffer,
  wasm_compute_bls12_377_msm,
} from "../reference/reference";
import { compute_msm } from "../submission/submission";
import CSVExportButton from "./CSVExportButton";
import { TestCaseDropDown } from "./TestCaseDropDown";
import { PowersTestCase, TestCase, loadTestCase } from "../test-data/testCases";
import { Bn254Grid } from "./Bn254Grid";

type Curve = "bn254" | "bls12_377";

export const AllBenchmarks: React.FC = () => {
  const [curve, setCurve] = useState<Curve>("bn254");

  return (
    <div className="min-h-screen bg-gradient-to-b from-[#2E0700] via-[#2E0700] to-black text-[#F2EEE1]">
      <div className="max-w-[1400px] mx-auto px-6 pt-6 pb-16">
        <Header curve={curve} setCurve={setCurve} />
        {curve === "bn254" ? <Bn254Section /> : <Bls12377Section />}
      </div>
    </div>
  );
};

interface HeaderProps {
  curve: Curve;
  setCurve: (c: Curve) => void;
}

const Header: React.FC<HeaderProps> = ({ curve, setCurve }) => (
  <div className="mb-6">
    <div className="flex items-baseline gap-3">
      <h1 className="text-3xl font-bold tracking-tight bg-gradient-to-r from-[#D4FF28] via-[#F2EEE1] to-[#D4FF28] bg-clip-text text-transparent">
        MSM Benchmarks
      </h1>
      <span className="text-[#F2EEE1]/50 text-sm font-mono">
        {new Date().toISOString().slice(0, 10)}
      </span>
    </div>
    <div className="mt-4 flex gap-3">
      <CurveTile
        active={curve === "bn254"}
        title="BN254"
        subtitle="WebGPU MSM · headline benchmark"
        accent="lime"
        onClick={() => setCurve("bn254")}
      />
      <CurveTile
        active={curve === "bls12_377"}
        title="BLS12-377"
        subtitle="legacy ZPrize entry"
        accent="plum"
        onClick={() => setCurve("bls12_377")}
      />
    </div>
  </div>
);

interface CurveTileProps {
  active: boolean;
  title: string;
  subtitle: string;
  accent: "lime" | "plum";
  onClick: () => void;
}

const CurveTile: React.FC<CurveTileProps> = ({
  active,
  title,
  subtitle,
  accent,
  onClick,
}) => {
  const ringColor = accent === "lime" ? "ring-[#D4FF28]" : "ring-[#80336A]";
  const glowFrom =
    accent === "lime" ? "from-[#D4FF28]/15" : "from-[#80336A]/30";
  const glowTo = accent === "lime" ? "to-[#80336A]/15" : "to-[#5C1C4C]/20";
  const titleColor = accent === "lime" ? "text-[#D4FF28]" : "text-[#F2EEE1]";
  return (
    <button
      onClick={onClick}
      className={`relative group min-w-[220px] text-left px-5 py-4 rounded-xl border transition-all overflow-hidden ${
        active
          ? `border-transparent bg-gradient-to-br ${glowFrom} ${glowTo} ring-2 ${ringColor} shadow-lg`
          : "border-[#5C1C4C]/40 bg-[#470B00]/40 hover:bg-[#470B00]/70 hover:border-[#80336A]/50"
      }`}
    >
      <div
        className={`text-xl font-bold tracking-tight ${active ? titleColor : "text-[#F2EEE1]"}`}
      >
        {title}
      </div>
      <div className="text-xs text-[#F2EEE1]/60 mt-1">{subtitle}</div>
      {active && (
        <div className="absolute top-2 right-3 text-xs text-[#F2EEE1]/60 font-mono">
          active
        </div>
      )}
    </button>
  );
};

const Bn254Section: React.FC = () => (
  <div className="rounded-2xl border border-[#5C1C4C]/40 bg-[#470B00]/30 backdrop-blur-sm shadow-2xl shadow-black/40">
    <div className="px-6 pt-5 pb-2 border-b border-[#5C1C4C]/40">
      <h2 className="text-lg font-semibold text-[#F2EEE1]">
        BN254 head-to-head
      </h2>
      <p className="text-sm text-[#F2EEE1]/60 mt-1">
        Six implementations across five sizes. Click a column to benchmark one
        algorithm; click a row to benchmark one size.
      </p>
    </div>
    <Bn254Grid />
  </div>
);

const Bls12377Section: React.FC = () => {
  const initialDefaultInputSize = 2 ** 16;
  const [inputSize, setInputSize] = useState(initialDefaultInputSize);
  const [power, setPower] = useState<string>("2^0");
  const [inputSizeDisabled, setInputSizeDisabled] = useState(false);
  const [baseAffineBigIntPoints, setBaseAffineBigIntPoints] = useState<
    BigIntPoint[]
  >([]);
  const [bigIntScalars, setBigIntScalars] = useState<bigint[]>([]);
  const [, setU32Points] = useState<U32ArrayPoint[]>([]);
  const [, setU32Scalars] = useState<Uint32Array[]>([]);
  const [bufferPoints, setBufferPoints] = useState<Buffer>(Buffer.alloc(0));
  const [bufferScalars, setBufferScalars] = useState<Buffer>(Buffer.alloc(0));
  const [expectedResult, setExpectedResult] = useState<{
    x: bigint;
    y: bigint;
  } | null>(null);
  const [benchmarkResults, setBenchmarkResults] = useState<any[][]>([
    ["Curve", "InputSize", "MSM Func", "Time (MS)"],
  ]);
  const [, setComparisonResults] = useState<
    {
      x: bigint;
      y: bigint;
      timeMS: number;
      msmFunc: string;
      inputSize: number;
    }[]
  >([]);
  const [disabledBenchmark, setDisabledBenchmark] = useState<boolean>(false);

  const postResult = (
    result: { x: bigint; y: bigint },
    timeMS: number,
    msmFunc: string,
  ) => {
    const benchMarkResult = [
      "bls12_377",
      inputSizeDisabled ? power : inputSize,
      msmFunc,
      timeMS,
    ];
    setBenchmarkResults([...benchmarkResults, benchMarkResult]);
    setComparisonResults((prev) => [
      ...prev,
      { x: result.x, y: result.y, timeMS, msmFunc, inputSize },
    ]);
    if (msmFunc.includes("Wasm") || msmFunc.includes("WASM")) {
      setExpectedResult(result);
    }
  };

  const loadAndSetData = async (power: PowersTestCase) => {
    setInputSizeDisabled(true);
    setInputSize(0);
    setDisabledBenchmark(true);
    setPower(`2^${power}`);
    const testCase = await loadTestCase(power);
    setTestCaseData(testCase);
  };

  const setTestCaseData = async (testCase: TestCase) => {
    setBaseAffineBigIntPoints(testCase.baseAffinePoints);
    const newU32Points = testCase.baseAffinePoints.map((point) => ({
      x: bigIntToU32Array(point.x, 384),
      y: bigIntToU32Array(point.y, 384),
      z: bigIntToU32Array(point.z, 384),
    }));
    setU32Points(newU32Points);
    const xyArray: bigint[] = [];
    testCase.baseAffinePoints.map((point) => {
      xyArray.push(point.x);
      xyArray.push(point.y);
    });
    const pointsBufferLE = bigIntsToBufferLE(xyArray, 384);
    setBufferPoints(pointsBufferLE);
    setBigIntScalars(testCase.scalars);
    const newU32Scalars = testCase.scalars.map((scalar) =>
      bigIntToU32Array(scalar),
    );
    setU32Scalars(newU32Scalars);
    const scalarBuffer = bigIntsToBufferLE(testCase.scalars, 256);
    setBufferScalars(scalarBuffer);
    setExpectedResult(testCase.expectedResult);
    setDisabledBenchmark(false);
  };

  const useRandomInputs = () => {
    setDisabledBenchmark(true);
    setInputSizeDisabled(false);
    setExpectedResult(null);
    setInputSize(initialDefaultInputSize);
    setDisabledBenchmark(false);
  };

  useEffect(() => {
    async function generateBls12377Inputs() {
      const x = BigInt(
        "111871295567327857271108656266735188604298176728428155068227918632083036401841336689521497731900230387779623820740",
      );
      const y = BigInt(
        "76860045326390600098227152997486448974650822224305058012700629806287380625419427989664237630603922765089083164740",
      );
      const z = BigInt("1");
      const point: BigIntPoint = { x, y, z };
      const newPoints = Array(inputSize).fill(point);
      setBaseAffineBigIntPoints(newPoints);
      const newU32Points = newPoints.map((point) => ({
        x: bigIntToU32Array(point.x, 384),
        y: bigIntToU32Array(point.y, 384),
        z: bigIntToU32Array(point.z, 384),
      }));
      setU32Points(newU32Points);
      const xyArray: bigint[] = [];
      newPoints.map((point) => {
        xyArray.push(point.x);
        xyArray.push(point.y);
      });
      const pointsBufferLE = bigIntsToBufferLE(xyArray, 384);
      setBufferPoints(pointsBufferLE);
      const newScalars = generateRandomFields(inputSize);
      setBigIntScalars(newScalars);
      const newU32Scalars = newScalars.map((scalar) =>
        bigIntToU32Array(scalar),
      );
      setU32Scalars(newU32Scalars);
      const scalarBuffer = bigIntsToBufferLE(newScalars, 256);
      setBufferScalars(scalarBuffer);
    }
    generateBls12377Inputs();
    setComparisonResults([]);
    setExpectedResult(null);
  }, [inputSize]);

  return (
    <div className="rounded-2xl border border-[#5C1C4C]/40 bg-[#470B00]/30 backdrop-blur-sm shadow-2xl shadow-black/40 p-6">
      <div className="flex items-center gap-4 mb-4 flex-wrap">
        <div className="text-[#F2EEE1]/60 text-sm">Input Size:</div>
        <input
          type="text"
          className="w-28 bg-[#2E0700] border border-[#5C1C4C]/50 rounded-md px-3 py-1.5 text-[#F2EEE1] font-mono text-sm focus:outline-none focus:ring-2 focus:ring-[#D4FF28]/40 focus:border-[#D4FF28]"
          value={inputSize}
          disabled={inputSizeDisabled}
          onChange={(e) => setInputSize(parseInt(e.target.value))}
        />
        <TestCaseDropDown
          useRandomInputs={useRandomInputs}
          loadAndSetData={loadAndSetData}
        />
        <CSVExportButton data={benchmarkResults} filename={"msm-benchmark"} />
      </div>
      <div className="space-y-1 [&_.text-gray-800]:!text-[#F2EEE1] [&_button.bg-blue-500]:!bg-[#80336A] [&_button.bg-blue-500]:hover:!bg-[#5C1C4C] [&_hr]:!border-[#5C1C4C]/40">
        <Benchmark
          name={"Aleo Wasm: Single Thread"}
          disabled={disabledBenchmark}
          baseAffinePoints={baseAffineBigIntPoints}
          scalars={bigIntScalars}
          expectedResult={expectedResult}
          msmFunc={wasm_compute_bls12_377_msm}
          postResult={postResult}
        />
        <Benchmark
          name={"Aleo Wasm: Buffer Input"}
          disabled={disabledBenchmark}
          baseAffinePoints={bufferPoints}
          scalars={bufferScalars}
          expectedResult={expectedResult}
          msmFunc={wasm_compute_bl12_377_msm_buffer}
          postResult={postResult}
        />
        <Benchmark
          name={"Your MSM (BLS12-377)"}
          disabled={disabledBenchmark}
          baseAffinePoints={bufferPoints}
          scalars={bufferScalars}
          expectedResult={expectedResult}
          msmFunc={compute_msm}
          postResult={postResult}
          bold={true}
        />
      </div>
    </div>
  );
};
