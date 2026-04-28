import React, { useEffect, useState } from 'react';
import { Benchmark } from './Benchmark';
import { bigIntToU32Array, bigIntsToBufferLE, generateRandomFields } from '../reference/webgpu/utils';
import { BigIntPoint, U32ArrayPoint } from '../reference/types';
import {
  wasm_compute_bl12_377_msm_buffer,
  wasm_compute_bls12_377_msm,
  wasm_compute_bn254_msm,
  noble_compute_bn254_msm,
  wasm_compute_bn254_msm_bb_st,
  wasm_compute_bn254_msm_bb_mt,
} from '../reference/reference';
import { compute_msm, compute_bn254_msm, compute_atheonxyz_bn254_msm } from '../submission/submission';
import { Bn254DebugTraceButton } from './Bn254DebugTraceButton';
import { WarmBn254Benchmark } from './WarmBn254Benchmark';
import { RooflineBench } from './RooflineBench';
import CSVExportButton from './CSVExportButton';
import { TestCaseDropDown } from './TestCaseDropDown';
import { PowersTestCase, TestCase, loadTestCase } from '../test-data/testCases';
//import { full_benchmarks } from '../submission/miscellaneous/full_benchmarks'

type Curve = 'bls12_377' | 'bn254';

export const AllBenchmarks: React.FC = () => {
  const initialDefaultInputSize = 2 ** 16;
  const [curve, setCurve] = useState<Curve>('bls12_377');
  const [inputSize, setInputSize] = useState(initialDefaultInputSize);
  const [power, setPower] = useState<string>('2^0');
  const [inputSizeDisabled, setInputSizeDisabled] = useState(false);
  const [baseAffineBigIntPoints, setBaseAffineBigIntPoints] = useState<BigIntPoint[]>([]);
  const [bigIntScalars, setBigIntScalars] = useState<bigint[]>([]);
  // Setters are still called (legacy plumbing keeps state populated), but the
  // values themselves aren't read anywhere in this component.
  const [, setU32Points] = useState<U32ArrayPoint[]>([]);
  const [, setU32Scalars] = useState<Uint32Array[]>([]);
  const [bufferPoints, setBufferPoints] = useState<Buffer>(Buffer.alloc(0));
  const [bufferScalars, setBufferScalars] = useState<Buffer>(Buffer.alloc(0));
  const [expectedResult, setExpectedResult] = useState<{x: bigint, y: bigint} | null>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const [benchmarkResults, setBenchmarkResults] = useState<any[][]>([["Curve", "InputSize", "MSM Func", "Time (MS)"]]);
  const [comparisonResults, setComparisonResults] = useState<{ x: bigint, y: bigint, timeMS: number, msmFunc: string, inputSize: number }[]>([]);
  const [disabledBenchmark, setDisabledBenchmark] = useState<boolean>(false);

  const postResult = (result: {x: bigint, y: bigint}, timeMS: number, msmFunc: string) => {
    const benchMarkResult = [curve, inputSizeDisabled ? power : inputSize, msmFunc, timeMS];
    setBenchmarkResults([...benchmarkResults, benchMarkResult]);
    setComparisonResults([...comparisonResults, {x: result.x, y: result.y, timeMS, msmFunc, inputSize}]);
    if (msmFunc.includes('Wasm') || msmFunc.includes('WASM')) {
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
  }

  const setTestCaseData = async (testCase: TestCase) => {
    setBaseAffineBigIntPoints(testCase.baseAffinePoints);
    const newU32Points = testCase.baseAffinePoints.map((point) => {
      return {
        x: bigIntToU32Array(point.x, 384),
        y: bigIntToU32Array(point.y, 384),
        z: bigIntToU32Array(point.z, 384),
      }});
    setU32Points(newU32Points);

    const xyArray: bigint[] = [];
    testCase.baseAffinePoints.map((point) => {
      xyArray.push(point.x);
      xyArray.push(point.y);
    });
    const pointsBufferLE = bigIntsToBufferLE(xyArray, 384);
    setBufferPoints(pointsBufferLE);
    setBigIntScalars(testCase.scalars);
    const newU32Scalars = testCase.scalars.map((scalar) => bigIntToU32Array(scalar));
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
      // creating random points is slow, so for now use a single fixed base.
      const x = BigInt('111871295567327857271108656266735188604298176728428155068227918632083036401841336689521497731900230387779623820740');
      const y = BigInt('76860045326390600098227152997486448974650822224305058012700629806287380625419427989664237630603922765089083164740');
      const z = BigInt('1');
      const point: BigIntPoint = {x, y, z};
      const newPoints = Array(inputSize).fill(point);
      setBaseAffineBigIntPoints(newPoints);
      const newU32Points = newPoints.map((point) => {
        return {
          x: bigIntToU32Array(point.x, 384),
          y: bigIntToU32Array(point.y, 384),
          z: bigIntToU32Array(point.z, 384),
        }});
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
      const newU32Scalars = newScalars.map((scalar) => bigIntToU32Array(scalar));
      setU32Scalars(newU32Scalars);
      const scalarBuffer = bigIntsToBufferLE(newScalars, 256);
      setBufferScalars(scalarBuffer);
    }

    async function generateBn254Inputs() {
      // Fixtures live under public/test-data/bn254/ and contain random
      // linearly-independent points r_i*G, random Fr scalars, and a
      // precomputed expectedResult = sum(s_i * P_i). Generate new sizes with:
      //   node scripts/generate_bn254_fixture.mjs <N>
      // Browser-side generation was removed because it crashed on M4 at 2^16
      // and because repeated-generator inputs break bb's pippenger_unsafe.
      const url = `/test-data/bn254/fixture-${inputSize}.json`;
      let fixture: {
        points: { x: string; y: string }[];
        scalars: string[];
        expectedResult: { x: string; y: string };
      };
      try {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`fetch ${url} → ${res.status}`);
        fixture = await res.json();
      } catch (e) {
        console.error(
          `[bn254] no fixture for N=${inputSize} at ${url}. ` +
            `Generate with: node scripts/generate_bn254_fixture.mjs ${inputSize}`,
          e,
        );
        return;
      }

      const newPoints: BigIntPoint[] = fixture.points.map((p) => ({
        x: BigInt(p.x),
        y: BigInt(p.y),
        z: BigInt(1),
      }));
      const newScalars: bigint[] = fixture.scalars.map((s) => BigInt(s));

      setBaseAffineBigIntPoints(newPoints);
      const xyArray: bigint[] = [];
      newPoints.forEach((p) => {
        xyArray.push(p.x);
        xyArray.push(p.y);
      });
      setBufferPoints(bigIntsToBufferLE(xyArray, 256));

      setBigIntScalars(newScalars);
      setBufferScalars(bigIntsToBufferLE(newScalars, 256));

      setExpectedResult({
        x: BigInt(fixture.expectedResult.x),
        y: BigInt(fixture.expectedResult.y),
      });
    }

    if (curve === 'bls12_377') {
      generateBls12377Inputs();
    } else {
      generateBn254Inputs();
    }
    setComparisonResults([]);
    setExpectedResult(null);
  }, [inputSize, curve]);

  const curveButton = (target: Curve, label: string) => (
    <button
      key={target}
      onClick={() => {
        setCurve(target);
        setInputSizeDisabled(false);
        setInputSize(initialDefaultInputSize);
      }}
      className={`px-3 py-1 rounded-md border ${curve === target ? 'bg-blue-500 text-white border-blue-500' : 'bg-white text-gray-800 border-gray-300'}`}
    >
      {label}
    </button>
  );

  return (
    <div>
      <div className="flex items-center space-x-4 px-5 py-2">
        <div className="text-gray-800 font-semibold">Curve:</div>
        {curveButton('bls12_377', 'BLS12-377')}
        {curveButton('bn254', 'BN254')}
      </div>
      <div className="flex items-center space-x-4 px-5">
        <div className="text-gray-800">Input Size:</div>
        <input
          type="text"
          className="w-24 border border-gray-300 rounded-md px-2 py-1"
          value={inputSize}
          disabled={inputSizeDisabled}
          onChange={(e) => setInputSize(parseInt(e.target.value))}
        />
        {curve === 'bls12_377' && (
          <TestCaseDropDown useRandomInputs={useRandomInputs} loadAndSetData={loadAndSetData}/>
        )}
        <CSVExportButton data={benchmarkResults} filename={'msm-benchmark'} />
      </div>

      {curve === 'bls12_377' && (
        <>
          <Benchmark
            name={'Aleo Wasm: Single Thread'}
            disabled={disabledBenchmark}
            baseAffinePoints={baseAffineBigIntPoints}
            scalars={bigIntScalars}
            expectedResult={expectedResult}
            msmFunc={wasm_compute_bls12_377_msm}
            postResult={postResult}
          />
          <Benchmark
            name={'Aleo Wasm: Buffer Input'}
            disabled={disabledBenchmark}
            baseAffinePoints={bufferPoints}
            scalars={bufferScalars}
            expectedResult={expectedResult}
            msmFunc={wasm_compute_bl12_377_msm_buffer}
            postResult={postResult}
          />
          <Benchmark
            name={'Your MSM (BLS12-377)'}
            disabled={disabledBenchmark}
            baseAffinePoints={bufferPoints}
            scalars={bufferScalars}
            expectedResult={expectedResult}
            msmFunc={compute_msm}
            postResult={postResult}
            bold={true}
          />
        </>
      )}

      {curve === 'bn254' && (
        <>
          <Benchmark
            name={'Noble JS: BN254'}
            disabled={disabledBenchmark}
            baseAffinePoints={bufferPoints}
            scalars={bufferScalars}
            expectedResult={expectedResult}
            msmFunc={noble_compute_bn254_msm}
            postResult={postResult}
          />
          <Benchmark
            name={'ffjavascript Wasm: BN254'}
            disabled={disabledBenchmark}
            baseAffinePoints={bufferPoints}
            scalars={bufferScalars}
            expectedResult={expectedResult}
            msmFunc={wasm_compute_bn254_msm}
            postResult={postResult}
          />
          <Benchmark
            name={'Barretenberg Wasm: BN254 (single-thread)'}
            disabled={disabledBenchmark}
            baseAffinePoints={bufferPoints}
            scalars={bufferScalars}
            expectedResult={expectedResult}
            msmFunc={wasm_compute_bn254_msm_bb_st}
            postResult={postResult}
          />
          <Benchmark
            name={'Barretenberg Wasm: BN254 (multi-thread)'}
            disabled={disabledBenchmark}
            baseAffinePoints={bufferPoints}
            scalars={bufferScalars}
            expectedResult={expectedResult}
            msmFunc={wasm_compute_bn254_msm_bb_mt}
            postResult={postResult}
          />
          <Benchmark
            name={'Your MSM (BN254)'}
            disabled={disabledBenchmark}
            baseAffinePoints={bufferPoints}
            scalars={bufferScalars}
            expectedResult={expectedResult}
            msmFunc={compute_bn254_msm}
            postResult={postResult}
            bold={true}
          />
          <Benchmark
            name={'Atheonxyz WebGPU MSM (BN254) — jolt-gpu PR#5 port'}
            disabled={disabledBenchmark}
            baseAffinePoints={bufferPoints}
            scalars={bufferScalars}
            expectedResult={expectedResult}
            msmFunc={compute_atheonxyz_bn254_msm}
            postResult={postResult}
          />
          <Bn254DebugTraceButton
            bufferPoints={bufferPoints}
            bufferScalars={bufferScalars}
            disabled={disabledBenchmark}
          />
          <WarmBn254Benchmark
            bufferPoints={bufferPoints}
            bufferScalars={bufferScalars}
            expectedResult={expectedResult}
            disabled={disabledBenchmark}
            postResult={postResult}
          />
          <RooflineBench
            bufferPoints={bufferPoints}
            bufferScalars={bufferScalars}
            disabled={disabledBenchmark}
          />
        </>
      )}
    </div>
  )
};
