import { useMemo, useState } from 'react';
import { CheckCircle2, AlertTriangle, Info } from 'lucide-react';
import { DEMO_MODE } from '../physics/demoMode';
import { evaluateMorseF, evaluateMorseU } from '../physics/pmfMorse';
import type { AnalysisConfig, FullAnalysisResult } from '../physics/types';
import { MathFormula } from './MathFormula';
import {
  ScientificLineChart,
  type LineSeries,
  type ScatterSeries,
  type VerticalMarker,
} from './ScientificChart';

interface PotentialsViewProps {
  analysis: FullAnalysisResult;
  config: AnalysisConfig;
  onUpdateConfig: (partial: Partial<AnalysisConfig>) => void;
}

type FocusMode = 'overview' | 'si3' | 'si4' | 'sisi' | 'cc';

interface LlmTuneResponse {
  model: string;
  reasoningSummary: string;
  cutoffs: {
    rCutCcA: number;
    rCutSicA: number;
    rCutSisiA: number;
    cutoffSwitchDA: number;
    si3BucklingDzA: number;
  };
  pairRecommendations: {
    cc: { r0A: number; DeEv: number; kEvA2: number; rationale: string };
    sic3: { r0A: number; DeEv: number; kEvA2: number; rationale: string };
    sic4: { r0A: number; DeEv: number; kEvA2: number; rationale: string };
    sisi: { r0A: number; DeEv: number; kEvA2: number; rationale: string };
  };
}

export function PotentialsView({
  analysis,
  config,
  onUpdateConfig,
}: PotentialsViewProps) {
  const [focus, setFocus] = useState<FocusMode>('overview');
  const [showDsm, setShowDsm] = useState(true);
  const [showNnp, setShowNnp] = useState(true);
  const [showBondOrder, setShowBondOrder] = useState(true);
  const [showPmfPoints, setShowPmfPoints] = useState(true);

  // LLM Framework Parameter Tuner state
  const [objectiveNote, setObjectiveNote] = useState('');
  const [tuningLoading, setTuningLoading] = useState(false);
  const [tuningError, setTuningError] = useState<string | null>(null);
  const [tunedResult, setTunedResult] = useState<LlmTuneResponse | null>(null);
  const [justApplied, setJustApplied] = useState(false);

  const {
    ccPmf,
    sicAllPmf,
    sic3Pmf,
    sic4Pmf,
    sisiPmf,
    scoreMatching,
    neuralPotential,
    bondOrder,
    kbtEffEv,
    tEffK,
    calibration,
    summaryCounts,
  } = analysis;

  const rGrid = useMemo(() => {
    const pts: number[] = [];
    const rMax = focus === 'sisi' || focus === 'overview' ? 2.85 : 2.32;
    for (let r = 1.08; r <= rMax; r += 0.015) pts.push(r);
    return pts;
  }, [focus]);

  const xDomain = useMemo<[number, number]>(
    () => (focus === 'sisi' ? [1.85, 2.85] : focus === 'overview' ? [1.1, 2.75] : [1.1, 2.3]),
    [focus]
  );

  const { uLines, uScatters, fLines, vMarkers } = useMemo(() => {
    const uL: LineSeries[] = [];
    const uS: ScatterSeries[] = [];
    const fL: LineSeries[] = [];
    const vm: VerticalMarker[] = [];

    const addMorsePair = (
      id: string,
      label: string,
      pmf: typeof ccPmf,
      color: string,
      width = 2.2
    ) => {
      uL.push({
        id: `u-${id}`,
        label: `${label} Morse`,
        color,
        strokeWidth: width,
        points: rGrid.map((r) => ({
          x: r,
          y: evaluateMorseU(r, pmf.morse.r0, pmf.morse.De, pmf.morse.a),
        })),
      });
      fL.push({
        id: `f-${id}`,
        label: `${label} F(r)`,
        color,
        strokeWidth: width,
        points: rGrid.map((r) => ({
          x: r,
          y: evaluateMorseF(r, pmf.morse.r0, pmf.morse.De, pmf.morse.a),
        })),
      });
      if (showPmfPoints) {
        uS.push({
          id: `pmf-${id}`,
          label: `${label} PMF`,
          color,
          points: pmf.points
            .filter((p) => p.uPmf !== null)
            .map((p) => ({ x: p.r, y: p.uPmf as number })),
        });
      }
      vm.push({
        x: pmf.morse.r0,
        label: `r₀(${label})=${pmf.morse.r0.toFixed(2)}Å`,
        color,
      });
    };

    if (focus === 'overview') {
      addMorsePair('cc', 'C–C', ccPmf, '#1E3A5F');
      addMorsePair('sic3', 'Si@C3', sic3Pmf, '#B4690E');
      addMorsePair('sic4', 'Si@C4', sic4Pmf, '#0F766E', 1.8);
      addMorsePair('sisi', 'Si–Si', sisiPmf, '#A04020', 1.8);
      if (showNnp) {
        uL.push({
          id: 'u-nnp-sic',
          label: 'Si–C BP-NNP',
          color: '#1A1A1A',
          dashed: true,
          strokeWidth: 2.0,
          points: neuralPotential.sicCurve.points.map((p) => ({ x: p.r, y: p.uNnp })),
        });
        fL.push({
          id: 'f-nnp-sic',
          label: 'Si–C BP-NNP',
          color: '#1A1A1A',
          dashed: true,
          strokeWidth: 2.0,
          points: neuralPotential.sicCurve.points.map((p) => ({ x: p.r, y: p.fNnp })),
        });
      }
      if (showDsm) {
        uL.push({
          id: 'u-dsm-sic',
          label: 'Si–C Score-Match',
          color: '#6D3B8E',
          dashed: true,
          strokeWidth: 1.7,
          points: scoreMatching.sic.points.map((p) => ({ x: p.r, y: p.uDsm })),
        });
        fL.push({
          id: 'f-dsm-sic',
          label: 'Si–C Score-Match',
          color: '#6D3B8E',
          dashed: true,
          strokeWidth: 1.7,
          points: scoreMatching.sic.points.map((p) => ({ x: p.r, y: p.fDsm })),
        });
      }
      if (showBondOrder) {
        uL.push({
          id: 'u-abop-sic',
          label: 'Erhart–Albe ABOP Si–C',
          color: '#3B6E8C',
          dashed: true,
          strokeWidth: 1.5,
          points: bondOrder.diatomSic.map((p) => ({ x: p.r, y: p.u })),
        });
        fL.push({
          id: 'f-abop-sic',
          label: 'Erhart–Albe ABOP Si–C',
          color: '#3B6E8C',
          dashed: true,
          strokeWidth: 1.5,
          points: bondOrder.diatomSic.map((p) => ({ x: p.r, y: p.f })),
        });
      }
    } else if (focus === 'si3') {
      addMorsePair('sic3', 'Si@C3', sic3Pmf, '#B4690E');
      if (showNnp) {
        uL.push({
          id: 'u-nnp-sic',
          label: 'Si–C BP-NNP',
          color: '#1A1A1A',
          dashed: true,
          strokeWidth: 2.0,
          points: neuralPotential.sicCurve.points.map((p) => ({ x: p.r, y: p.uNnp })),
        });
        fL.push({
          id: 'f-nnp-sic',
          label: 'Si–C BP-NNP',
          color: '#1A1A1A',
          dashed: true,
          strokeWidth: 2.0,
          points: neuralPotential.sicCurve.points.map((p) => ({ x: p.r, y: p.fNnp })),
        });
      }
      if (showDsm) {
        uL.push({
          id: 'u-dsm-sic',
          label: 'Si–C Score-Match',
          color: '#6D3B8E',
          dashed: true,
          strokeWidth: 1.7,
          points: scoreMatching.sic.points.map((p) => ({ x: p.r, y: p.uDsm })),
        });
        fL.push({
          id: 'f-dsm-sic',
          label: 'Si–C Score-Match',
          color: '#6D3B8E',
          dashed: true,
          strokeWidth: 1.7,
          points: scoreMatching.sic.points.map((p) => ({ x: p.r, y: p.fDsm })),
        });
      }
    } else if (focus === 'si4') {
      addMorsePair('sic4', 'Si@C4', sic4Pmf, '#0F766E');
      addMorsePair('sicall', 'Si–C All', sicAllPmf, '#B4690E', 1.6);
      if (showBondOrder) {
        uL.push({
          id: 'u-abop-sic4',
          label: 'Erhart–Albe ABOP Si–C',
          color: '#3B6E8C',
          dashed: true,
          strokeWidth: 1.6,
          points: bondOrder.diatomSic.map((p) => ({ x: p.r, y: p.u })),
        });
        fL.push({
          id: 'f-abop-sic4',
          label: 'Erhart–Albe ABOP Si–C',
          color: '#3B6E8C',
          dashed: true,
          strokeWidth: 1.6,
          points: bondOrder.diatomSic.map((p) => ({ x: p.r, y: p.f })),
        });
      }
    } else if (focus === 'sisi') {
      addMorsePair('sisi', 'Si–Si', sisiPmf, '#A04020');
      if (showBondOrder) {
        uL.push({
          id: 'u-abop-sisi',
          label: 'Erhart–Albe ABOP Si–Si',
          color: '#1A1A1A',
          dashed: true,
          strokeWidth: 1.8,
          points: bondOrder.diatomSisi.map((p) => ({ x: p.r, y: p.u })),
        });
        fL.push({
          id: 'f-abop-sisi',
          label: 'Erhart–Albe ABOP Si–Si',
          color: '#1A1A1A',
          dashed: true,
          strokeWidth: 1.8,
          points: bondOrder.diatomSisi.map((p) => ({ x: p.r, y: p.f })),
        });
      }
    } else {
      addMorsePair('cc', 'C–C', ccPmf, '#1E3A5F');
      if (showNnp) {
        uL.push({
          id: 'u-nnp-cc',
          label: 'C–C BP-NNP',
          color: '#1A1A1A',
          dashed: true,
          strokeWidth: 2.0,
          points: neuralPotential.ccCurve.points.map((p) => ({ x: p.r, y: p.uNnp })),
        });
        fL.push({
          id: 'f-nnp-cc',
          label: 'C–C BP-NNP',
          color: '#1A1A1A',
          dashed: true,
          strokeWidth: 2.0,
          points: neuralPotential.ccCurve.points.map((p) => ({ x: p.r, y: p.fNnp })),
        });
      }
      if (showDsm) {
        uL.push({
          id: 'u-dsm-cc',
          label: 'C–C Score-Match',
          color: '#6D3B8E',
          dashed: true,
          strokeWidth: 1.7,
          points: scoreMatching.cc.points.map((p) => ({ x: p.r, y: p.uDsm })),
        });
        fL.push({
          id: 'f-dsm-cc',
          label: 'C–C Score-Match',
          color: '#6D3B8E',
          dashed: true,
          strokeWidth: 1.7,
          points: scoreMatching.cc.points.map((p) => ({ x: p.r, y: p.fDsm })),
        });
      }
      if (showBondOrder) {
        uL.push({
          id: 'u-lb-cc',
          label: 'Lindsay–Broido (2010) C–C',
          color: '#0F766E',
          dashed: true,
          strokeWidth: 1.6,
          points: bondOrder.diatomCc.map((p) => ({ x: p.r, y: p.u })),
        });
        fL.push({
          id: 'f-lb-cc',
          label: 'Lindsay–Broido (2010) C–C',
          color: '#0F766E',
          dashed: true,
          strokeWidth: 1.6,
          points: bondOrder.diatomCc.map((p) => ({ x: p.r, y: p.f })),
        });
      }
    }

    return { uLines: uL, uScatters: uS, fLines: fL, vMarkers: vm };
  }, [
    focus,
    showDsm,
    showNnp,
    showBondOrder,
    showPmfPoints,
    ccPmf,
    sicAllPmf,
    sic3Pmf,
    sic4Pmf,
    sisiPmf,
    scoreMatching,
    neuralPotential,
    bondOrder,
    rGrid,
  ]);

  // BP-NNP Parity Scatter & Loss Curves
  const nnpLossLines: LineSeries[] = useMemo(
    () => [
      {
        id: 'nnp-loss',
        label: 'Force MSE Loss',
        color: '#1E3A5F',
        strokeWidth: 2.0,
        points: neuralPotential.epochs.map((e) => ({ x: e.epoch, y: e.loss })),
      },
    ],
    [neuralPotential.epochs]
  );

  const nnpParityScatters: ScatterSeries[] = useMemo(
    () => [
      {
        id: 'parity-c',
        label: 'C Atoms',
        color: '#1E3A5F',
        points: neuralPotential.paritySample
          .filter((p) => p.species === 0)
          .map((p) => ({ x: p.targetForce, y: p.predForce })),
      },
      {
        id: 'parity-si',
        label: 'Si Dopants',
        color: '#B4690E',
        points: neuralPotential.paritySample
          .filter((p) => p.species === 1)
          .map((p) => ({ x: p.targetForce, y: p.predForce })),
      },
    ],
    [neuralPotential.paritySample]
  );

  const parityIdealLine: LineSeries[] = useMemo(
    () => [
      {
        id: 'parity-ideal',
        label: 'y = x Ideal',
        color: '#6E6E6E',
        dashed: true,
        strokeWidth: 1.4,
        points: [
          { x: -10, y: -10 },
          { x: 10, y: 10 },
        ],
      },
    ],
    []
  );

  // Graphene Cohesive Energy Curve comparing Lindsay-Broido 2010 vs Erhart-Albe 2005 ABOP
  const bopComparisonLines: LineSeries[] = useMemo(
    () => [
      {
        id: 'lb2010',
        label: `Lindsay–Broido (2010) sp² · r₀=${bondOrder.grapheneLb2010R0A.toFixed(3)}Å`,
        color: '#0F766E',
        strokeWidth: 2.2,
        points: bondOrder.grapheneLb2010CohVsR.map((p) => ({ x: p.r, y: p.ecohPerAtom })),
      },
      {
        id: 'abop2005',
        label: `Erhart–Albe (2005) ABOP · r₀=${bondOrder.grapheneAbop2005R0A.toFixed(3)}Å`,
        color: '#1E3A5F',
        dashed: true,
        strokeWidth: 2.0,
        points: bondOrder.grapheneAbop2005CohVsR.map((p) => ({ x: p.r, y: p.ecohPerAtom })),
      },
    ],
    [bondOrder]
  );

  const handleRunLlmTune = async () => {
    setTuningLoading(true);
    setTuningError(null);
    setJustApplied(false);

    try {
      const response = await fetch('/api/tune-parameters', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          summaryCounts: {
            frames: summaryCounts.frames,
            totalC: summaryCounts.totalC,
            totalSi: summaryCounts.totalSi,
            si3Count: summaryCounts.si3Count,
            si4Count: summaryCounts.si4Count,
            siSiPairCount: summaryCounts.siSiPairCount,
            edgeMaskedPct: summaryCounts.edgeMaskedPct,
          },
          valleys: {
            ccValleyA: calibration.ccShell.valleyCenterA,
            sicValleyA: calibration.sicShell.valleyCenterA,
            sisiValleyA: calibration.sisiShell.valleyCenterA,
            ccPeakA: calibration.ccShell.firstPeakA,
            sicPeakA: calibration.sicShell.firstPeakA,
          },
          currentCutoffs: {
            rCutCcA: analysis.effectiveRCutCcA,
            rCutSicA: analysis.effectiveRCutSicA,
            rCutSisiA: analysis.effectiveRCutSisiA,
            cutoffSwitchDA: config.cutoffSwitchDA,
            si3BucklingDzA: config.si3BucklingDzA,
          },
          observedMorse: {
            ccR0: ccPmf.morse.r0,
            ccK: ccPmf.morse.k,
            sic3R0: sic3Pmf.morse.r0,
            sic3K: sic3Pmf.morse.k,
            sic4R0: sic4Pmf.morse.r0,
            sic4K: sic4Pmf.morse.k,
            sisiR0: sisiPmf.morse.r0,
            sisiK: sisiPmf.morse.k,
          },
          objectiveNote: objectiveNote.trim() || undefined,
        }),
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data?.error || `HTTP ${response.status}`);
      }

      setTunedResult(data as LlmTuneResponse);
    } catch (err) {
      setTuningError(
        err instanceof Error ? err.message : 'Unable to reach LLM parameter tuning service.'
      );
    } finally {
      setTuningLoading(false);
    }
  };

  const handleApplyTuned = () => {
    if (!tunedResult) return;
    onUpdateConfig({
      cutoffStrategy: 'custom',
      rCutCcA: tunedResult.cutoffs.rCutCcA,
      rCutSicA: tunedResult.cutoffs.rCutSicA,
      rCutSisiA: tunedResult.cutoffs.rCutSisiA,
      cutoffSwitchDA: tunedResult.cutoffs.cutoffSwitchDA,
      si3BucklingDzA: tunedResult.cutoffs.si3BucklingDzA,
      applySi3BucklingCorrection: true,
      llmPriors: {
        ccDeEv: tunedResult.pairRecommendations.cc.DeEv,
        sic3DeEv: tunedResult.pairRecommendations.sic3.DeEv,
        sic4DeEv: tunedResult.pairRecommendations.sic4.DeEv,
        sisiDeEv: tunedResult.pairRecommendations.sisi.DeEv,
        reasoningSummary: tunedResult.reasoningSummary,
        appliedAtIso: new Date().toISOString(),
      },
    });
    setJustApplied(true);
  };

  const parameterRows = [
    {
      pair: 'C–C Bulk Graphene',
      method: 'Method A · PMF Morse',
      r0: ccPmf.morse.r0,
      De: ccPmf.morse.De,
      a: ccPmf.morse.a,
      k: ccPmf.morse.k,
      r2: `R²=${ccPmf.morse.rSquared.toFixed(3)}`,
      accent: 'text-blue-700',
    },
    {
      pair: config.applySi3BucklingCorrection ? 'Si@C3 (3-Fold, 3D)' : 'Si@C3 (3-Fold, 2D)',
      method: 'Method A · PMF Morse',
      r0: sic3Pmf.morse.r0,
      De: sic3Pmf.morse.De,
      a: sic3Pmf.morse.a,
      k: sic3Pmf.morse.k,
      r2: `R²=${sic3Pmf.morse.rSquared.toFixed(3)}`,
      accent: 'text-amber-700',
    },
    {
      pair: 'Si@C4 (4-Fold Planar)',
      method: 'Method A · PMF Morse',
      r0: sic4Pmf.morse.r0,
      De: sic4Pmf.morse.De,
      a: sic4Pmf.morse.a,
      k: sic4Pmf.morse.k,
      r2: `R²=${sic4Pmf.morse.rSquared.toFixed(3)}`,
      accent: 'text-teal-700',
    },
    {
      pair: 'Si–Si Pairing / Dimers',
      method: 'Method A · PMF Morse',
      r0: sisiPmf.morse.r0,
      De: sisiPmf.morse.De,
      a: sisiPmf.morse.a,
      k: sisiPmf.morse.k,
      r2: `N=${sisiPmf.morse.sampleCount} · R²=${sisiPmf.morse.rSquared.toFixed(2)}`,
      accent: 'text-rose-700',
    },
    {
      pair: 'C–C / Si–C (Many-Body)',
      method: 'Method B · Score Match',
      r0: scoreMatching.sic.r0,
      De: null,
      a: null,
      k: scoreMatching.sic.k,
      r2: '11-RBF DSM',
      accent: 'text-violet-700',
    },
    {
      pair: 'C–C (Embedded 3-Fold)',
      method: 'Method C · BP-NNP MLP',
      r0: neuralPotential.ccCurve.r0,
      De: null,
      a: null,
      k: neuralPotential.ccCurve.k,
      r2: '14→20→12→1',
      accent: 'text-slate-900',
    },
    {
      pair: 'Si–C (Embedded 3-Fold)',
      method: 'Method C · BP-NNP MLP',
      r0: neuralPotential.sicCurve.r0,
      De: null,
      a: null,
      k: neuralPotential.sicCurve.k,
      r2: `RMSE=${neuralPotential.forceRmseEvA.toFixed(2)}`,
      accent: 'text-slate-900',
    },
    {
      pair: 'Graphene C–C (sp² Opt.)',
      method: 'Lindsay & Broido (2010)',
      r0: bondOrder.grapheneLb2010R0A,
      De: Math.abs(bondOrder.grapheneLb2010EcohEv),
      a: null,
      k: bondOrder.ccLb2010StiffnessEvA2,
      r2: 'B=430, h=-0.93',
      accent: 'text-teal-700',
    },
    {
      pair: 'Si–C / Si–Si ABOP',
      method: 'Erhart & Albe (2005)',
      r0: bondOrder.sisiAbopR0A,
      De: bondOrder.sisiAbopDeEv,
      a: null,
      k: bondOrder.sisiAbopStiffnessEvA2,
      r2: `SiC=${bondOrder.sic4DEqA.toFixed(2)}Å`,
      accent: 'text-indigo-700',
    },
  ];

  return (
    <div className="grid grid-cols-1 items-start gap-x-10 gap-y-8 lg:grid-cols-[300px_minmax(0,1fr)]">
      {/* Left Physics Parameter Controls */}
      <aside className="flex flex-col gap-7 lg:border-r lg:border-slate-200 lg:pr-8">
        <section className="border-t pt-4 border-slate-900">
          <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
            Bond Pair &amp; Model Overlays
          </h2>
          <div className="mt-2.5 grid grid-cols-2 gap-1.5">
            {(
              [
                ['overview', 'All Pairs'],
                ['si3', 'Si@C3 (3-Fold)'],
                ['si4', 'Si@C4 (4-Fold)'],
                ['sisi', 'Si–Si Pairs'],
                ['cc', 'C–C Bulk'],
              ] as [FocusMode, string][]
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setFocus(id)}
                className={`border-l-2 py-1.5 pl-3 pr-2 text-left text-xs font-medium transition-colors ${
                  focus === id
                    ? 'border-blue-600 bg-blue-50/60 text-blue-800'
                    : 'border-transparent bg-transparent text-slate-600 hover:border-slate-300 hover:bg-slate-50'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="mt-3 space-y-2 border-t border-slate-100 pt-3 text-xs text-slate-700">
            <label className="flex cursor-pointer items-center justify-between">
              <span>Boltzmann U_PMF(r) Data Points</span>
              <input
                type="checkbox"
                checked={showPmfPoints}
                onChange={(e) => setShowPmfPoints(e.target.checked)}
              />
            </label>
            <label className="flex cursor-pointer items-center justify-between">
              <span>Overlay BP-NNP (Neural Net)</span>
              <input
                type="checkbox"
                checked={showNnp}
                onChange={(e) => setShowNnp(e.target.checked)}
              />
            </label>
            <label className="flex cursor-pointer items-center justify-between">
              <span>Overlay Score Matching (RBF)</span>
              <input
                type="checkbox"
                checked={showDsm}
                onChange={(e) => setShowDsm(e.target.checked)}
              />
            </label>
            <label className="flex cursor-pointer items-center justify-between">
              <span>Overlay LB2010 / EA2005 ABOP</span>
              <input
                type="checkbox"
                checked={showBondOrder}
                onChange={(e) => setShowBondOrder(e.target.checked)}
              />
            </label>
          </div>
        </section>

        {/* Effective E-Beam Temperature & Buckling Calibration */}
        <section className="border-t pt-4 border-slate-900">
          <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
            Thermodynamic &amp; 3D De-Projection
          </h2>

          <div className="mt-3 grid grid-cols-2 gap-2">
            <div className="border-l pl-3 py-0.5 border-slate-300">
              <div className="text-[10px] uppercase tracking-wider text-slate-500">k_B T_eff</div>
              <div className="mt-0.5 font-mono text-lg text-slate-900 tabular-nums">
                {kbtEffEv.toFixed(3)}
                <span className="ml-1 text-[10px] font-normal text-slate-500">eV</span>
              </div>
            </div>
            <div className="border-l pl-3 py-0.5 border-slate-300">
              <div className="text-[10px] uppercase tracking-wider text-slate-500">Effective T</div>
              <div className="mt-0.5 font-mono text-lg text-slate-900 tabular-nums">
                {Math.round(tEffK)}
                <span className="ml-1 text-[10px] font-normal text-slate-500">K</span>
              </div>
            </div>
          </div>

          <div className="mt-3.5 space-y-3">
            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="ref-kcc-slider" className="text-slate-600">
                  Reference C–C Stiffness (k_CC)
                </label>
                <span className="font-mono font-medium text-slate-900 tabular-nums">
                  {config.refCcStiffnessEvA2.toFixed(1)} eV/Å²
                </span>
              </div>
              <input
                id="ref-kcc-slider"
                type="range"
                min={34}
                max={48}
                step={0.5}
                value={config.refCcStiffnessEvA2}
                onChange={(e) => onUpdateConfig({ refCcStiffnessEvA2: Number(e.target.value) })}
                className="mt-1 w-full"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="loc-noise-slider" className="text-slate-600">
                  STEM Localization Noise (σ_loc)
                </label>
                <span className="font-mono font-medium text-slate-900 tabular-nums">
                  {config.locNoiseSigmaA.toFixed(3)} Å
                </span>
              </div>
              <input
                id="loc-noise-slider"
                type="range"
                min={0}
                max={0.07}
                step={0.005}
                value={config.locNoiseSigmaA}
                onChange={(e) => onUpdateConfig({ locNoiseSigmaA: Number(e.target.value) })}
                className="mt-1 w-full"
              />
            </div>

            <div className="border-t border-slate-100 pt-3">
              <label className="flex cursor-pointer items-center justify-between text-xs font-medium text-slate-800">
                <span>Si@C3 Out-of-Plane De-Projection</span>
                <input
                  type="checkbox"
                  checked={config.applySi3BucklingCorrection}
                  onChange={(e) =>
                    onUpdateConfig({ applySi3BucklingCorrection: e.target.checked })
                  }
                />
              </label>

              {config.applySi3BucklingCorrection && (
                <div className="mt-2">
                  <div className="flex justify-between text-xs">
                    <label htmlFor="buckling-dz-slider" className="text-slate-600">
                      Out-of-Plane Buckling (Δz)
                    </label>
                    <span className="font-mono font-medium text-amber-700 tabular-nums">
                      {config.si3BucklingDzA.toFixed(2)} Å
                    </span>
                  </div>
                  <input
                    id="buckling-dz-slider"
                    type="range"
                    min={0.3}
                    max={0.95}
                    step={0.05}
                    value={config.si3BucklingDzA}
                    onChange={(e) => onUpdateConfig({ si3BucklingDzA: Number(e.target.value) })}
                    className="mt-1 w-full"
                  />
                </div>
              )}
            </div>
          </div>
        </section>

        {/* LaTeX Physical Theory Guide */}
        <section className="border-l pl-4 py-1 border-slate-300">
          <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
            Theoretical Force-Field Equations
          </h2>
          <div className="mt-2 space-y-2 text-[11px] text-slate-700 [&_.katex]:!text-[0.76rem]">
            <div>
              <div className="font-semibold text-slate-800">1. Boltzmann PMF &amp; Morse Law</div>
              <MathFormula
                displayMode
                latex={String.raw`U(r) = D_e\left(1 - e^{-a(r-r_0)}\right)^2 - D_e, \quad F(r) = -\frac{\partial U}{\partial r}`}
              />
              <MathFormula
                displayMode
                latex={String.raw`r_{\mathrm{3D}} = \sqrt{r_{\parallel}^2 + \Delta z^2}, \quad k_B T_{\mathrm{eff}} = k_{\mathrm{CC}}(\sigma_{\mathrm{CC}}^2 - \sigma_{\mathrm{loc}}^2)`}
              />
            </div>

            <div className="border-t border-slate-200 pt-2">
              <div className="font-semibold text-slate-800">2. Behler–Parrinello Symmetry Net</div>
              <MathFormula
                displayMode
                latex={String.raw`G_i^2 = \sum_{j \ne i} e^{-\eta(r_{ij}-R_s)^2} f_c(r_{ij}), \quad \mathbf{F}_i = -\sum_k \frac{\partial E_i}{\partial G_{i,k}}\nabla_{\mathbf{r}_i} G_{i,k}`}
              />
            </div>

            <div className="border-t border-slate-200 pt-2">
              <div className="font-semibold text-slate-800">3. Lindsay–Broido &amp; ABOP Form</div>
              <MathFormula
                displayMode
                latex={String.raw`V_{ij} = f_c(r_{ij})\!\left[f_R(r_{ij}) + b_{ij} f_A(r_{ij})\right], \quad b_{ij} = \chi_{ij}\left(1 + \beta^n \zeta_{ij}^n\right)^{-\frac{1}{2n}}`}
              />
            </div>
          </div>
        </section>
      </aside>

      {/* Main Plots, LLM Tuner, BP-NNP Diagnostics, & Literature Research */}
      <div className="flex flex-col gap-8">
        <div className="grid grid-cols-1 gap-x-8 gap-y-8 xl:grid-cols-2">
          <ScientificLineChart
            title="Interatomic Potential Energy U(r)"
            subtitle="Boltzmann PMF points, Morse fits (C–C, Si@C3, Si@C4, Si–Si), BP-NNP, and Score Matching"
            xLabel="Interatomic Distance r (Å)"
            yLabel="Potential Energy U(r) (eV)"
            xDomain={xDomain}
            yDomain={[-6.0, 1.5]}
            lines={uLines}
            scatters={uScatters}
            vMarkers={vMarkers}
            zeroLine
            height={295}
          />

          <ScientificLineChart
            title="Interatomic Force Curve F(r) = −dU/dr"
            subtitle="Repulsive wall (F > 0) crossing zero at equilibrium r₀ into restoring bond well (F < 0)"
            xLabel="Interatomic Distance r (Å)"
            yLabel="Force F(r) (eV/Å)"
            xDomain={xDomain}
            yDomain={[-8.0, 12.0]}
            lines={fLines}
            vMarkers={vMarkers}
            zeroLine
            height={295}
          />
        </div>

        {/* LLM Framework Reasoning Parameter Tuner */}
        <section className="border-t border-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 py-2.5">
            <div className="flex items-center gap-2">
              <div>
                <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
                  LLM Framework Reasoning — Cutoff &amp; Bond Parameter Tuner
                </h2>
                <p className="mt-0.5 text-[11px] text-slate-500">
                  Synthesizes 50-frame C/Si counts, empirical g(r) shell valleys, and
                  Lindsay–Broido / Erhart–Albe priors to tune Si@C4, Si@C3, Si–Si, and C–C cutoffs
                </p>
              </div>
            </div>
            <span className="font-mono text-[10.5px] text-slate-600 tabular-nums">
              Active Cutoffs: C–C {analysis.effectiveRCutCcA.toFixed(2)}Å · Si–C{' '}
              {analysis.effectiveRCutSicA.toFixed(2)}Å · Si–Si {analysis.effectiveRCutSisiA.toFixed(2)}Å
            </span>
          </div>

          <div className="py-4">
            <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
              <input
                type="text"
                value={objectiveNote}
                onChange={(e) => setObjectiveNote(e.target.value)}
                placeholder="Optional scientific objective (e.g., sharpen Si@C4 planar strain vs. Si–Si dimer cutoff at nanopores)"
                aria-label="LLM tuning scientific objective"
                className="h-9 flex-1 border border-slate-300 bg-white px-3 text-xs text-slate-800 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none"
              />
              <button
                type="button"
                onClick={handleRunLlmTune}
                disabled={tuningLoading || DEMO_MODE}
                title={DEMO_MODE ? 'Needs the Node server and an LLM API key; run the app locally' : undefined}
                className="inline-flex h-9 shrink-0 items-center justify-center gap-1.5 border border-blue-600 bg-blue-600 px-4 text-xs font-medium text-white transition-colors hover:bg-blue-700 disabled:opacity-60"
              >
                <span>{tuningLoading ? 'Reasoning on 50 Frames…' : DEMO_MODE ? 'Tune Parameters with LLM (local only)' : 'Tune Parameters with LLM'}</span>
              </button>
            </div>

            {DEMO_MODE && (
              <div className="mt-3 flex items-start gap-2 border border-blue-200 bg-blue-50/70 px-3 py-2 text-[11px] text-blue-950">
                <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-blue-700" />
                <div>
                  LLM tuning calls an LLM through the app&apos;s Node server, which this static site does not have.{' '}
                  <a href="https://github.com/mevikash/GrapheneFFM#getting-started" target="_blank" rel="noreferrer" className="font-semibold underline">
                    Run the app locally
                  </a>{' '}
                  with an API key to use it. The Defect Agent tab replays a recorded LLM agent run.
                </div>
              </div>
            )}

            {config.llmPriors && (
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border border-emerald-200 bg-emerald-50/70 px-3 py-2 text-[11px] text-emerald-900">
                <div className="flex items-center gap-1.5">
                  <CheckCircle2 className="h-3.5 w-3.5 text-emerald-700" />
                  <span>
                    <strong>Active LLM Priors Applied:</strong> D_e(C–C)=
                    {config.llmPriors.ccDeEv.toFixed(2)} eV · D_e(Si@C3)=
                    {config.llmPriors.sic3DeEv.toFixed(2)} eV · D_e(Si@C4)=
                    {config.llmPriors.sic4DeEv.toFixed(2)} eV · D_e(Si–Si)=
                    {config.llmPriors.sisiDeEv.toFixed(2)} eV
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() =>
                    onUpdateConfig({ cutoffStrategy: 'adaptive', llmPriors: undefined })
                  }
                  className="font-medium text-emerald-800 underline hover:text-emerald-950"
                >
                  Reset to Empirical Priors
                </button>
              </div>
            )}

            {tuningError && (
              <div
                role="alert"
                className="mt-3 flex items-start gap-2 border border-amber-300 bg-amber-50 px-3 py-2.5 text-xs text-amber-900"
              >
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
                <div>
                  <div className="font-semibold">LLM Tuning Request Unavailable</div>
                  <div className="mt-0.5 text-[11px] leading-relaxed">{tuningError}</div>
                </div>
              </div>
            )}

            {tunedResult && (
              <div className="mt-4 space-y-3 border-l pl-3.5 py-1 border-slate-300">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="text-xs font-semibold text-slate-900">
                    LLM Proposed Physical Tuning ({tunedResult.model})
                  </div>
                  <button
                    type="button"
                    onClick={handleApplyTuned}
                    className="inline-flex items-center gap-1.5 border border-slate-900 bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800"
                  >
                    <CheckCircle2 className="h-3.5 w-3.5" />
                    <span>
                      {justApplied ? 'Applied to Pipeline' : 'Apply Tuned Cutoffs & Priors'}
                    </span>
                  </button>
                </div>

                <p className="text-xs leading-relaxed text-slate-700">
                  {tunedResult.reasoningSummary}
                </p>

                <div className="grid grid-cols-2 gap-2 border-t border-slate-200 pt-2.5 font-mono text-[11px] sm:grid-cols-5 tabular-nums">
                  <div className="border-t pt-2 border-slate-300">
                    <div className="font-sans text-[10px] text-slate-500">R_cut(C–C)</div>
                    <div className="font-semibold text-blue-700">
                      {tunedResult.cutoffs.rCutCcA.toFixed(3)} Å
                    </div>
                  </div>
                  <div className="border-t pt-2 border-slate-300">
                    <div className="font-sans text-[10px] text-slate-500">R_cut(Si–C)</div>
                    <div className="font-semibold text-amber-700">
                      {tunedResult.cutoffs.rCutSicA.toFixed(3)} Å
                    </div>
                  </div>
                  <div className="border-t pt-2 border-slate-300">
                    <div className="font-sans text-[10px] text-slate-500">R_cut(Si–Si)</div>
                    <div className="font-semibold text-rose-700">
                      {tunedResult.cutoffs.rCutSisiA.toFixed(3)} Å
                    </div>
                  </div>
                  <div className="border-t pt-2 border-slate-300">
                    <div className="font-sans text-[10px] text-slate-500">Switch Width D</div>
                    <div className="font-semibold text-slate-900">
                      ±{tunedResult.cutoffs.cutoffSwitchDA.toFixed(3)} Å
                    </div>
                  </div>
                  <div className="border-t pt-2 border-slate-300">
                    <div className="font-sans text-[10px] text-slate-500">Si@C3 Δz</div>
                    <div className="font-semibold text-slate-900">
                      {tunedResult.cutoffs.si3BucklingDzA.toFixed(2)} Å
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-4">
                  {(
                    [
                      ['C–C', tunedResult.pairRecommendations.cc, 'text-blue-700'],
                      ['Si@C3', tunedResult.pairRecommendations.sic3, 'text-amber-700'],
                      ['Si@C4', tunedResult.pairRecommendations.sic4, 'text-teal-700'],
                      ['Si–Si', tunedResult.pairRecommendations.sisi, 'text-rose-700'],
                    ] as const
                  ).map(([pairLabel, rec, tone]) => (
                    <div key={pairLabel} className="border-t pt-2.5 text-xs border-slate-300">
                      <div className={`font-semibold ${tone}`}>{pairLabel}</div>
                      <div className="mt-1 font-mono text-[10.5px] text-slate-700 tabular-nums">
                        r₀={rec.r0A.toFixed(3)}Å · D_e={rec.DeEv.toFixed(2)}eV · k=
                        {rec.kEvA2.toFixed(1)}
                      </div>
                      <p className="mt-1 text-[10.5px] leading-snug text-slate-600">
                        {rec.rationale}
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </section>

        {/* Behler-Parrinello Neural Network Potential (BP-NNP) Diagnostics */}
        <section className="border-t border-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 py-2.5">
            <div>
              <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
                Behler–Parrinello Symmetry-Function Neural Network Potential (BP-NNP)
              </h2>
              <p className="mt-0.5 text-[11px] text-slate-500">
                {neuralPotential.architectureLabel} · {neuralPotential.totalParameters.toLocaleString()}{' '}
                trainable weights · Trained on {neuralPotential.trainingSamples.toLocaleString()} perturbed
                STEM environments
              </p>
            </div>
            <div className="flex items-center gap-3 font-mono text-[11px] tabular-nums">
              <span className="text-slate-700">
                Force RMSE: <strong className="text-slate-900">{neuralPotential.forceRmseEvA.toFixed(2)} eV/Å</strong>
              </span>
              <span className="text-blue-700">
                r₀(Si–C): <strong>{neuralPotential.sicCurve.r0.toFixed(3)} Å</strong>
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 py-4 xl:grid-cols-2">
            <ScientificLineChart
              title="BP-NNP Adam Force-Matching Convergence"
              subtitle="Denoising force-matching MSE loss across 22 optimization epochs"
              xLabel="Training Epoch"
              yLabel="Force Loss (eV²/Å²)"
              xDomain={[1, Math.max(2, neuralPotential.epochs.length)]}
              yDomain={[
                Math.floor(Math.min(...neuralPotential.epochs.map((e) => e.loss)) * 0.85),
                Math.ceil(Math.max(...neuralPotential.epochs.map((e) => e.loss)) * 1.05),
              ]}
              lines={nnpLossLines}
              height={220}
              xDecimals={0}
              yDecimals={1}
            />

            <ScientificLineChart
              title="Force-Matching Parity (Predicted vs. Target)"
              subtitle={`Held-in variance R² = ${neuralPotential.forceR2.toFixed(3)} · G² radial + G⁴ angular descriptors`}
              xLabel="Target Equipartition Force F* (eV/Å)"
              yLabel="BP-NNP Predicted Force (eV/Å)"
              xDomain={[-10, 10]}
              yDomain={[-10, 10]}
              lines={parityIdealLine}
              scatters={nnpParityScatters}
              zeroLine
              height={220}
              xDecimals={0}
              yDecimals={0}
            />
          </div>
        </section>

        {/* Bond-Order Literature Benchmarks: Lindsay-Broido (2010) & Erhart-Albe (2005) */}
        <section className="border-t border-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 py-2.5">
            <div>
              <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
                Analytical Bond-Order Benchmarks: Lindsay–Broido (2010) &amp; Erhart–Albe (2005) ABOP
              </h2>
              <p className="mt-0.5 text-[11px] text-slate-500">{bondOrder.citation}</p>
            </div>
            <span className="font-mono text-[11px] text-teal-700 tabular-nums">
              LB2010 r₀(C–C) = {bondOrder.grapheneLb2010R0A.toFixed(3)} Å · ABOP Si–Si ={' '}
              {bondOrder.sisiAbopR0A.toFixed(3)} Å
            </span>
          </div>

          <div className="grid grid-cols-1 gap-4 py-4 xl:grid-cols-[minmax(0,1.15fr)_minmax(0,0.85fr)]">
            <ScientificLineChart
              title="Graphene Cohesive Energy E_coh(r): Lindsay–Broido (2010) vs. Erhart–Albe ABOP (2005)"
              subtitle="Honeycomb lattice energy per atom evaluated across nearest-neighbor C–C stretch"
              xLabel="Nearest-Neighbor C–C Distance r (Å)"
              yLabel="Cohesive Energy E_coh (eV/atom)"
              xDomain={[1.2, 2.05]}
              yDomain={[-8.2, -2.5]}
              lines={bopComparisonLines}
              vMarkers={[
                { x: 1.42, label: 'Exp 1.420Å', color: '#1A1A1A' },
                { x: bondOrder.grapheneLb2010R0A, label: `LB10 ${bondOrder.grapheneLb2010R0A.toFixed(3)}Å`, color: '#0F766E' },
              ]}
              height={235}
            />

            <div className="flex flex-col justify-between gap-3 border-l pl-4 py-1 text-xs text-slate-700 border-slate-300">
              <div>
                <h3 className="text-[11px] font-medium uppercase tracking-[0.08em] text-slate-600">
                  2D sp² Graphene &amp; Si–C–Si Defect Physics
                </h3>
                <ul className="mt-2 space-y-2 leading-relaxed">
                  <li>
                    <strong className="text-teal-800">1. Lindsay–Broido (2010) sp² Graphene:</strong>{' '}
                    Parameterized directly for 2D <MathFormula latex="sp^2" /> carbon (
                    <MathFormula latex={String.raw`B=430.0\text{ eV},\; h=-0.930`} /> in{' '}
                    <em>PRB 81, 205441</em>), reproducing{' '}
                    <span className="font-mono font-semibold">{bondOrder.grapheneLb2010R0A.toFixed(3)} Å</span>{' '}
                    bond length and realistic graphene G-band (~47.5 THz) phonon dispersion.
                  </li>
                  <li>
                    <strong className="text-blue-800">2. Erhart–Albe (2005) Si–C–Si ABOP:</strong>{' '}
                    Analytic Bond-Order Potential (<em>PRB 71, 035211</em>) treats mixed{' '}
                    <strong>Si@C3</strong>, <strong>Si@C4</strong>, and <strong>Si–Si</strong> dimer/pore
                    bonding via Pauling bond-order exponents (<span className="font-mono">r₀(Si–Si)={bondOrder.sisiAbopR0A.toFixed(3)} Å</span>).
                  </li>
                  <li>
                    <strong className="text-amber-800">3. Data-Driven STEM Potentials:</strong> Our
                    50-frame <strong>BP-NNP + Boltzmann PMF</strong> refines those analytical priors directly
                    to the observed e-beam <MathFormula latex={String.raw`T_{\mathrm{eff}}`} /> and{' '}
                    <MathFormula latex={String.raw`\Delta z \approx 0.65\ \text{\AA}`} /> Si@C3 buckling.
                  </li>
                </ul>
              </div>
              <div className="border-t border-slate-200 pt-2 font-mono text-[10.5px] text-slate-600 tabular-nums">
                ABOP equilibria: Si–C 3-fold = {bondOrder.sic3DEqA.toFixed(3)} Å · 4-fold ={' '}
                {bondOrder.sic4DEqA.toFixed(3)} Å · Si–Si = {bondOrder.sisiAbopR0A.toFixed(3)} Å
              </div>
            </div>
          </div>
        </section>

        {/* Quantitative Fitted Force-Field Parameters Table */}
        <section className="border-t border-slate-900">
          <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-slate-200 py-2.5">
            <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
              Discovered &amp; Benchmarked Force-Field Parameters
            </h2>
            <span className="font-mono text-[11px] text-slate-500 tabular-nums">
              50 frames · {summaryCounts.totalC.toLocaleString()} C &amp;{' '}
              {summaryCounts.totalSi.toLocaleString()} Si atoms ({summaryCounts.siSiPairCount} Si–Si pairs)
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="booktabs">
              <thead>
                <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500">
                  <th className="px-4 py-2.5 font-medium">Bond Interaction</th>
                  <th className="px-3 py-2.5 font-medium">Model / Method</th>
                  <th className="px-3 py-2.5 text-right font-medium">r₀ (Å)</th>
                  <th className="px-3 py-2.5 text-right font-medium">D_e / E_coh (eV)</th>
                  <th className="px-3 py-2.5 text-right font-medium">a (Å⁻¹)</th>
                  <th className="px-3 py-2.5 text-right font-medium">k = U″(r₀) (eV/Å²)</th>
                  <th className="px-4 py-2.5 text-right font-medium">Fit / Basis</th>
                </tr>
              </thead>
              <tbody className=" font-mono tabular-nums">
                {parameterRows.map((row) => (
                  <tr key={`${row.pair}-${row.method}`} className="hover:bg-slate-50/70">
                    <td className={`px-4 py-2.5 font-sans font-semibold ${row.accent}`}>
                      {row.pair}
                    </td>
                    <td className="px-3 py-2.5 font-sans text-slate-600">{row.method}</td>
                    <td className="px-3 py-2.5 text-right font-semibold text-slate-900">
                      {row.r0.toFixed(3)}
                    </td>
                    <td className="px-3 py-2.5 text-right text-slate-700">
                      {row.De !== null ? row.De.toFixed(2) : '—'}
                    </td>
                    <td className="px-3 py-2.5 text-right text-slate-700">
                      {row.a !== null ? row.a.toFixed(2) : '—'}
                    </td>
                    <td className="px-3 py-2.5 text-right font-semibold text-slate-900">
                      {row.k.toFixed(1)}
                    </td>
                    <td className="px-4 py-2.5 text-right text-slate-600">{row.r2}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
}
