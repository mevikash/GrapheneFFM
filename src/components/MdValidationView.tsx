import { useEffect, useRef, useState } from 'react';
import { FastForward, Pause, Play, RotateCcw } from 'lucide-react';
import {
  createSiGrapheneMdState,
  MD_ANGLE_MAX,
  MD_ANGLE_MIN,
  MD_HIST_R_MAX,
  MD_HIST_R_MIN,
  normalizeHistogramBins,
  stepLangevinMd,
} from '../physics/langevinMD';
import type {
  FullAnalysisResult,
  HistogramBin,
  MdForceEngine,
  MdSimulationState,
} from '../physics/types';
import { MathFormula } from './MathFormula';
import { HistogramOverlayChart, ScientificLineChart } from './ScientificChart';

interface MdValidationViewProps {
  analysis: FullAnalysisResult;
}

type ColorMode = 'strain' | 'energy' | 'buckling';

const ENGINE_OPTIONS: { id: MdForceEngine; label: string; desc: string }[] = [
  { id: 'nnp', label: 'BP-NNP (Neural Net)', desc: '14-desc G²+G⁴ Symmetry MLP' },
  { id: 'lindsay2010', label: 'Lindsay–Broido (2010) + ABOP', desc: 'sp² Graphene Tersoff + Erhart–Albe Si–C' },
  { id: 'morse', label: 'PMF Morse + Angles', desc: 'Boltzmann Inverted Pair + 3-Body' },
];

export function MdValidationView({ analysis }: MdValidationViewProps) {
  const defaultTemp = Math.min(2400, Math.max(600, Math.round(analysis.tEffK * 0.7)));
  const [targetTempK, setTargetTempK] = useState(defaultTemp);
  const [gamma, setGamma] = useState(0.045);
  const [engine, setEngine] = useState<MdForceEngine>('nnp');
  const [colorMode, setColorMode] = useState<ColorMode>('strain');
  const [isRunning, setIsRunning] = useState(true);

  const mdRef = useRef<MdSimulationState | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [hud, setHud] = useState({
    step: 0,
    timeFs: 0,
    tempK: defaultTemp,
    uPot: 0,
    eKin: 0,
    diffusivity: 0,
    lindemann: 0,
    virial: 0,
    samples: 0,
  });

  const [liveSimHists, setLiveSimHists] = useState<{
    cc: HistogramBin[];
    sic: HistogramBin[];
    ang: HistogramBin[];
  }>({
    cc: analysis.validation.mdComparison.simCcGr,
    sic: analysis.validation.mdComparison.simSicGr,
    ang: analysis.validation.mdComparison.simAngles,
  });

  const [analytics, setAnalytics] = useState<{
    msd: { lagFs: number; msdA2: number }[];
    vacf: { lagFs: number; vacf: number }[];
    vdos: { freqThz: number; intensity: number }[];
    energy: { timeFs: number; uPot: number; eKin: number; tempK: number }[];
  }>({
    msd: [],
    vacf: [],
    vdos: [],
    energy: [],
  });

  const paramsRef = useRef({
    ccMorse: analysis.ccPmf.morse,
    sicMorse: analysis.sicAllPmf.morse,
    nnpWeights: analysis.neuralPotential.weights,
    engine,
    colorMode,
    targetTempK,
    gamma,
    isRunning,
  });

  useEffect(() => {
    paramsRef.current = {
      ccMorse: analysis.ccPmf.morse,
      sicMorse: analysis.sicAllPmf.morse,
      nnpWeights: analysis.neuralPotential.weights,
      engine,
      colorMode,
      targetTempK,
      gamma,
      isRunning,
    };
  }, [
    analysis.ccPmf.morse,
    analysis.sicAllPmf.morse,
    analysis.neuralPotential.weights,
    engine,
    colorMode,
    targetTempK,
    gamma,
    isRunning,
  ]);

  const syncUiFromState = (state: MdSimulationState) => {
    setHud({
      step: state.step,
      timeFs: state.timeFs,
      tempK: state.temperatureK,
      uPot: state.potentialEnergyEv,
      eKin: state.kineticEnergyEv,
      diffusivity: state.diffusivityA2PerPs,
      lindemann: state.lindemannIndex,
      virial: state.virialStressEvA2,
      samples: state.sampleFrames,
    });
    setLiveSimHists({
      cc: normalizeHistogramBins(state.ccHist, MD_HIST_R_MIN, MD_HIST_R_MAX),
      sic: normalizeHistogramBins(state.sicHist, MD_HIST_R_MIN, MD_HIST_R_MAX),
      ang: normalizeHistogramBins(state.angleHist, MD_ANGLE_MIN, MD_ANGLE_MAX),
    });
    setAnalytics({
      msd: state.msdTrace.slice(),
      vacf: state.vacfTrace.slice(),
      vdos: state.vdosSpectrum.slice(),
      energy: state.energyTrace.slice(),
    });
  };

  const resetSimulation = (seed = 42, activeEngine: MdForceEngine = engine) => {
    const state = createSiGrapheneMdState(
      analysis.ccPmf.morse,
      analysis.sicAllPmf.morse,
      targetTempK,
      seed,
      analysis.config.applySi3BucklingCorrection ? analysis.config.si3BucklingDzA * 0.65 : 0
    );
    // Equilibrate + populate velocity/MSD/VDOS sliding ring buffer immediately
    stepLangevinMd(state, analysis.ccPmf.morse, analysis.sicAllPmf.morse, {
      nSteps: 105,
      dtFs: 0.45,
      targetTempK,
      gammaPerFs: gamma,
      recordHistograms: true,
      seedOffset: seed * 17,
      engine: activeEngine,
      nnpWeights: analysis.neuralPotential.weights,
    });
    mdRef.current = state;
    syncUiFromState(state);
  };

  useEffect(() => {
    resetSimulation(42, engine);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    engine,
    analysis.ccPmf.morse.r0,
    analysis.sicAllPmf.morse.r0,
    analysis.neuralPotential.totalParameters,
  ]);

  useEffect(() => {
    let rafId = 0;
    let frameCounter = 0;

    const drawMdCanvas = (state: MdSimulationState) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const W = canvas.width;
      const H = canvas.height;
      ctx.fillStyle = '#090D14';
      ctx.fillRect(0, 0, W, H);

      const pad = 20;
      const scaleX = (W - 2 * pad) / state.boxWidthA;
      const scaleY = (H - 2 * pad) / state.boxHeightA;
      const sc = Math.min(scaleX, scaleY);
      const offX = (W - state.boxWidthA * sc) * 0.5;
      const offY = (H - state.boxHeightA * sc) * 0.5;

      const toX = (x: number) => offX + x * sc;
      const toY = (y: number) => offY + y * sc;

      ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
      ctx.lineWidth = 1;
      for (let gx = 0; gx <= state.boxWidthA; gx += 5) {
        ctx.beginPath();
        ctx.moveTo(toX(gx), pad);
        ctx.lineTo(toX(gx), H - pad);
        ctx.stroke();
      }
      for (let gy = 0; gy <= state.boxHeightA; gy += 5) {
        ctx.beginPath();
        ctx.moveTo(pad, toY(gy));
        ctx.lineTo(W - pad, toY(gy));
        ctx.stroke();
      }

      const r0Cc = paramsRef.current.ccMorse.r0;
      const r0Sic = paramsRef.current.sicMorse.r0;
      const mode = paramsRef.current.colorMode;

      for (let b = 0; b < state.bonds.length; b++) {
        const edge = state.bonds[b];
        const a1 = state.atoms[edge.i];
        const a2 = state.atoms[edge.j];
        const d = Math.hypot(a2.x - a1.x, a2.y - a1.y, a2.z - a1.z);
        const r0 = edge.type === 'C-C' ? r0Cc : r0Sic;
        const strain = (d - r0) / r0;

        ctx.beginPath();
        ctx.moveTo(toX(a1.x), toY(a1.y));
        ctx.lineTo(toX(a2.x), toY(a2.y));

        if (edge.type === 'Si-C') {
          ctx.strokeStyle = strain > 0.04 ? '#FB923C' : strain < -0.04 ? '#38BDF8' : '#F59E0B';
          ctx.lineWidth = 2.6;
        } else {
          const alpha = a1.fixed && a2.fixed ? 0.22 : 0.6;
          ctx.strokeStyle =
            strain > 0.06
              ? `rgba(251, 146, 60, ${alpha + 0.2})`
              : strain < -0.06
                ? `rgba(56, 189, 248, ${alpha + 0.2})`
                : `rgba(148, 163, 184, ${alpha})`;
          ctx.lineWidth = 1.5;
        }
        ctx.stroke();
      }

      for (let i = 0; i < state.atoms.length; i++) {
        const a = state.atoms[i];
        const sx = toX(a.x);
        const sy = toY(a.y);

        let cFill = a.fixed ? 'rgba(100, 116, 139, 0.55)' : '#38BDF8';
        if (mode === 'energy' && !a.fixed) {
          cFill = a.localStressMag > 3.0 ? '#F43F5E' : a.localStressMag > 1.2 ? '#FB923C' : '#38BDF8';
        } else if (mode === 'buckling') {
          cFill = Math.abs(a.z) > 0.2 ? '#F59E0B' : a.fixed ? '#475569' : '#64748B';
        }

        ctx.beginPath();
        if (a.species === 1) {
          ctx.arc(sx, sy, 6.8, 0, Math.PI * 2);
          ctx.fillStyle = a.defectRole === 'Si@C4' ? '#14B8A6' : '#F59E0B';
          ctx.fill();
          ctx.lineWidth = 1.6;
          ctx.strokeStyle = '#FFFFFF';
          ctx.stroke();

          ctx.fillStyle = '#F8FAFC';
          ctx.font = '600 9.5px "IBM Plex Mono", monospace';
          const tag =
            mode === 'buckling'
              ? `${a.defectRole} (z=${a.z.toFixed(2)}Å)`
              : a.defectRole;
          ctx.fillText(tag, sx + 9, sy + 3);
        } else {
          ctx.arc(sx, sy, a.fixed ? 2.6 : 3.4, 0, Math.PI * 2);
          ctx.fillStyle = cFill;
          ctx.fill();
        }
      }

      const barPx = 5.0 * sc;
      ctx.fillStyle = 'rgba(9, 13, 20, 0.78)';
      ctx.fillRect(W - barPx - 24, H - 32, barPx + 14, 22);
      ctx.fillStyle = '#F8FAFC';
      ctx.fillRect(W - barPx - 17, H - 16, barPx, 2);
      ctx.font = '600 10px "IBM Plex Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText('0.5 nm', W - barPx / 2 - 17, H - 20);
      ctx.textAlign = 'left';
    };

    const tick = () => {
      const state = mdRef.current;
      if (state) {
        if (paramsRef.current.isRunning) {
          stepLangevinMd(state, paramsRef.current.ccMorse, paramsRef.current.sicMorse, {
            nSteps: 3,
            dtFs: 0.45,
            targetTempK: paramsRef.current.targetTempK,
            gammaPerFs: paramsRef.current.gamma,
            recordHistograms: frameCounter % 2 === 0,
            engine: paramsRef.current.engine,
            nnpWeights: paramsRef.current.nnpWeights,
          });
        }
        drawMdCanvas(state);

        frameCounter += 1;
        if (frameCounter % 10 === 0) {
          syncUiFromState(state);
        }
      }
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, []);

  const handleBurstSteps = () => {
    const state = mdRef.current;
    if (!state) return;
    for (let k = 0; k < 50; k++) {
      stepLangevinMd(state, analysis.ccPmf.morse, analysis.sicAllPmf.morse, {
        nSteps: 6,
        dtFs: 0.45,
        targetTempK,
        gammaPerFs: gamma,
        recordHistograms: true,
        seedOffset: 900 + k * 23,
        engine,
        nnpWeights: analysis.neuralPotential.weights,
      });
    }
    syncUiFromState(state);
  };

  const msdMaxY = Math.max(0.05, ...analytics.msd.map((m) => m.msdA2)) * 1.15;
  const maxLagMsd = analytics.msd.length > 0 ? analytics.msd[analytics.msd.length - 1].lagFs : 80;
  const maxLagVacf = analytics.vacf.length > 0 ? analytics.vacf[analytics.vacf.length - 1].lagFs : 80;
  const minTempTrace =
    analytics.energy.length > 0
      ? Math.max(0, Math.min(...analytics.energy.map((e) => e.tempK)) * 0.8)
      : 0;
  const maxTempTrace =
    analytics.energy.length > 0
      ? Math.max(500, ...analytics.energy.map((e) => e.tempK)) * 1.15
      : 3000;

  return (
    <div className="grid grid-cols-1 items-start gap-x-10 gap-y-8 lg:grid-cols-[300px_minmax(0,1fr)]">
      {/* Left MD Engine & Thermodynamic Controls */}
      <aside className="flex flex-col gap-7 lg:border-r lg:border-slate-200 lg:pr-8">
        <section className="border-t pt-4 border-slate-900">
          <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
            Force-Field Engine Selector
          </h2>
          <p className="mt-1 text-[11px] leading-relaxed text-slate-500">
            Switch live between our trained Neural Network, Lindsay–Broido (2010) + Erhart–Albe ABOP,
            and Boltzmann PMF Morse.
          </p>

          <div className="mt-2.5 grid grid-cols-1 gap-1.5">
            {ENGINE_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setEngine(opt.id)}
                className={`border-l-2 py-2 pl-3 pr-2 text-left transition-colors ${
                  engine === opt.id
                    ? 'border-blue-600 bg-blue-50/60 text-blue-900'
                    : 'border-transparent bg-transparent text-slate-700 hover:border-slate-300 hover:bg-slate-50'
                }`}
              >
                <div className="text-xs font-semibold">{opt.label}</div>
                <div className="font-mono text-[10px] text-slate-500">{opt.desc}</div>
              </button>
            ))}
          </div>

          <div className="mt-3 flex gap-1.5 border-t border-slate-100 pt-3">
            <button
              type="button"
              onClick={() => setIsRunning((r) => !r)}
              className="flex h-8 flex-1 items-center justify-center gap-1.5 border border-blue-600 bg-blue-600 text-xs font-medium text-white hover:bg-blue-700"
            >
              {isRunning ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              <span>{isRunning ? 'Pause MD' : 'Run MD'}</span>
            </button>
            <button
              type="button"
              onClick={handleBurstSteps}
              aria-label="Sample 300 additional MD steps"
              className="flex h-8 items-center gap-1 border border-slate-200 bg-slate-50 px-2.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
            >
              <FastForward className="h-3.5 w-3.5" />
              <span>+300</span>
            </button>
            <button
              type="button"
              onClick={() => resetSimulation(Math.floor(Math.random() * 9000) + 100, engine)}
              aria-label="Reset MD simulation"
              className="flex h-8 w-8 items-center justify-center border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="mt-3.5 space-y-3">
            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="md-temp-slider" className="text-slate-600">
                  Thermostat Temperature (T_NVT)
                </label>
                <span className="font-mono font-medium text-slate-900 tabular-nums">
                  {targetTempK} K
                </span>
              </div>
              <input
                id="md-temp-slider"
                type="range"
                min={300}
                max={3000}
                step={50}
                value={targetTempK}
                onChange={(e) => setTargetTempK(Number(e.target.value))}
                className="mt-1 w-full"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="md-gamma-slider" className="text-slate-600">
                  Langevin Friction (γ)
                </label>
                <span className="font-mono font-medium text-slate-900 tabular-nums">
                  {gamma.toFixed(3)} fs⁻¹
                </span>
              </div>
              <input
                id="md-gamma-slider"
                type="range"
                min={0.01}
                max={0.12}
                step={0.005}
                value={gamma}
                onChange={(e) => setGamma(Number(e.target.value))}
                className="mt-1 w-full"
              />
            </div>

            <div>
              <div className="mb-1 text-xs text-slate-600">Atom Color Mode</div>
              <div className="grid grid-cols-3 gap-1">
                {(
                  [
                    ['strain', 'Strain'],
                    ['energy', 'Stress'],
                    ['buckling', '3D Δz'],
                  ] as [ColorMode, string][]
                ).map(([m, lbl]) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => setColorMode(m)}
                    className={`border py-1 text-[11px] font-medium ${
                      colorMode === m
                        ? 'border-blue-600 bg-blue-600 text-white'
                        : 'border-slate-300 bg-transparent text-slate-600 hover:border-slate-900'
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* Live MD Telemetry */}
        <section className="border-t pt-4 border-slate-900">
          <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
            Live Statistical Mechanics Readout
          </h2>
          <div className="mt-2.5 grid grid-cols-2 gap-2 font-mono tabular-nums">
            <div className="border-l pl-2.5 py-0.5 border-slate-300">
              <div className="font-sans text-[10px] uppercase tracking-wider text-slate-500">
                Trajectory Time
              </div>
              <div className="mt-0.5 text-sm font-semibold text-slate-900">
                {hud.timeFs.toFixed(1)} fs
              </div>
            </div>
            <div className="border-l pl-2.5 py-0.5 border-slate-300">
              <div className="font-sans text-[10px] uppercase tracking-wider text-slate-500">
                Kinetic Temp
              </div>
              <div className="mt-0.5 text-sm font-semibold text-slate-900">
                {Math.round(hud.tempK)} K
              </div>
            </div>
            <div className="border-l pl-2.5 py-0.5 border-slate-300">
              <div className="font-sans text-[10px] uppercase tracking-wider text-slate-500">
                Diffusivity D
              </div>
              <div className="mt-0.5 text-sm font-semibold text-blue-700">
                {hud.diffusivity.toFixed(2)} Å²/ps
              </div>
            </div>
            <div className="border-l pl-2.5 py-0.5 border-slate-300">
              <div className="font-sans text-[10px] uppercase tracking-wider text-slate-500">
                Lindemann δ_L
              </div>
              <div className="mt-0.5 text-sm font-semibold text-emerald-700">
                {hud.lindemann.toFixed(3)}
              </div>
            </div>
          </div>
          <div className="mt-2.5 font-mono text-[10.5px] text-slate-500 tabular-nums">
            U_pot = {hud.uPot.toFixed(1)} eV · E_kin = {hud.eKin.toFixed(2)} eV · Virial ={' '}
            {hud.virial.toFixed(2)} eV/Å²
          </div>
        </section>

        {/* LaTeX MD Theory Guide */}
        <section className="border-l pl-3.5 py-1 border-slate-300">
          <h3 className="text-[11px] font-medium uppercase tracking-[0.08em] text-slate-600">
            MD &amp; Phonon Theory (BAOAB)
          </h3>
          <MathFormula
            displayMode
            latex={String.raw`\mathbf{v} \leftarrow e^{-\gamma \Delta t}\mathbf{v} + \sqrt{\frac{k_B T}{m}(1-e^{-2\gamma\Delta t})}\,\boldsymbol{\xi}`}
          />
          <MathFormula
            displayMode
            latex={String.raw`\mathrm{VDOS}(\omega) = \int_0^{t_{\max}} w(t)\frac{\langle \mathbf{v}(0)\cdot\mathbf{v}(t)\rangle}{\langle v^2\rangle}\cos(\omega t)\,dt`}
          />
          <MathFormula
            displayMode
            latex={String.raw`\mathrm{MSD}(t) = \langle \|\mathbf{r}(t)-\mathbf{r}(0)\|^2\rangle = 4Dt`}
          />
        </section>
      </aside>

      {/* Main MD Canvas + 6 Synchronized MD & Phonon Analytics Charts */}
      <div className="flex flex-col gap-8">
        <section className="border-t border-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 py-2.5">
            <div>
              <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
                Si-Doped Graphene Live NVT Trajectory
              </h2>
              <p className="mt-0.5 text-[11px] text-slate-500">
                Active engine:{' '}
                <strong className="text-slate-800">
                  {ENGINE_OPTIONS.find((e) => e.id === engine)?.label}
                </strong>{' '}
                · Step {hud.step} · g(r) samples: {hud.samples}
              </p>
            </div>
            <div className="flex items-center gap-3 text-[11px] text-slate-600">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-[#F59E0B]" /> Si@C3 (Δz=
                {analysis.config.applySi3BucklingCorrection
                  ? analysis.config.si3BucklingDzA.toFixed(2)
                  : '0.00'}
                Å)
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-[#14B8A6]" /> Si@C4 (planar)
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-[#38BDF8]" /> Mobile C
              </span>
            </div>
          </div>

          <div className="bg-[#090D14] p-2">
            <canvas
              ref={canvasRef}
              width={780}
              height={320}
              data-testid="md-canvas"
              className="block h-[280px] w-full object-contain sm:h-[320px]"
            />
          </div>
        </section>

        {/* Row 1: Structural Pair Distributions & Angles */}
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <HistogramOverlayChart
            title="C–C Pair Distribution g(r)"
            xLabel="C–C Distance r (Å)"
            expBins={analysis.validation.mdComparison.expCcGr}
            simBins={liveSimHists.cc}
            barColor="#D4D0C8"
            lineColor="#1E3A5F"
          />
          <HistogramOverlayChart
            title="Si–C Pair Distribution g(r)"
            xLabel="Si–C Distance r (Å)"
            expBins={analysis.validation.mdComparison.expSicGr}
            simBins={liveSimHists.sic}
            barColor="#E6D3AE"
            lineColor="#B4690E"
          />
          <HistogramOverlayChart
            title="C–Si–C Bond-Angle Distribution"
            xLabel="Interior Angle θ (deg)"
            expBins={analysis.validation.mdComparison.expAngles}
            simBins={liveSimHists.ang}
            barColor="#C6DBD4"
            lineColor="#0F766E"
            xDecimals={0}
          />
        </div>

        {/* Row 2: Dynamical Transport, VACF, & Phonon Vibrational DOS */}
        <div className="grid grid-cols-1 gap-x-8 gap-y-8 xl:grid-cols-3">
          <ScientificLineChart
            title="Mean-Squared Displacement MSD(Δt)"
            subtitle={
              hud.lindemann < 0.15
                ? `Solid Debye–Waller plateau · δ_L = ${hud.lindemann.toFixed(3)} (< 0.15)`
                : `High-T anharmonic excursion · δ_L = ${hud.lindemann.toFixed(3)} (≥ 0.15)`
            }
            xLabel="Lag Time Δt (fs)"
            yLabel="MSD (Å²)"
            xDomain={[0, Math.max(20, maxLagMsd)]}
            yDomain={[0, msdMaxY]}
            lines={[
              {
                id: 'msd',
                label: 'MSD(Δt)',
                color: '#1E3A5F',
                strokeWidth: 2.0,
                points: analytics.msd.map((p) => ({ x: p.lagFs, y: p.msdA2 })),
              },
            ]}
            height={210}
            xDecimals={0}
            yDecimals={3}
          />

          <ScientificLineChart
            title="Velocity Autocorrelation C_vv(Δt)"
            subtitle="Cage rattling & bond oscillation memory decay"
            xLabel="Lag Time Δt (fs)"
            yLabel="Normalized C_vv"
            xDomain={[0, Math.max(20, maxLagVacf)]}
            yDomain={[-0.65, 1.05]}
            lines={[
              {
                id: 'vacf',
                label: 'C_vv(Δt)',
                color: '#B4690E',
                strokeWidth: 2.0,
                points: analytics.vacf.map((p) => ({ x: p.lagFs, y: p.vacf })),
              },
            ]}
            zeroLine
            height={210}
            xDecimals={0}
            yDecimals={2}
          />

          <ScientificLineChart
            title="Vibrational Phonon DOS (THz)"
            subtitle="Cosine transform of VACF · G-band reference ~47.5 THz"
            xLabel="Frequency ν (THz)"
            yLabel="Normalized VDOS"
            xDomain={[0, 65]}
            yDomain={[0, 1.08]}
            lines={[
              {
                id: 'vdos',
                label: 'VDOS(ν)',
                color: '#0F766E',
                strokeWidth: 2.0,
                points: analytics.vdos.map((p) => ({ x: p.freqThz, y: p.intensity })),
              },
            ]}
            vMarkers={[{ x: 47.5, label: 'Graphene G (47.5 THz)', color: '#6E6E6E' }]}
            height={210}
            xDecimals={0}
            yDecimals={2}
          />
        </div>

        {/* Row 3: Ensemble Temperature Stability Trace */}
        {analytics.energy.length > 2 && (
          <ScientificLineChart
            title="NVT Thermostat Temperature Trajectory T(t)"
            subtitle={`Target T_NVT = ${targetTempK} K · BAOAB Langevin thermostat convergence`}
            xLabel="Simulation Time (fs)"
            yLabel="Instantaneous T (K)"
            xDomain={[
              analytics.energy[0].timeFs,
              Math.max(analytics.energy[0].timeFs + 10, analytics.energy[analytics.energy.length - 1].timeFs),
            ]}
            yDomain={[minTempTrace, maxTempTrace]}
            lines={[
              {
                id: 'temp-trace',
                label: 'T_kin(t)',
                color: '#6D3B8E',
                strokeWidth: 1.9,
                points: analytics.energy.map((e) => ({ x: e.timeFs, y: e.tempK })),
              },
            ]}
            height={175}
            xDecimals={0}
            yDecimals={0}
          />
        )}
      </div>
    </div>
  );
}
