import React, { useMemo, useState } from 'react';
import type { HistogramBin } from '../physics/types';

export interface LineSeries {
  id: string;
  label: string;
  color: string;
  dashed?: boolean;
  strokeWidth?: number;
  points: { x: number; y: number }[];
}

export interface ScatterSeries {
  id: string;
  label: string;
  color: string;
  points: { x: number; y: number }[];
}

export interface VerticalMarker {
  x: number;
  label: string;
  color: string;
}

interface ScientificLineChartProps {
  title: string;
  subtitle?: string;
  xLabel: string;
  yLabel: string;
  xDomain: [number, number];
  yDomain: [number, number];
  lines: LineSeries[];
  scatters?: ScatterSeries[];
  vMarkers?: VerticalMarker[];
  zeroLine?: boolean;
  height?: number;
  xDecimals?: number;
  yDecimals?: number;
}

export function ScientificLineChart({
  title,
  subtitle,
  xLabel,
  yLabel,
  xDomain,
  yDomain,
  lines,
  scatters = [],
  vMarkers = [],
  zeroLine = false,
  height = 280,
  xDecimals = 2,
  yDecimals = 2,
}: ScientificLineChartProps) {
  const [hoverX, setHoverX] = useState<number | null>(null);

  const width = 640;
  const padL = 58;
  const padR = 20;
  const padT = 18;
  const padB = 42;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const [xMin, xMax] = xDomain;
  const [yMin, yMax] = yDomain;

  const toSx = (x: number) => padL + ((x - xMin) / (xMax - xMin)) * plotW;
  const toSy = (y: number) => padT + (1 - (y - yMin) / (yMax - yMin)) * plotH;

  const xTicks = useMemo(() => {
    const count = 6;
    return Array.from({ length: count }, (_, i) => xMin + (i / (count - 1)) * (xMax - xMin));
  }, [xMin, xMax]);

  const yTicks = useMemo(() => {
    const count = 5;
    return Array.from({ length: count }, (_, i) => yMin + (i / (count - 1)) * (yMax - yMin));
  }, [yMin, yMax]);

  const hoverReadouts = useMemo(() => {
    if (hoverX === null) return [];
    return lines
      .map((line) => {
        if (line.points.length === 0) return null;
        let best = line.points[0];
        let bestDist = Math.abs(best.x - hoverX);
        for (let i = 1; i < line.points.length; i++) {
          const d = Math.abs(line.points[i].x - hoverX);
          if (d < bestDist) {
            bestDist = d;
            best = line.points[i];
          }
        }
        if (bestDist > (xMax - xMin) * 0.08) return null;
        return { label: line.label, color: line.color, x: best.x, y: best.y };
      })
      .filter((v): v is { label: string; color: string; x: number; y: number } => v !== null);
  }, [hoverX, lines, xMin, xMax]);

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    if (relX >= padL && relX <= width - padR) {
      const dataX = xMin + ((relX - padL) / plotW) * (xMax - xMin);
      setHoverX(dataX);
    } else {
      setHoverX(null);
    }
  };

  const clipId = useMemo(
    () => `clip-${title.replace(/[^a-zA-Z0-9]/g, '').toLowerCase()}-${Math.round(height)}`,
    [title, height]
  );

  return (
    <div className="border border-slate-200 bg-white">
      <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-slate-200 px-4 py-2.5">
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-800">{title}</h3>
          {subtitle && <p className="mt-0.5 text-[11px] text-slate-500">{subtitle}</p>}
        </div>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-slate-600">
          {lines.map((l) => (
            <span key={l.id} className="inline-flex items-center gap-1.5">
              <svg width="16" height="8" aria-hidden="true">
                <line
                  x1="0"
                  y1="4"
                  x2="16"
                  y2="4"
                  stroke={l.color}
                  strokeWidth={l.strokeWidth ?? 2}
                  strokeDasharray={l.dashed ? '4 2.5' : undefined}
                />
              </svg>
              <span>{l.label}</span>
            </span>
          ))}
          {scatters.map((s) => (
            <span key={s.id} className="inline-flex items-center gap-1.5">
              <svg width="10" height="10" aria-hidden="true">
                <circle cx="5" cy="5" r="3" fill="none" stroke={s.color} strokeWidth="1.5" />
              </svg>
              <span>{s.label}</span>
            </span>
          ))}
        </div>
      </div>

      <div className="relative p-2">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="h-auto w-full select-none cursor-crosshair"
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverX(null)}
          role="img"
          aria-label={title}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={padL} y={padT} width={plotW} height={plotH} />
            </clipPath>
          </defs>

          {/* Plot Background */}
          <rect x={padL} y={padT} width={plotW} height={plotH} fill="#FFFFFF" stroke="#E2E8F0" />

          {/* Gridlines */}
          {xTicks.map((xt, idx) => {
            const sx = toSx(xt);
            return (
              <g key={`xt-${idx}`}>
                <line x1={sx} y1={padT} x2={sx} y2={padT + plotH} stroke="#F1F5F9" strokeWidth="1" />
                <text
                  x={sx}
                  y={padT + plotH + 15}
                  textAnchor="middle"
                  className="fill-slate-500 font-mono text-[10px]"
                >
                  {xt.toFixed(xDecimals)}
                </text>
              </g>
            );
          })}

          {yTicks.map((yt, idx) => {
            const sy = toSy(yt);
            return (
              <g key={`yt-${idx}`}>
                <line x1={padL} y1={sy} x2={padL + plotW} y2={sy} stroke="#F1F5F9" strokeWidth="1" />
                <text
                  x={padL - 8}
                  y={sy + 3.5}
                  textAnchor="end"
                  className="fill-slate-500 font-mono text-[10px]"
                >
                  {yt.toFixed(yDecimals)}
                </text>
              </g>
            );
          })}

          {/* Horizontal zero reference line */}
          {zeroLine && yMin < 0 && yMax > 0 && (
            <line
              x1={padL}
              y1={toSy(0)}
              x2={padL + plotW}
              y2={toSy(0)}
              stroke="#94A3B8"
              strokeWidth="1"
              strokeDasharray="4 3"
            />
          )}

          {/* Clipped Data Layer */}
          <g clipPath={`url(#${clipId})`}>
            {/* Vertical markers */}
            {vMarkers.map((m, idx) => {
              const sx = toSx(m.x);
              const alignRight = sx > padL + plotW * 0.62;
              return (
                <g key={`vm-${idx}`}>
                  <line
                    x1={sx}
                    y1={padT}
                    x2={sx}
                    y2={padT + plotH}
                    stroke={m.color}
                    strokeWidth="1"
                    strokeDasharray="3 3"
                    opacity="0.72"
                  />
                  <text
                    x={alignRight ? sx - 4 : sx + 4}
                    y={padT + 14 + idx * 17}
                    textAnchor={alignRight ? 'end' : 'start'}
                    fill={m.color}
                    stroke="#FFFFFF"
                    strokeWidth="3"
                    paintOrder="stroke"
                    className="font-mono text-[9.5px] font-semibold"
                  >
                    {m.label}
                  </text>
                </g>
              );
            })}

            {/* Lines */}
            {lines.map((line) => {
              const pathData = line.points
                .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y))
                .map((p, i) => `${i === 0 ? 'M' : 'L'}${toSx(p.x).toFixed(2)},${toSy(p.y).toFixed(2)}`)
                .join(' ');
              if (!pathData) return null;
              return (
                <path
                  key={line.id}
                  d={pathData}
                  fill="none"
                  stroke={line.color}
                  strokeWidth={line.strokeWidth ?? 2}
                  strokeDasharray={line.dashed ? '5 3.5' : undefined}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              );
            })}

            {/* Scatter PMF points */}
            {scatters.map((scatter) => (
              <g key={scatter.id}>
                {scatter.points.map((pt, idx) => (
                  <circle
                    key={idx}
                    cx={toSx(pt.x)}
                    cy={toSy(pt.y)}
                    r="3.1"
                    fill="#FFFFFF"
                    stroke={scatter.color}
                    strokeWidth="1.6"
                  />
                ))}
              </g>
            ))}

            {/* Hover crosshair */}
            {hoverX !== null && (
              <line
                x1={toSx(hoverX)}
                y1={padT}
                x2={toSx(hoverX)}
                y2={padT + plotH}
                stroke="#334155"
                strokeWidth="1"
                strokeDasharray="2 2"
                opacity="0.6"
              />
            )}
          </g>

          {/* Axis Labels */}
          <text
            x={padL + plotW / 2}
            y={height - 6}
            textAnchor="middle"
            className="fill-slate-600 text-[11px] font-medium"
          >
            {xLabel}
          </text>
          <text
            x={15}
            y={padT + plotH / 2}
            textAnchor="middle"
            transform={`rotate(-90, 15, ${padT + plotH / 2})`}
            className="fill-slate-600 text-[11px] font-medium"
          >
            {yLabel}
          </text>
        </svg>

        {/* Compact Monospace Crosshair HUD */}
        {hoverX !== null && hoverReadouts.length > 0 && (
          <div className="pointer-events-none absolute right-4 top-3 border border-slate-200 bg-white/95 px-2.5 py-1.5 font-mono text-[10.5px] shadow-xs tabular-nums">
            <div className="mb-1 border-b border-slate-100 pb-0.5 font-semibold text-slate-700">
              r = {hoverX.toFixed(3)} Å
            </div>
            {hoverReadouts.map((r) => (
              <div key={r.label} className="flex items-center justify-between gap-3">
                <span style={{ color: r.color }}>{r.label}</span>
                <span className="font-medium text-slate-900">{r.y.toFixed(yDecimals)}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

interface HistogramOverlayChartProps {
  title: string;
  xLabel: string;
  expBins: HistogramBin[];
  simBins?: HistogramBin[];
  expLabel?: string;
  simLabel?: string;
  barColor?: string;
  lineColor?: string;
  height?: number;
  xDecimals?: number;
}

export function HistogramOverlayChart({
  title,
  xLabel,
  expBins,
  simBins,
  expLabel = 'Exp.',
  simLabel = 'MD',
  barColor = '#CBD5E1',
  lineColor = '#2563EB',
  height = 190,
  xDecimals = 2,
}: HistogramOverlayChartProps) {
  const width = 360;
  const padL = 36;
  const padR = 14;
  const padT = 14;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const minX = expBins.length > 0 ? expBins[0].center : 0;
  const maxX = expBins.length > 1 ? expBins[expBins.length - 1].center : 1;
  const binStep = expBins.length > 1 ? expBins[1].center - expBins[0].center : 0.1;
  const xStart = minX - binStep * 0.5;
  const xEnd = maxX + binStep * 0.5;

  const toSx = (x: number) => padL + ((x - xStart) / Math.max(1e-6, xEnd - xStart)) * plotW;
  const toSy = (v: number) => padT + (1 - Math.max(0, Math.min(1.08, v)) / 1.08) * plotH;

  const xTicks = [xStart, xStart + (xEnd - xStart) * 0.33, xStart + (xEnd - xStart) * 0.67, xEnd];
  const barW = Math.max(1.5, plotW / Math.max(1, expBins.length) - 1);

  const simPath = useMemo(() => {
    if (!simBins || simBins.length === 0) return '';
    return simBins
      .map((b, i) => `${i === 0 ? 'M' : 'L'}${toSx(b.center).toFixed(2)},${toSy(b.value).toFixed(2)}`)
      .join(' ');
  }, [simBins, xStart, xEnd, plotW, plotH]);

  return (
    <div className="border border-slate-200 bg-white">
      <div className="flex items-center justify-between gap-2 border-b border-slate-200 px-3 py-2">
        <h4 className="truncate text-[11px] font-semibold uppercase tracking-wider text-slate-800">
          {title}
        </h4>
        <div className="flex shrink-0 items-center gap-2.5 whitespace-nowrap text-[10px] text-slate-500">
          <span className="inline-flex items-center gap-1">
            <span className="inline-block h-2.5 w-2.5 shrink-0" style={{ backgroundColor: barColor }} />
            {expLabel}
          </span>
          {simBins && (
            <span className="inline-flex items-center gap-1">
              <span className="inline-block h-0.5 w-3 shrink-0" style={{ backgroundColor: lineColor }} />
              {simLabel}
            </span>
          )}
        </div>
      </div>

      <div className="p-1.5">
        <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-label={title}>
          <rect x={padL} y={padT} width={plotW} height={plotH} fill="#FFFFFF" stroke="#E2E8F0" />

          {[0, 0.5, 1.0].map((v) => (
            <g key={v}>
              <line x1={padL} y1={toSy(v)} x2={padL + plotW} y2={toSy(v)} stroke="#F1F5F9" />
              <text
                x={padL - 5}
                y={toSy(v) + 3}
                textAnchor="end"
                className="fill-slate-400 font-mono text-[9px]"
              >
                {v.toFixed(1)}
              </text>
            </g>
          ))}

          {/* Experimental STEM histogram bars */}
          {expBins.map((b, idx) => {
            const x = toSx(b.center) - barW / 2;
            const y = toSy(b.value);
            const h = Math.max(0, padT + plotH - y);
            return (
              <rect
                key={idx}
                x={x}
                y={y}
                width={barW}
                height={h}
                fill={barColor}
                opacity="0.85"
              />
            );
          })}

          {/* Forward MD curve overlay */}
          {simPath && (
            <path
              d={simPath}
              fill="none"
              stroke={lineColor}
              strokeWidth="2"
              strokeLinejoin="round"
            />
          )}

          {xTicks.map((t, idx) => (
            <text
              key={idx}
              x={toSx(t)}
              y={padT + plotH + 12}
              textAnchor="middle"
              className="fill-slate-500 font-mono text-[9.5px]"
            >
              {t.toFixed(xDecimals)}
            </text>
          ))}

          <text
            x={padL + plotW / 2}
            y={height - 4}
            textAnchor="middle"
            className="fill-slate-600 text-[10px] font-medium"
          >
            {xLabel}
          </text>
        </svg>
      </div>
    </div>
  );
}
