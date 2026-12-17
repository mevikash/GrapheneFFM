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
  caption?: string;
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
  caption,
}: ScientificLineChartProps) {
  const [hoverX, setHoverX] = useState<number | null>(null);

  const maxLabelLen = lines.reduce((m, l) => Math.max(m, l.label.length), 0);
  const useDirectLabels = lines.length > 0 && lines.length <= 4 && maxLabelLen <= 22;
  const width = 640;
  const padL = 56;
  const padR = useDirectLabels ? Math.max(60, Math.ceil(maxLabelLen * 5.9) + 12) : 16;
  const padT = 14;
  const padB = 40;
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

  // Direct end-of-line labels replace a legend when the series count is small.
  const directLabels = useMemo(() => {
    if (!useDirectLabels) return [];
    const raw = lines
      .map((line) => {
        const visible = line.points.filter(
          (p) =>
            Number.isFinite(p.x) &&
            Number.isFinite(p.y) &&
            p.x >= xMin &&
            p.x <= xMax &&
            p.y >= yMin &&
            p.y <= yMax
        );
        if (visible.length === 0) return null;
        const last = visible.reduce((a, b) => (b.x > a.x ? b : a));
        return { id: line.id, label: line.label, color: line.color, sy: toSy(last.y) };
      })
      .filter((v): v is { id: string; label: string; color: string; sy: number } => v !== null)
      .sort((a, b) => a.sy - b.sy);
    const minGap = 11;
    for (let i = 1; i < raw.length; i++) {
      if (raw[i].sy - raw[i - 1].sy < minGap) raw[i].sy = raw[i - 1].sy + minGap;
    }
    const overflow = raw.length > 0 ? raw[raw.length - 1].sy - (padT + plotH) : 0;
    if (overflow > 0) for (const r of raw) r.sy -= overflow;
    return raw;
  }, [useDirectLabels, lines, xMin, xMax, yMin, yMax, plotH]);

  const showKey = (!useDirectLabels && lines.length > 0) || scatters.length > 0;

  return (
    <figure className="sci-figure m-0">
      <div className="relative">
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

          {/* Muted horizontal gridlines only */}
          {yTicks.map((yt, idx) => {
            const sy = toSy(yt);
            return (
              <g key={`yt-${idx}`}>
                <line x1={padL} y1={sy} x2={padL + plotW} y2={sy} stroke="#EEECE7" strokeWidth="1" />
                <line x1={padL - 4} y1={sy} x2={padL} y2={sy} stroke="#1A1A1A" strokeWidth="0.75" />
                <text
                  x={padL - 7}
                  y={sy + 3.5}
                  textAnchor="end"
                  fill="#6E6E6E"
                  className="font-mono text-[10px]"
                >
                  {yt.toFixed(yDecimals)}
                </text>
              </g>
            );
          })}

          {xTicks.map((xt, idx) => {
            const sx = toSx(xt);
            return (
              <g key={`xt-${idx}`}>
                <line x1={sx} y1={padT + plotH} x2={sx} y2={padT + plotH + 4} stroke="#1A1A1A" strokeWidth="0.75" />
                <text
                  x={sx}
                  y={padT + plotH + 16}
                  textAnchor="middle"
                  fill="#6E6E6E"
                  className="font-mono text-[10px]"
                >
                  {xt.toFixed(xDecimals)}
                </text>
              </g>
            );
          })}

          {/* Range-frame axes */}
          <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#1A1A1A" strokeWidth="0.75" />
          <line x1={padL} y1={padT + plotH} x2={padL + plotW} y2={padT + plotH} stroke="#1A1A1A" strokeWidth="0.75" />

          {/* Horizontal zero reference line */}
          {zeroLine && yMin < 0 && yMax > 0 && (
            <line
              x1={padL}
              y1={toSy(0)}
              x2={padL + plotW}
              y2={toSy(0)}
              stroke="#9E9B93"
              strokeWidth="0.75"
              strokeDasharray="3 3"
            />
          )}

          {/* Clipped Data Layer */}
          <g clipPath={`url(#${clipId})`}>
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
                    strokeWidth="0.75"
                    strokeDasharray="2 3"
                    opacity="0.8"
                  />
                  <text
                    x={alignRight ? sx - 4 : sx + 4}
                    y={padT + 12 + idx * 14}
                    textAnchor={alignRight ? 'end' : 'start'}
                    fill={m.color}
                    stroke="#FAF9F6"
                    strokeWidth="3"
                    paintOrder="stroke"
                    className="font-mono text-[9.5px]"
                  >
                    {m.label}
                  </text>
                </g>
              );
            })}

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
                  strokeWidth={Math.min(1.5, (line.strokeWidth ?? 2) * 0.7)}
                  strokeDasharray={line.dashed ? '4 3' : undefined}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              );
            })}

            {scatters.map((scatter) => (
              <g key={scatter.id}>
                {scatter.points.map((pt, idx) => (
                  <circle
                    key={idx}
                    cx={toSx(pt.x)}
                    cy={toSy(pt.y)}
                    r="2.4"
                    fill="#FAF9F6"
                    stroke={scatter.color}
                    strokeWidth="1"
                  />
                ))}
              </g>
            ))}

            {hoverX !== null && (
              <line
                x1={toSx(hoverX)}
                y1={padT}
                x2={toSx(hoverX)}
                y2={padT + plotH}
                stroke="#1A1A1A"
                strokeWidth="0.5"
                opacity="0.5"
              />
            )}
          </g>

          {/* Direct series labels */}
          {directLabels.map((d) => (
            <text
              key={`dl-${d.id}`}
              x={padL + plotW + 6}
              y={d.sy + 3.5}
              fill={d.color}
              className="font-sans text-[10px]"
            >
              {d.label}
            </text>
          ))}

          {/* Axis Labels */}
          <text
            x={padL + plotW / 2}
            y={height - 6}
            textAnchor="middle"
            fill="#525252"
            className="font-sans text-[10.5px]"
          >
            {xLabel}
          </text>
          <text
            x={13}
            y={padT + plotH / 2}
            textAnchor="middle"
            transform={`rotate(-90, 13, ${padT + plotH / 2})`}
            fill="#525252"
            className="font-sans text-[10.5px]"
          >
            {yLabel}
          </text>
        </svg>

        {hoverX !== null && hoverReadouts.length > 0 && (
          <div className="pointer-events-none absolute right-2 top-1 border-l border-[#1A1A1A] bg-[#FAF9F6]/95 px-2.5 py-1 font-mono text-[10.5px] tabular-nums">
            <div className="mb-0.5 text-[#525252]">r = {hoverX.toFixed(3)} Å</div>
            {hoverReadouts.map((r) => (
              <div key={r.label} className="flex items-center justify-between gap-3">
                <span style={{ color: r.color }}>{r.label}</span>
                <span className="text-[#1A1A1A]">{r.y.toFixed(yDecimals)}</span>
              </div>
            ))}
          </div>
        )}
      </div>

      {showKey && (
        <div className="mt-1 flex flex-wrap items-center gap-x-4 gap-y-1 pl-1 text-[10.5px] text-[#525252]">
          {!useDirectLabels &&
            lines.map((l) => (
              <span key={l.id} className="inline-flex items-center gap-1.5">
                <svg width="16" height="6" aria-hidden="true">
                  <line
                    x1="0"
                    y1="3"
                    x2="16"
                    y2="3"
                    stroke={l.color}
                    strokeWidth="1.4"
                    strokeDasharray={l.dashed ? '4 2.5' : undefined}
                  />
                </svg>
                <span>{l.label}</span>
              </span>
            ))}
          {scatters.map((s) => (
            <span key={s.id} className="inline-flex items-center gap-1.5">
              <svg width="8" height="8" aria-hidden="true">
                <circle cx="4" cy="4" r="2.6" fill="none" stroke={s.color} strokeWidth="1" />
              </svg>
              <span>{s.label}</span>
            </span>
          ))}
        </div>
      )}

      <figcaption className="fig-caption">
        <span className="fig-num" />
        <span className="fig-title">{title}.</span>
        {subtitle ? <> {subtitle}</> : null}
        {caption ? <> {caption}</> : null}
      </figcaption>
    </figure>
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
  barColor = '#D4D0C8',
  lineColor = '#1E3A5F',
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
    <figure className="sci-figure m-0">
      <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-label={title}>
        {[0, 0.5, 1.0].map((v) => (
          <g key={v}>
            <line x1={padL} y1={toSy(v)} x2={padL + plotW} y2={toSy(v)} stroke="#EEECE7" />
            <line x1={padL - 3} y1={toSy(v)} x2={padL} y2={toSy(v)} stroke="#1A1A1A" strokeWidth="0.75" />
            <text x={padL - 5} y={toSy(v) + 3} textAnchor="end" fill="#6E6E6E" className="font-mono text-[9px]">
              {v.toFixed(1)}
            </text>
          </g>
        ))}

        {/* Experimental STEM histogram bars */}
        {expBins.map((b, idx) => {
          const x = toSx(b.center) - barW / 2;
          const y = toSy(b.value);
          const h = Math.max(0, padT + plotH - y);
          return <rect key={idx} x={x} y={y} width={barW} height={h} fill={barColor} opacity="0.9" />;
        })}

        {/* Forward MD curve overlay */}
        {simPath && (
          <path d={simPath} fill="none" stroke={lineColor} strokeWidth="1.3" strokeLinejoin="round" />
        )}

        <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#1A1A1A" strokeWidth="0.75" />
        <line x1={padL} y1={padT + plotH} x2={padL + plotW} y2={padT + plotH} stroke="#1A1A1A" strokeWidth="0.75" />

        {xTicks.map((t, idx) => (
          <g key={idx}>
            <line x1={toSx(t)} y1={padT + plotH} x2={toSx(t)} y2={padT + plotH + 3} stroke="#1A1A1A" strokeWidth="0.75" />
            <text x={toSx(t)} y={padT + plotH + 13} textAnchor="middle" fill="#6E6E6E" className="font-mono text-[9.5px]">
              {t.toFixed(xDecimals)}
            </text>
          </g>
        ))}

        <text x={padL + plotW / 2} y={height - 4} textAnchor="middle" fill="#525252" className="font-sans text-[10px]">
          {xLabel}
        </text>

        {/* Direct key, top-right inside plot */}
        <g transform={`translate(${padL + plotW - 4}, ${padT + 8})`}>
          <rect x={-8} y={-5} width={6} height={6} fill={barColor} />
          <text x={-12} y={1} textAnchor="end" fill="#525252" className="font-sans text-[9.5px]">
            {expLabel}
          </text>
          {simBins && (
            <>
              <line x1={-9} y1={12} x2={-1} y2={12} stroke={lineColor} strokeWidth="1.3" />
              <text x={-12} y={15} textAnchor="end" fill="#525252" className="font-sans text-[9.5px]">
                {simLabel}
              </text>
            </>
          )}
        </g>
      </svg>
      <figcaption className="fig-caption text-[13px]">
        <span className="fig-num" />
        <span className="fig-title">{title}.</span>
      </figcaption>
    </figure>
  );
}
