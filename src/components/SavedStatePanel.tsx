import { useRef, useState } from 'react';
import { Upload } from 'lucide-react';
import type { ImportKind, ImportResult } from '../physics/savedState';

const KIND_LABEL: Record<ImportKind, string> = {
  traces_json: 'Traces JSON',
  si_objects_csv: 'All Si Objects CSV',
  roi_boxes_csv: 'ROI Boxes CSV',
};

export interface ImportReport {
  files: { name: string; kind: ImportKind; reviews: number; boxes: number; runs: number; skipped: number }[];
  errors: string[];
  added: { reviews: number; boxes: number; runs: number };
  merged: { reviews: number; boxes: number; runs: number };
}

interface SavedStatePanelProps {
  counts: { reviews: number; boxes: number; runs: number };
  persisted: boolean;
  onImport: (files: { name: string; text: string }[]) => ImportReport;
  onClear: () => void;
}

export function summariseImport(results: ImportResult[]): ImportReport['files'] {
  return results.map((r) => ({
    name: r.fileName,
    kind: r.kind,
    reviews: Object.keys(r.reviewedSites).length,
    boxes: r.boundingBoxes.length,
    runs: r.agentRuns.length,
    skipped: r.skipped.length,
  }));
}

export function SavedStatePanel({ counts, persisted, onImport, onClear }: SavedStatePanelProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [report, setReport] = useState<ImportReport | null>(null);
  const [busy, setBusy] = useState(false);
  const hasState = counts.reviews + counts.boxes + counts.runs > 0;

  const handleFiles = async (list: FileList | null) => {
    if (!list || list.length === 0) return;
    setBusy(true);
    try {
      const files = await Promise.all([...list].map(async (f) => ({ name: f.name, text: await f.text() })));
      setReport(onImport(files));
    } finally {
      setBusy(false);
      if (inputRef.current) inputRef.current.value = '';
    }
  };

  return (
    <section aria-labelledby="restore-heading" className="mb-8 border-y border-slate-300 py-4">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="max-w-[80ch]">
          <div className="kicker">Optional</div>
          <h2 id="restore-heading" className="mt-0.5 font-serif text-[16px] font-medium leading-snug text-slate-900">
            Restore saved analysis
          </h2>
          <p className="mt-1 text-[12px] leading-relaxed text-slate-600">
            Upload a Traces JSON, All Si Objects CSV or ROI Boxes CSV, separately or together, exported from this
            dataset. Reviews, boxes and traces are also kept in this browser between reloads; downloads remain your
            portable backup. The CSV restores review summaries only (no traces). Imported model output is not ground
            truth.
          </p>
          <p className="mt-1.5 font-mono text-[11px] tabular-nums text-slate-500">
            In this session: {counts.reviews} reviews · {counts.boxes} boxes · {counts.runs} traces
            {hasState && (persisted ? ' · saved in this browser' : ' · browser storage unavailable')}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <input
            ref={inputRef}
            id="restore-files"
            type="file"
            multiple
            accept=".json,.csv,application/json,text/csv"
            className="sr-only"
            onChange={(e) => handleFiles(e.target.files)}
          />
          <label
            htmlFor="restore-files"
            className="inline-flex cursor-pointer items-center gap-1.5 border border-slate-900 px-3 py-1.5 text-[12px] font-medium text-slate-900 hover:bg-slate-900 hover:text-white"
          >
            <Upload className="h-3.5 w-3.5" aria-hidden="true" />
            {busy ? 'Reading…' : 'Upload saved files'}
          </label>
          {hasState && (
            <button
              type="button"
              onClick={() => {
                if (window.confirm('Remove all reviews, boxes and traces from this session and this browser? Downloaded files are not affected.')) {
                  onClear();
                  setReport(null);
                }
              }}
              className="border border-slate-300 px-3 py-1.5 text-[12px] text-slate-700 hover:border-slate-900"
            >
              Clear saved data
            </button>
          )}
        </div>
      </div>

      {report && (
        <div role="status" className="mt-3 border-l border-slate-300 pl-3 text-[12px] leading-relaxed text-slate-700">
          {report.files.length > 0 && (
            <p>
              Imported {report.files.length} file{report.files.length === 1 ? '' : 's'}: {report.added.reviews} new
              reviews, {report.added.boxes} new boxes, {report.added.runs} new traces
              {report.merged.reviews + report.merged.boxes + report.merged.runs > 0 &&
                ` (${report.merged.reviews + report.merged.boxes + report.merged.runs} duplicates merged; a trace replaces a CSV summary)`}
              .
            </p>
          )}
          <ul className="mt-1 font-mono text-[11px] text-slate-500">
            {report.files.map((f) => (
              <li key={f.name}>
                {f.name} · {KIND_LABEL[f.kind]} · {f.reviews} reviews, {f.boxes} boxes, {f.runs} traces
                {f.skipped > 0 && <span className="text-amber-700"> · {f.skipped} skipped</span>}
              </li>
            ))}
            {report.errors.map((e) => (
              <li key={e} className="text-rose-700">
                {e}
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
