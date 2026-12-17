import { Download } from 'lucide-react';

export type LabTab =
  | 'stem'
  | 'mace'
  | 'potentials'
  | 'md'
  | 'dynamics'
  | 'benchmarks';

interface TopBarProps {
  activeTab: LabTab;
  onSelectTab: (tab: LabTab) => void;
  onExportJson: () => void;
  fovNm?: number;
  frameCount?: number;
}

const TABS: { id: LabTab; label: string }[] = [
  { id: 'stem', label: 'STEM & Lattice' },
  { id: 'mace', label: 'MACE & MCP Agent' },
  { id: 'potentials', label: 'Potentials & LLM Tune' },
  { id: 'md', label: 'MD Validation' },
  { id: 'dynamics', label: 'Si Dynamics' },
  { id: 'benchmarks', label: 'Benchmarks & Code' },
];

export function TopBar({
  activeTab,
  onSelectTab,
  onExportJson,
  fovNm,
  frameCount,
}: TopBarProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white">
      <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between gap-3 px-4 sm:px-6">
        {/* Zone 1: Brand Identity */}
        <div className="flex min-w-0 items-center gap-3">
          <div
            aria-hidden="true"
            className="flex h-7 w-7 shrink-0 items-center justify-center border border-slate-300 bg-slate-900 text-xs font-mono font-semibold text-white"
          >
            Si
          </div>
          <div className="min-w-0">
            <h1 className="truncate text-sm font-semibold tracking-tight text-slate-900">
              Graphene Force-Field Lab
            </h1>
            <p className="hidden truncate font-mono text-[11px] text-slate-500 sm:block tabular-nums">
              3DStack13-1 · {frameCount ?? 50} STEM frames
              {fovNm ? ` · ${fovNm.toFixed(2)} nm FOV` : ''}
            </p>
          </div>
        </div>

        {/* Zone 2: Primary Navigation Tabs */}
        <nav
          aria-label="Analysis workstations"
          role="tablist"
          className="hidden items-center gap-0.5 lg:flex"
        >
          {TABS.map((tab) => {
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                role="tab"
                type="button"
                aria-selected={isActive}
                onClick={() => onSelectTab(tab.id)}
                className={`whitespace-nowrap border-b-2 px-2 py-4 text-[11.5px] font-medium transition-colors xl:px-2.5 xl:text-xs ${
                  isActive
                    ? 'border-blue-600 text-blue-700'
                    : 'border-transparent text-slate-600 hover:border-slate-300 hover:text-slate-900'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: Single Primary Action */}
        <div className="flex shrink-0 items-center">
          <button
            type="button"
            onClick={onExportJson}
            className="inline-flex items-center gap-1.5 border border-blue-600 bg-blue-600 px-3 py-1.5 text-xs font-medium text-white transition-colors hover:bg-blue-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Export Report</span>
          </button>
        </div>
      </div>

      {/* Responsive Tablet/Mobile Tab Strip */}
      <nav
        aria-label="Analysis workstations mobile"
        role="tablist"
        className="flex overflow-x-auto border-t border-slate-200 bg-slate-50 px-2 lg:hidden"
      >
        {TABS.map((tab) => {
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              role="tab"
              type="button"
              aria-selected={isActive}
              onClick={() => onSelectTab(tab.id)}
              className={`shrink-0 whitespace-nowrap border-b-2 px-2.5 py-2 text-[11px] font-medium transition-colors ${
                isActive
                  ? 'border-blue-600 text-blue-700'
                  : 'border-transparent text-slate-600 hover:text-slate-900'
              }`}
            >
              {tab.label}
            </button>
          );
        })}
      </nav>
    </header>
  );
}
