export type LabTab =
  | 'stem'
  | 'mace'
  | 'potentials'
  | 'md'
  | 'dynamics'
  | 'reference'
  | 'benchmarks';

interface TopBarProps {
  activeTab: LabTab;
  onSelectTab: (tab: LabTab) => void;
  onExportJson: () => void;
  fovNm?: number;
  frameCount?: number;
}

export const TABS: { id: LabTab; label: string; numeral: string }[] = [
  { id: 'stem', label: 'STEM & Lattice', numeral: 'I' },
  { id: 'mace', label: 'Defect Agent', numeral: 'II' },
  { id: 'potentials', label: 'Potentials', numeral: 'III' },
  { id: 'md', label: 'MD', numeral: 'IV' },
  { id: 'dynamics', label: 'Si Dynamics', numeral: 'V' },
  { id: 'reference', label: 'MACE Reference', numeral: 'VI' },
  { id: 'benchmarks', label: 'Validation & Code', numeral: 'VII' },
];

export function TopBar({
  activeTab,
  onSelectTab,
  onExportJson,
  fovNm,
  frameCount,
}: TopBarProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-[#E5E5E5] bg-[#FAF9F6]">
      <div className="mx-auto flex h-14 max-w-[1360px] items-center justify-between gap-6 px-5 sm:px-8">
        {/* Serif masthead wordmark */}
        <div className="flex min-w-0 items-baseline gap-3">
          <span className="whitespace-nowrap font-serif text-lg font-semibold tracking-[-0.01em] text-[#1A1A1A] sm:text-[19px]">
            Graphene <span className="font-normal italic text-[#525252]">Force-Field Lab</span>
          </span>
          <span className="hidden truncate font-mono text-[11px] text-[#6E6E6E] tabular-nums xl:inline">
            3DStack13-1 · {frameCount ?? 50} frames
            {fovNm ? ` · ${fovNm.toFixed(2)} nm` : ''}
          </span>
        </div>

        {/* Section navigation */}
        <nav
          aria-label="Analysis sections"
          role="tablist"
          className="hidden items-center gap-5 text-[13px] lg:flex xl:gap-6"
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
                className={`relative inline-flex h-14 items-center whitespace-nowrap transition-colors ${
                  isActive ? 'font-medium text-[#1E3A5F]' : 'text-[#525252] hover:text-[#1A1A1A]'
                }`}
              >
                {tab.label}
                {isActive && (
                  <span aria-hidden="true" className="absolute inset-x-0 bottom-0 h-[1.5px] bg-[#1E3A5F]" />
                )}
              </button>
            );
          })}
        </nav>

        <button
          type="button"
          onClick={onExportJson}
          className="shrink-0 whitespace-nowrap border border-[#1A1A1A] px-3.5 py-1.5 text-[12px] font-medium text-[#1A1A1A] transition-colors hover:border-[#1E3A5F] hover:bg-[#1E3A5F] hover:text-white"
        >
          Export Report
        </button>
      </div>

      {/* Compact tablet / mobile navigation */}
      <nav
        aria-label="Analysis sections mobile"
        role="tablist"
        className="flex items-center gap-5 overflow-x-auto border-t border-[#E5E5E5] px-5 lg:hidden"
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
              className={`shrink-0 whitespace-nowrap border-b-[1.5px] py-2.5 text-xs transition-colors ${
                isActive
                  ? 'border-[#1E3A5F] font-medium text-[#1E3A5F]'
                  : 'border-transparent text-[#525252] hover:text-[#1A1A1A]'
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
