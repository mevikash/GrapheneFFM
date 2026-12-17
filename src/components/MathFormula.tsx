import katex from 'katex';
import { useMemo } from 'react';

interface MathFormulaProps {
  latex: string;
  displayMode?: boolean;
  className?: string;
}

export function MathFormula({
  latex,
  displayMode = false,
  className = '',
}: MathFormulaProps) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(latex, {
        displayMode,
        throwOnError: false,
        strict: false,
        output: 'html',
      });
    } catch {
      return latex;
    }
  }, [latex, displayMode]);

  if (displayMode) {
    return (
      <div
        className={`overflow-x-auto py-1 text-slate-800 [&_.katex-display]:my-0.5 [&_.katex]:text-[0.92rem] ${className}`}
        dangerouslySetInnerHTML={{ __html: html }}
      />
    );
  }

  return (
    <span
      className={`inline-block align-baseline [&_.katex]:text-[0.95em] ${className}`}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
