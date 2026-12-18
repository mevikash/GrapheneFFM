import React from 'react';
import { AlertTriangle } from 'lucide-react';

interface ErrorBoundaryProps {
  /** Shown in the fallback so the user knows which part failed. */
  label: string;
  children: React.ReactNode;
}

interface ErrorBoundaryState {
  error: Error | null;
}

/** Keeps a crash in one view from unmounting the whole app; offers a retry. */
export class ErrorBoundary extends React.Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    console.error(`[${this.props.label}]`, error, info.componentStack);
  }

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    return (
      <div role="alert" className="my-4 flex items-start gap-2 border border-rose-300 bg-rose-50 px-3 py-2.5 text-[12px] text-rose-900">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
        <div className="min-w-0 flex-1">
          <div className="font-semibold">{this.props.label} failed to render</div>
          <div className="mt-0.5 break-words font-mono text-[11px]">{error.message}</div>
          <button
            type="button"
            onClick={() => this.setState({ error: null })}
            className="mt-2 border border-rose-700 bg-rose-700 px-2.5 py-1 text-[11px] font-medium text-white"
          >
            Retry
          </button>
        </div>
      </div>
    );
  }
}
