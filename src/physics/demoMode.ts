// Static (GitHub Pages) builds have no Node or Python server. With VITE_DEMO_MODE=1 the LLM features
// show a recorded agent run instead of calling /api/*. Refresh it with scripts/update_demo_run.sh.
export const DEMO_MODE = import.meta.env?.VITE_DEMO_MODE === '1';

export const DEMO_RUN_URL = './demo/agent_run.json';
export const DEMO_REPORT_HTML_URL = './demo/agent_run.html';
