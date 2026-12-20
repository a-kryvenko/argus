import { useCallback, useEffect, useState } from 'react';
import type { DemoIssue, DemoPageBundle } from '../_lib/replay';

type IssueFailure = { key: string; attempt: number; reload: boolean };
type DisplayedIssue = { scope: string; offset: number; data: DemoIssue };

export function useDemoIssue(bundle: DemoPageBundle | null, sectionPath: string, offset: number) {
  const [issues, setIssues] = useState(() => new Map<string, DemoIssue>());
  const [failure, setFailure] = useState<IssueFailure>();
  const [attempt, setAttempt] = useState(0);
  const event = bundle?.event.id;
  const version = bundle?.event.generated_at;
  const initial = bundle?.initialIssue;
  const scope = version && initial ? `${event}:${version}:${sectionPath}` : null;
  const [displayed, setDisplayed] = useState<DisplayedIssue>();
  const request = initial && event && version
    ? `/demo/${event}/data?${new URLSearchParams({ section: sectionPath, offset: String(offset), version })}`
    : null;
  const issue = initial?.offset === offset ? initial.data : request ? issues.get(request) : undefined;
  const error = failure?.key === request && failure.attempt === attempt ? failure : undefined;
  const retry = useCallback(() => setAttempt(current => current + 1), []);

  // Keep the issue and the observation cutoff on the same hour until its replacement is ready.
  if (scope && issue && (displayed?.scope !== scope || displayed.offset !== offset || displayed.data !== issue)) {
    setDisplayed({ scope, offset, data: issue });
  }
  const retained = displayed?.scope === scope ? displayed : initial;

  useEffect(() => {
    if (!request || issue || error) return;
    const key = request;
    const controller = new AbortController();
    async function load() {
      let reload = false;
      try {
        const response = await fetch(key, { signal: controller.signal });
        reload = response.status === 409;
        if (!response.ok) throw new Error('Demo issue request failed');
        const data = await response.json() as DemoIssue;
        if (!controller.signal.aborted) setIssues(current => new Map(current).set(key, data));
      } catch {
        if (!controller.signal.aborted) setFailure({ key, attempt, reload });
      }
    }
    void load();
    return () => controller.abort();
  }, [request, issue, error, attempt]);

  return {
    issue: issue ?? retained?.data,
    displayedOffset: issue || !request ? offset : retained?.offset ?? offset,
    error,
    loading: !!request && !issue && !error,
    retry,
  };
}
