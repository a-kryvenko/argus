'use client';
import { useEffect, useMemo, useState } from 'react';
import { useDemo } from '@/app/demo/_components/DemoContext';
import { FRESH_MS, freshResource, loadResource } from '@/lib/resourceCache';

export type QueryResult<T> = {
  data?: T; receivedAt?: number; failed: boolean; loading: boolean;
  /** From the replay's hourly archive instead of the live service. */
  archived?: boolean;
};
export type HistoryWindow = { from: string; to: string };

function resourcePath(path: string, from?: string, to?: string) {
  const url = new URL(path, 'http://local');
  if (from && to) {
    url.searchParams.set('from', from);
    url.searchParams.set('to', to);
  }
  return url.pathname + url.search;
}

// One request at a time, keep the previous response on failure, discard responses
// from an old period. History views receive one shared UTC window from the page.
// A response younger than a minute is reused; the next request waits until it is `refreshMs` old.
// Failed requests are repeated after a minute.
// In the replay the archive answers instead, and nothing is requested.
export function useLiveQuery<T>(path: string | null, range?: HistoryWindow, refreshMs = FRESH_MS): QueryResult<T> {
  const from = range?.from, to = range?.to;
  const demo = useDemo();
  const read = demo?.read, simulated = demo?.now;
  const archived = useMemo<QueryResult<T> | undefined>(() => {
    if (!read) return undefined;
    const data = path === null ? undefined : read(path, from && to ? { from, to } : undefined) as T | undefined;
    return { data, receivedAt: simulated, failed: path !== null && data === undefined, loading: false, archived: true };
  }, [read, simulated, path, from, to]);
  const live = !read;
  // Keep the last successful response while the same period advances, but never
  // display a previous 24-hour response under a newly selected 3-day period.
  const key = `${path}:${from && to ? Date.parse(to) - Date.parse(from) : ''}`;
  const [state, setState] = useState<QueryResult<T> & { key: string }>(() => {
    const kept = path ? freshResource<T>(resourcePath(path, from, to)) : undefined;
    return { ...kept, key, failed: false, loading: !kept };
  });
  useEffect(() => {
    if (!path || !live) return;
    const url = resourcePath(path, from, to);
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      let nextIn = FRESH_MS;
      try {
        const resource = freshResource<T>(url) ?? await loadResource<T>(url, { signal: controller.signal, cache: 'no-store' });
        if (controller.signal.aborted) return;
        setState({ ...resource, key, failed: false, loading: false });
        nextIn = refreshMs - (Date.now() - resource.receivedAt);
      } catch {
        if (controller.signal.aborted) return;
        setState(previous => ({ ...(previous.key === key ? previous : {}), key, failed: true, loading: false }));
      }
      timer = setTimeout(refresh, nextIn);
    }
    // Cancel the initial load if the effect is cleaned up before it starts.
    timer = setTimeout(() => { void refresh(); }, 0);
    return () => { controller.abort(); clearTimeout(timer); };
  }, [path, from, to, key, refreshMs, live]);
  if (archived) return archived;
  return state.key === key ? state : { failed: false, loading: true };
}
