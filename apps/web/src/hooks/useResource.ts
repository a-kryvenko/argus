"use client";
import { useEffect, useMemo, useState } from "react";
import { useDemo } from "../app/demo/_components/DemoContext";
import { freshResource, loadResource } from "../lib/resourceCache";

/** Starts from a response younger than a minute when another page already loaded it; refreshes and retries always request. In the replay the archive answers instead. */
export function useResource<T>(path: string, refreshMs?: number) {
  const demo = useDemo();
  const read = demo?.read;
  const archived = useMemo(() => read?.(path) as T | undefined, [read, path]);
  const live = !read;
  const [attempt, setAttempt] = useState(0);
  const [state, setState] = useState<{
    path: string;
    attempt: number;
    data: T | null;
    error: string | null;
  } | null>(() => {
    const kept = freshResource<T>(path);
    return kept ? { path, attempt: 0, data: kept.data, error: null } : null;
  });
  useEffect(() => {
    if (!refreshMs || !live) return;
    const timer = setInterval(() => setAttempt(value => value + 1), refreshMs);
    return () => clearInterval(timer);
  }, [refreshMs, live]);
  useEffect(() => {
    if (!live) return;
    const controller = new AbortController();
    let active = true;
    const timeout = setTimeout(() => controller.abort(), 20000);
    const kept = attempt === 0 ? freshResource<T>(path) : undefined;
    (kept ? Promise.resolve(kept) : loadResource<T>(path, { signal: controller.signal }))
      .then(({ data }) => {
        if (active) setState({ path, attempt, data, error: null });
      })
      .catch(() => {
        if (active)
          setState({
            path,
            attempt,
            data: null,
            error: "Could not load data. Please try again.",
          });
      })
      .finally(() => clearTimeout(timeout));
    return () => {
      active = false;
      clearTimeout(timeout);
      controller.abort();
    };
  }, [path, attempt, live]);
  if (demo) return {
    data: archived ?? null,
    error: archived ? null : "The replay has no release for this hour.",
    retry: demo.retry,
  };
  const current =
    state?.path === path && state.attempt === attempt ? state : null;
  return {
    data: current?.data ?? null,
    error: current?.error ?? null,
    retry: () => setAttempt((value) => value + 1),
  };
}
