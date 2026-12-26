"use client";
import { useEffect, useState } from "react";
import { freshResource, loadResource } from "../lib/resourceCache";

/** Starts from a response younger than a minute when another page already loaded it; refreshes and retries always request. */
export function useResource<T>(path: string, refreshMs?: number) {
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
    if (!refreshMs) return;
    const timer = setInterval(() => setAttempt(value => value + 1), refreshMs);
    return () => clearInterval(timer);
  }, [refreshMs]);
  useEffect(() => {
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
  }, [path, attempt]);
  const current =
    state?.path === path && state.attempt === attempt ? state : null;
  return {
    data: current?.data ?? null,
    error: current?.error ?? null,
    retry: () => setAttempt((value) => value + 1),
  };
}
