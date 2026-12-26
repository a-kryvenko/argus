"use client";
import { useEffect, useRef, useState } from "react";
import { Message } from "../_components/presentation";

type TurnstileApi = {
  render: (container: HTMLElement, options: Record<string, unknown>) => string;
  remove: (widget: string) => void;
};
declare global {
  interface Window { turnstile?: TurnstileApi }
}

const SCRIPT = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
// The narrowest box the full-width widget fits.
const FLEXIBLE_WIDTH = 300;
let loading: Promise<TurnstileApi> | null = null;

function loadTurnstile(): Promise<TurnstileApi> {
  loading ??= new Promise<TurnstileApi>((resolve, reject) => {
    const script = document.createElement("script");
    const fail = () => { loading = null; script.remove(); reject(new Error("Turnstile did not load")); };
    script.src = SCRIPT;
    script.onload = () => window.turnstile ? resolve(window.turnstile) : fail();
    script.onerror = fail;
    document.head.append(script);
  });
  return loading;
}

/** Cloudflare's check for bots. Reports a single-use token, or an empty one when it expires. */
export default function Turnstile({ siteKey, onToken }: { siteKey: string; onToken: (token: string) => void }) {
  const box = useRef<HTMLDivElement>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const container = box.current;
    if (!container) return;
    let disposed = false;
    let remove = () => {};
    loadTurnstile().then(api => {
      if (disposed) return;
      const widget = api.render(container, {
        sitekey: siteKey,
        theme: "light",
        size: container.clientWidth < FLEXIBLE_WIDTH ? "compact" : "flexible",
        callback: (token: string) => { setFailed(false); onToken(token); },
        "expired-callback": () => onToken(""),
        "error-callback": () => { onToken(""); setFailed(true); },
      });
      remove = () => api.remove(widget);
    }).catch(() => { if (!disposed) setFailed(true); });
    return () => { disposed = true; remove(); };
  }, [siteKey, onToken]);
  return <>
    <div ref={box} />
    {failed && <Message>The security check did not load. Turn off content blocking for this page and reload it.</Message>}
  </>;
}
