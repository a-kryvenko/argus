import { useSyncExternalStore } from "react";

const subscribe = (onChange: () => void) => {
  window.addEventListener("hashchange", onChange);
  return () => window.removeEventListener("hashchange", onChange);
};

let token = "";
function readToken() {
  const { hash } = window.location;
  // The "Skip to…" link of WorkspaceShell also changes the hash; the page keeps the token it was opened with.
  if (hash !== "#content") token = hash.slice(1);
  return token;
}

/** The secret after # in an emailed link: empty without one, null until the page runs in the browser. */
export const useLinkToken = () => useSyncExternalStore<string | null>(subscribe, readToken, () => null);
