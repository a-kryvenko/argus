"use client";
import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { usePathname } from "next/navigation";
import { ApiError, apiRequest } from "../../lib/http";

export type User = {
  id: number;
  username: string;
  active: boolean;
  email: string | null;
  email_verified: boolean;
  /** Empty for accounts created before registration opened. */
  created_at: string | null;
  groups: string[];
  permissions: string[];
};
const SessionContext = createContext<{ user: User | null; setUser: (user: User | null) => void }>({
  user: null,
  setUser: () => {},
});
export const useSession = () => useContext(SessionContext).user;
export const useSetSession = () => useContext(SessionContext).setUser;

/** Holds the signed-in user for the whole site. Public pages check on entry and on return to the tab; the dashboard keeps checking in DashboardShell. */
export function SessionProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const area = usePathname().split("/")[1];
  const publicPage = area !== "dashboard" && area !== "demo";
  useEffect(() => {
    if (!publicPage) return;
    let disposed = false;
    const check = () => dashboardRequest<User>("/me").then(value => {
      if (!disposed) setUser(value);
    }).catch((e: unknown) => {
      // A public page works without the dashboard service, so other failures change nothing.
      if (!disposed && e instanceof ApiError && e.status === 401) setUser(null);
    });
    void check();
    // Another account may have signed in or out in a different tab.
    window.addEventListener("focus", check);
    return () => { disposed = true; window.removeEventListener("focus", check); };
  }, [publicPage]);
  const session = useMemo(() => ({ user, setUser }), [user]);
  return <SessionContext value={session}>{children}</SessionContext>;
}

export function dashboardRequest<T>(
  path: string,
  method = "GET",
  body?: unknown,
): Promise<T> {
  return apiRequest<T>(`/dashboard${path}`, {
    method,
    cache: "no-store",
    credentials: "same-origin",
    ...(body === undefined
      ? {}
      : {
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }),
  });
}
