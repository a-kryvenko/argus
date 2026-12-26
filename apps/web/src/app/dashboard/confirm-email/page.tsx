"use client";
import Link from "next/link";
import { useState } from "react";
import { Loader2, MailCheck } from "lucide-react";
import { Button } from "@/app/dashboard/_components/ui/button";
import { ApiError } from "@/lib/http";
import { Message, Pending } from "../_components/presentation";
import { useLinkToken } from "../_lib/link-token";
import { dashboardRequest, useSetSession, type User } from "../session";

export default function ConfirmEmail() {
  const token = useLinkToken();
  const setUser = useSetSession();
  const [busy, setBusy] = useState(false);
  const [confirmed, setConfirmed] = useState("");
  const [error, setError] = useState("");

  async function confirm() {
    setBusy(true);
    setError("");
    try {
      const user = await dashboardRequest<User>("/me/confirm-email", "POST", { token });
      setUser(user);
      setConfirmed(user.email ?? "");
    } catch (e) {
      setError(e instanceof ApiError && e.status === 401
        ? "Sign in to the account with this email first, then open the link again."
        : e instanceof Error ? e.message : "Could not confirm the email");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="dashboard-login">
      <div className="login-card">
        <div className="mb-6 flex items-center gap-3 text-xs uppercase tracking-widest text-muted-foreground"><MailCheck className="size-4 text-primary" />Account email</div>
        <h1 className="mb-6 text-2xl font-semibold tracking-tight">Confirm your email</h1>
        {token === null ? <Pending /> : <div className="space-y-5">
          {confirmed ? <Message success>{confirmed} is confirmed.</Message>
            : !token ? <Message>This link is incomplete. Open the whole link from the email.</Message>
            // Mail scanners open links, so only a click confirms.
            : <>
              {error && <Message>{error}</Message>}
              <Button className="h-10 w-full" disabled={busy} onClick={confirm}>{busy && <Loader2 className="animate-spin" />}Confirm email</Button>
            </>}
        </div>}
        <p className="mt-6 text-xs leading-relaxed text-muted-foreground">
          {confirmed ? <Link className="text-primary underline" href="/dashboard">Open the dashboard</Link>
            : <><Link className="text-primary underline" href="/dashboard/login">Sign in</Link> or request a new link in <Link className="text-primary underline" href="/dashboard/settings">Settings</Link>.</>}
        </p>
      </div>
    </main>
  );
}
