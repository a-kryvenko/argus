"use client";
import Link from "next/link";
import { useState } from "react";
import { BellOff, Loader2 } from "lucide-react";
import { Button } from "@/app/dashboard/_components/ui/button";
import { Message, Pending } from "../_components/presentation";
import { useLinkToken } from "../_lib/link-token";
import type { NotificationKind } from "../_lib/push";
import { dashboardRequest } from "../session";

const stopped: Record<NotificationKind, string> = {
  storm: "You will no longer get emails about geomagnetic storms.",
  cme: "You will no longer get emails about CME arrivals.",
  wind: "You will no longer get emails about high-speed solar wind.",
};

export default function Unsubscribe() {
  const token = useLinkToken();
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState("");
  const [error, setError] = useState("");

  async function stop(value: string) {
    setBusy(true);
    setError("");
    try {
      const { kind } = await dashboardRequest<{ kind: NotificationKind | null }>(
        `/notifications/unsubscribe?token=${encodeURIComponent(value)}`, "POST");
      setDone(kind ? stopped[kind] : "These emails are already off.");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not stop the emails");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="dashboard-login">
      <div className="login-card">
        <div className="mb-6 flex items-center gap-3 text-xs uppercase tracking-widest text-muted-foreground"><BellOff className="size-4 text-primary" />Notifications</div>
        <h1 className="mb-6 text-2xl font-semibold tracking-tight">Stop these emails</h1>
        {token === null ? <Pending /> : <div className="space-y-5">
          {done ? <Message success>{done}</Message>
            : !token ? <Message>This link is incomplete. Open the whole link from the email.</Message>
            : <>
              {error && <Message>{error}</Message>}
              <Button className="h-10 w-full" disabled={busy} onClick={() => stop(token)}>{busy && <Loader2 className="animate-spin" />}Stop emails about this event type</Button>
            </>}
        </div>}
        <p className="mt-6 text-xs leading-relaxed text-muted-foreground">
          Other notifications stay on. Change them in <Link className="text-primary underline" href="/dashboard/settings">Settings</Link>.
        </p>
      </div>
    </main>
  );
}
