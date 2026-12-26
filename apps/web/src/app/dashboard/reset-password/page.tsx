"use client";
import Link from "next/link";
import { useState, type ReactNode } from "react";
import { KeyRound, Loader2 } from "lucide-react";
import { Button } from "@/app/dashboard/_components/ui/button";
import { Input } from "@/app/dashboard/_components/ui/input";
import { Label } from "@/app/dashboard/_components/ui/label";
import { contactEmail } from "@/contact";
import { fullEmail, Message, Pending } from "../_components/presentation";
import { useLinkToken } from "../_lib/link-token";
import { dashboardRequest, useSetSession } from "../session";

/** One step of the reset. The form gives way to `done` after `save` succeeds. */
function Step({ intro, action, help, done, save, children }: {
  intro: string;
  action: string;
  help: ReactNode;
  done: ReactNode;
  save: (values: FormData) => Promise<void>;
  children: ReactNode;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState(false);
  if (saved) return <Message success>{done}</Message>;
  return <>
    <p className="mb-6 text-sm text-muted-foreground">{intro}</p>
    <form className="space-y-5" onSubmit={async event => {
      event.preventDefault();
      const values = new FormData(event.currentTarget);
      setBusy(true);
      setError("");
      try {
        await save(values);
        setSaved(true);
      } catch (e) {
        setError(e instanceof Error ? e.message : "Could not reset the password");
      } finally {
        setBusy(false);
      }
    }}>
      {children}
      {error && <Message>{error}</Message>}
      <Button className="h-10 w-full" disabled={busy}>{busy && <Loader2 className="animate-spin" />}{action}</Button>
    </form>
    <p className="mt-6 text-xs leading-relaxed text-muted-foreground">{help}</p>
  </>;
}

const RequestLink = () => <Step intro="We will email you a link to choose a new password." action="Send the link"
  help={<>No email on your account? <a className="text-primary underline" href={`mailto:${contactEmail}`}>Contact us</a>. Remembered it? <Link className="text-primary underline" href="/dashboard/login">Sign in</Link></>}
  done="If an account uses this email, the link is on its way. It works for 1 hour. Check the spam folder too."
  save={async values => { await dashboardRequest("/password-reset", "POST", { email: values.get("email") }); }}>
  <div className="space-y-2">
    <Label htmlFor="email">Email</Label>
    <Input id="email" name="email" type="email" autoComplete="email" required maxLength={254} {...fullEmail} className="h-10" />
  </div>
</Step>;

function NewPassword({ token }: { token: string }) {
  const setUser = useSetSession();
  return <Step intro="This signs you out on all your devices." action="Change password"
    help={<>The link does not work? <a className="text-primary underline" href="#">Request a new one</a>.</>}
    done={<>Password changed. <Link className="underline" href="/dashboard/login">Sign in</Link></>}
    save={async values => {
      await dashboardRequest("/password-reset/confirm", "POST", { token, password: values.get("password") });
      setUser(null);
    }}>
    <div className="space-y-2">
      <Label htmlFor="password">New password</Label>
      <Input id="password" name="password" type="password" autoComplete="new-password" required minLength={12} maxLength={256}
        aria-describedby="password-hint" className="h-10" />
      <p id="password-hint" className="text-xs text-muted-foreground">At least 12 characters.</p>
    </div>
  </Step>;
}

export default function ResetPassword() {
  const token = useLinkToken();
  return (
    <main className="dashboard-login">
      <div className="login-card">
        <div className="mb-6 flex items-center gap-3 text-xs uppercase tracking-widest text-muted-foreground"><KeyRound className="size-4 text-primary" />Account access</div>
        <h1 className="mb-2 text-2xl font-semibold tracking-tight">{token ? "Choose a new password" : "Reset your password"}</h1>
        {token === null ? <Pending /> : token ? <NewPassword key={token} token={token} /> : <RequestLink />}
      </div>
    </main>
  );
}
