"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { Loader2, UserPlus } from "lucide-react";
import { Button } from "@/app/dashboard/_components/ui/button";
import { Input } from "@/app/dashboard/_components/ui/input";
import { Label } from "@/app/dashboard/_components/ui/label";
import { fullEmail, Message, Pending } from "../_components/presentation";
import { forgetOtherAccount } from "../_lib/push";
import { dashboardRequest, useSetSession, type User } from "../session";
import Turnstile from "./Turnstile";

export default function Register() {
  const router = useRouter();
  const setUser = useSetSession();
  const [siteKey, setSiteKey] = useState<string | null>(null);
  const [closed, setClosed] = useState("");
  const [token, setToken] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    let disposed = false;
    dashboardRequest<{ site_key: string }>("/registration")
      .then(value => { if (!disposed) setSiteKey(value.site_key); })
      .catch(() => { if (!disposed) setClosed("Registration is temporarily unavailable. Try again later."); });
    return () => { disposed = true; };
  }, []);

  async function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    setBusy(true);
    setError("");
    try {
      const user = await dashboardRequest<User>("/register", "POST", {
        email: data.get("email"),
        password: data.get("password"),
        turnstile_token: token,
      });
      await forgetOtherAccount();
      setUser(user);
      router.replace("/dashboard");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not create the account");
      // The token works once, so the next attempt needs a new check.
      setToken("");
      setAttempt(value => value + 1);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="dashboard-login">
      <div className="login-card">
        <div className="mb-6 flex items-center gap-3 text-xs uppercase tracking-widest text-muted-foreground"><UserPlus className="size-4 text-primary" />Free account</div>
        <h1 className="text-2xl font-semibold tracking-tight">Create an account</h1>
        <p className="mb-6 mt-2 text-sm text-muted-foreground">A personal overview of the space weather forecasts.</p>
        {closed ? <Message>{closed}</Message> : !siteKey ? <Pending /> : <form className="space-y-5" onSubmit={submit}>
          <div className="space-y-2">
            <Label htmlFor="email">Email</Label>
            <Input id="email" name="email" type="email" autoComplete="username" required maxLength={254} {...fullEmail}
              aria-describedby="email-hint" className="h-10" />
            <p id="email-hint" className="text-xs text-muted-foreground">We will send a link to confirm it.</p>
          </div>
          <div className="space-y-2">
            <Label htmlFor="password">Password</Label>
            <Input id="password" name="password" type="password" autoComplete="new-password" required minLength={12} maxLength={256}
              aria-describedby="password-hint" className="h-10" />
            <p id="password-hint" className="text-xs text-muted-foreground">At least 12 characters.</p>
          </div>
          <Turnstile key={attempt} siteKey={siteKey} onToken={setToken} />
          {error && <Message>{error}</Message>}
          <Button className="h-10 w-full" disabled={busy || !token}>
            {busy && <Loader2 className="animate-spin" />}
            {busy ? "Creating account…" : "Create account"}
          </Button>
        </form>}
        <p className="mt-6 text-xs leading-relaxed text-muted-foreground">By creating an account you accept the <Link className="text-primary underline" href="/terms-of-service">Terms of service</Link>. They also explain <Link className="text-primary underline" href="/terms-of-service#personal-data">how we handle your data</Link>. You can delete it at any time in Settings.</p>
        <p className="mt-3 text-xs leading-relaxed text-muted-foreground">Already registered? <Link className="text-primary underline" href="/dashboard/login">Sign in</Link> or <Link className="text-primary underline" href="/dashboard/reset-password">reset your password</Link>.</p>
      </div>
    </main>
  );
}
