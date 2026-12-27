"use client";
import { useRouter } from "next/navigation";
import { useId, useState, type ReactNode } from "react";
import { Loader2 } from "lucide-react";
import { Button } from "@/app/dashboard/_components/ui/button";
import { Card } from "@/app/dashboard/_components/ui/card";
import { Input } from "@/app/dashboard/_components/ui/input";
import { Label } from "@/app/dashboard/_components/ui/label";
import { PageHeader } from "@/components/ui/Page";
import { contactEmail } from "@/contact";
import { fullEmail, Message } from "../_components/presentation";
import { dashboardRequest, useSession, useSetSession, type User } from "../session";
import NotificationSettings from "./NotificationSettings";

function Section({ title, description, children }: { title: string; description: ReactNode; children?: ReactNode }) {
  const id = useId();
  return <Card className="max-w-xl p-5" role="region" aria-labelledby={id}>
    <h2 id={id} className="text-sm font-semibold">{title}</h2>
    <p className="mt-1 text-sm text-muted-foreground">{description}</p>
    {children}
  </Card>;
}

/** One account change. `save` returns the message to show when the page stays open. */
function ChangeForm({ action, destructive = false, save, children }: {
  action: string;
  destructive?: boolean;
  save: (values: FormData) => Promise<string | void>;
  children?: ReactNode;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  return <form className="mt-4 space-y-4" onSubmit={async event => {
    event.preventDefault();
    const form = event.currentTarget;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      setNotice(await save(new FormData(form)) ?? "");
      form.reset();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not save the change");
    } finally {
      setBusy(false);
    }
  }}>
    {children}
    {error && <Message>{error}</Message>}
    {notice && <Message success>{notice}</Message>}
    <Button variant={destructive ? "destructive" : "outline"} disabled={busy}>
      {busy && <Loader2 className="animate-spin" />}{action}
    </Button>
  </form>;
}

function Field({ label, ...input }: { label: string } & React.ComponentProps<"input">) {
  const id = useId();
  return <div className="space-y-2">
    <Label htmlFor={id}>{label}</Label>
    <Input id={id} required {...input} />
  </div>;
}

const CurrentPassword = () =>
  <Field label="Current password" name="current_password" type="password" autoComplete="current-password" maxLength={256} />;

export default function Settings() {
  const user = useSession();
  const setUser = useSetSession();
  const router = useRouter();
  if (!user) return null;

  async function update(values: FormData, field: "email" | "password") {
    const updated = await dashboardRequest<User>("/me", "PATCH", {
      current_password: values.get("current_password"), [field]: values.get(field),
    });
    setUser(updated);
    return updated;
  }
  function leave(path: string) {
    setUser(null);
    router.replace(path);
  }

  return <>
    <PageHeader title="Settings" description={<>Signed in as {user.username}.</>} />
    <Section title="Notifications" description="Messages about space weather events, sent once per event.">
      <NotificationSettings emailConfirmed={user.email_verified} />
    </Section>
    <Section title="Email" description={user.email
      ? <>{user.email} · {user.email_verified ? "confirmed" : "not confirmed yet"}</>
      : "No email yet. You will need one to reset a forgotten password."}>
      {user.email && !user.email_verified && <ChangeForm action="Send confirmation email" save={async () => {
        await dashboardRequest("/me/send-confirmation", "POST");
        return `We sent a link to ${user.email}. It works for 3 days.`;
      }} />}
      <ChangeForm action="Save email" save={async values => {
        const { email } = await update(values, "email");
        return email === user.email ? "This is already your email." : "Email saved. Open the link we sent to confirm it.";
      }}>
        <Field label="New email" name="email" type="email" autoComplete="email" maxLength={254} {...fullEmail} />
        <CurrentPassword />
      </ChangeForm>
    </Section>
    <Section title="Password" description="A new password signs you out on your other devices.">
      <ChangeForm action="Change password" save={async values => { await update(values, "password"); return "Password changed."; }}>
        <CurrentPassword />
        <Field label="New password (at least 12 characters)" name="password" type="password" autoComplete="new-password" minLength={12} maxLength={256} />
      </ChangeForm>
    </Section>
    <Section title="Sessions" description="Sign out everywhere, including this browser.">
      <ChangeForm action="Sign out on all devices" save={async () => {
        await dashboardRequest("/me/sign-out-everywhere", "POST");
        leave("/dashboard/login");
      }} />
    </Section>
    {user.permissions.length > 0
      ? <Section title="Delete account" description={<>Your account has assigned access. To delete it, email <a className="text-primary underline" href={`mailto:${contactEmail}`}>{contactEmail}</a>.</>} />
      : <Section title="Delete account" description="This cannot be undone.">
        <ChangeForm action="Delete account" destructive save={async values => {
          await dashboardRequest("/me/delete", "POST", { current_password: values.get("current_password") });
          leave("/");
        }}>
          <CurrentPassword />
        </ChangeForm>
      </Section>}
  </>;
}
