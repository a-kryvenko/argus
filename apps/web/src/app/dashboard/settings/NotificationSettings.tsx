"use client";
import { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import { Button } from "@/app/dashboard/_components/ui/button";
import { Checkbox } from "@/app/dashboard/_components/ui/checkbox";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/app/dashboard/_components/ui/table";
import { Message, Pending } from "../_components/presentation";
import { currentSubscription, pushProblem, saveDevice, subscribe, type NotificationChoices, type NotificationKind } from "../_lib/push";
import { dashboardRequest } from "../session";

const kinds: { kind: NotificationKind; title: string; description: string }[] = [
  { kind: "storm", title: "Geomagnetic storm", description: "Expected within hours, in progress, or strong (G3 and above)" },
  { kind: "cme", title: "CME arrival", description: "About a day before a predicted direct hit" },
  { kind: "wind", title: "High-speed solar wind", description: "600 km/s and above, started or about to start" },
];

const toggled = (list: NotificationKind[], kind: NotificationKind, on: boolean) =>
  on ? [...list, kind] : list.filter(item => item !== kind);

/** The table of event types and the places that receive them. Every change is saved at once. */
export default function NotificationSettings({ emailConfirmed }: { emailConfirmed: boolean }) {
  const [choices, setChoices] = useState<NotificationChoices | null>(null);
  const [subscription, setSubscription] = useState<PushSubscription | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  useEffect(() => {
    let disposed = false;
    Promise.all([dashboardRequest<NotificationChoices>("/notifications"), currentSubscription()]).then(([saved, current]) => {
      if (disposed) return;
      setChoices(saved);
      setSubscription(current);
      setProblem(saved.push_key ? pushProblem() : "Push messages are unavailable right now.");
    }).catch((e: unknown) => {
      if (!disposed) setError(e instanceof Error ? e.message : "Could not load the notification settings");
    });
    return () => { disposed = true; };
  }, []);

  if (!choices) return <div className="mt-4">{error ? <Message>{error}</Message> : <Pending />}</div>;

  const device = choices.devices.find(item => item.endpoint === subscription?.endpoint);
  const others = choices.devices.filter(item => item !== device);

  async function change(action: () => Promise<string | void>) {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      setNotice(await action() ?? "");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not save the change");
    } finally {
      setBusy(false);
    }
  }
  const changeEmail = (kind: NotificationKind, on: boolean) => change(async () => {
    setChoices(await dashboardRequest("/notifications/email", "PUT", { kinds: toggled(choices.email, kind, on) }));
  });
  const changeDevice = (kind: NotificationKind, on: boolean) => change(async () => {
    try {
      const current = device && subscription ? subscription : await subscribe(choices.push_key!);
      setSubscription(current);
      setChoices(await saveDevice(current, toggled(device?.kinds ?? [], kind, on)));
    } finally {
      // The answer to the browser's question may have blocked the site.
      setProblem(pushProblem());
    }
  });

  return <div className="mt-4 space-y-4">
    <Table label="Notifications">
      <TableHeader>
        <TableRow>
          <TableHead scope="col">Event</TableHead>
          <TableHead scope="col" className="w-20 text-center">Email</TableHead>
          <TableHead scope="col" className="w-20 text-center" title="Applies to this device only. Turn push on separately on each device.">Push</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {kinds.map(({ kind, title, description }) => {
          const email = choices.email.includes(kind), push = device?.kinds.includes(kind) ?? false;
          return <TableRow key={kind}>
            <TableCell><span className="font-medium">{title}</span><span className="block text-xs text-muted-foreground">{description}</span></TableCell>
            <TableCell><Checkbox className="mx-auto" aria-label={`${title}: email`} checked={email}
              // An unconfirmed address receives nothing, but its choices can still be turned off.
              disabled={busy || (!emailConfirmed && !email)} onCheckedChange={on => changeEmail(kind, on === true)} /></TableCell>
            <TableCell><Checkbox className="mx-auto" aria-label={`${title}: push on this device`} checked={push}
              disabled={busy || problem !== null} onCheckedChange={on => changeDevice(kind, on === true)} /></TableCell>
          </TableRow>;
        })}
      </TableBody>
    </Table>
    {!emailConfirmed && <p className="text-sm text-muted-foreground">Confirm your email below to receive messages there.</p>}
    {problem && <p className="text-sm text-muted-foreground">{problem}</p>}
    {others.length > 0 && <div>
      <h3 className="text-sm font-medium">Push on other devices</h3>
      <ul className="mt-2 space-y-2">
        {others.map(item => <li key={item.id} className="flex items-center justify-between gap-3 text-sm">
          <span>{item.name}<span className="block text-xs text-muted-foreground">
            {kinds.filter(({ kind }) => item.kinds.includes(kind)).map(({ title }) => title).join(", ")}</span></span>
          <Button variant="outline" size="sm" disabled={busy} aria-label={`Remove ${item.name}`} onClick={() => change(async () => {
            setChoices(await dashboardRequest(`/notifications/devices/${item.id}`, "DELETE"));
          })}>Remove</Button>
        </li>)}
      </ul>
    </div>}
    {error && <Message>{error}</Message>}
    {notice && <Message success>{notice}</Message>}
    {(choices.devices.length > 0 || (emailConfirmed && choices.email.length > 0)) && <Button variant="outline" disabled={busy} onClick={() => change(async () => {
      await dashboardRequest("/notifications/test", "POST");
      return "Test message sent. It arrives within a minute.";
    })}>{busy && <Loader2 className="animate-spin" />}Send a test message</Button>}
  </div>;
}
