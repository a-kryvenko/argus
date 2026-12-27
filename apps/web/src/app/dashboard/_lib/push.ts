import { dashboardRequest } from "../session";

export type NotificationKind = "storm" | "cme" | "wind";
export type NotificationChoices = {
  email: NotificationKind[];
  devices: { id: number; endpoint: string; name: string; kinds: NotificationKind[] }[];
  /** The server's public key, empty when it cannot send push messages. */
  push_key: string | null;
};

const isAppleMobile = () => /iPhone|iPad/.test(navigator.userAgent)
  // iPads introduce themselves as a Mac.
  || (navigator.userAgent.includes("Macintosh") && navigator.maxTouchPoints > 1);

/** Why this browser cannot receive push messages, or null when it can. */
export function pushProblem(): string | null {
  if (!("serviceWorker" in navigator) || !("PushManager" in window) || !("Notification" in window)) {
    return isAppleMobile()
      ? "On iPhone and iPad, add this site to the Home Screen and open it from there to turn on push."
      : "This browser does not support push messages.";
  }
  return Notification.permission === "denied" ? "Push is blocked for this site in the browser settings." : null;
}

export async function currentSubscription(): Promise<PushSubscription | null> {
  if (pushProblem()) return null;
  return await (await navigator.serviceWorker.getRegistration())?.pushManager.getSubscription() ?? null;
}

/** Ask for permission and create a new subscription. Must run on a click. */
export async function subscribe(key: string): Promise<PushSubscription> {
  if (await Notification.requestPermission() !== "granted") throw new Error("Allow notifications in the browser to turn on push.");
  await navigator.serviceWorker.register("/sw.js");
  const { pushManager } = await navigator.serviceWorker.ready;
  // One the server does not know may be revoked or made with another key.
  await (await pushManager.getSubscription())?.unsubscribe();
  return pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: key });
}

function deviceName() {
  const agent = navigator.userAgent;
  const browser = [["Edg", "Edge"], ["OPR", "Opera"], ["Firefox", "Firefox"], ["Chrome", "Chrome"], ["Safari", "Safari"]]
    .find(([mark]) => agent.includes(`${mark}/`))?.[1] ?? "Browser";
  const system = isAppleMobile() ? "iOS" : [["Android", "Android"], ["Windows", "Windows"], ["Macintosh", "macOS"], ["Linux", "Linux"]]
    .find(([mark]) => agent.includes(mark))?.[1];
  return system ? `${browser} on ${system}` : browser;
}

export function saveDevice(subscription: PushSubscription, kinds: NotificationKind[]) {
  const { endpoint, keys } = subscription.toJSON();
  return dashboardRequest<NotificationChoices>("/notifications/device", "PUT", {
    endpoint, p256dh: keys?.p256dh, auth: keys?.auth, name: deviceName(), kinds,
  });
}

/** After sign-in: stop messages of another account whose session ended here without signing out. */
export async function forgetOtherAccount() {
  try {
    const subscription = await currentSubscription();
    if (!subscription) return;
    const { devices } = await dashboardRequest<NotificationChoices>("/notifications");
    if (!devices.some(device => device.endpoint === subscription.endpoint)) await subscription.unsubscribe();
  } catch (error) {
    console.warn("Push messages of another account could not be checked", error);
  }
}

/** Stop messages of the account that is signing out. Signing out itself must not depend on it. */
export async function forgetThisDevice() {
  try {
    const subscription = await currentSubscription();
    if (!subscription) return;
    // Without a subscription the push service rejects messages, even if the server was not told.
    await Promise.allSettled([saveDevice(subscription, []), subscription.unsubscribe()]);
  } catch (error) {
    console.warn("Push messages could not be turned off", error);
  }
}
