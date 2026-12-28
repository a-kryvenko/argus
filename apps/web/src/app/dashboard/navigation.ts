import { impactsNavigation, spaceWeatherNavigation, type NavigationGroup, type NavigationItem } from "../../components/navigation";

export const DRAG_RISK = "drag_risk.access";
export const GIC_RISK = "gic_risk.access";

type DashboardItem = NavigationItem & { permission: string | null; example?: string };

// `example` is the public reference page that the client's own section replaces in the menu.
const navigation: { title: string; items: DashboardItem[] }[] = [
  {
    title: "My workspace",
    items: [
      { href: "/dashboard", title: "Dashboard", icon: "dashboard", permission: null },
      { href: "/dashboard/risk/leo", title: "Drag risk", icon: "satellite", permission: DRAG_RISK, example: "/impacts/satellite-drag" },
      { href: "/dashboard/risk/gic", title: "GIC risk", icon: "powerGrid", permission: GIC_RISK, example: "/impacts/power-grid" },
      { href: "/dashboard/settings", title: "Settings", icon: "settings", permission: null },
    ],
  },
  {
    title: "Administration",
    items: [
      { href: "/dashboard/users", title: "Users & access", icon: "users", permission: "users.manage" },
    ],
  },
];
export const dashboardLinks = navigation.flatMap(group => group.items);

/** The dashboard pages that work without an account. */
export const isGuestPage = (path: string) =>
  ["/dashboard/login", "/dashboard/register", "/dashboard/reset-password", "/dashboard/confirm-email", "/dashboard/unsubscribe"].includes(path);

/** The signed-in menu: own sections, the public pages, then the examples the client has no own section for. */
export function clientNavigation(permissions: string[]): NavigationGroup[] {
  const permitted = navigation.map(group => ({
    ...group, items: group.items.filter(item => !item.permission || permissions.includes(item.permission)),
  }));
  const replaced = permitted.flatMap(group => group.items).map(item => item.example);
  const examples = { ...impactsNavigation, items: impactsNavigation.items.filter(item => !replaced.includes(item.href)) };
  return [...permitted, spaceWeatherNavigation, examples].filter(group => group.items.length > 0);
}

export const roleName = (groups: string[]) => groups.includes("admins") ? "Administrator" : "Member";
