// The client's own workspace comes first; the public space weather pages follow in the shared shell.
export const navigation = [
  {
    title: "My workspace",
    items: [
      { href: "/dashboard", title: "My overview", permission: null },
      { href: "/dashboard/risk/leo", title: "Spacecraft drag", permission: null },
      { href: "/dashboard/risk/gic", title: "Power-grid GIC", permission: null },
    ],
  },
  {
    title: "Administration",
    items: [
      { href: "/dashboard/users", title: "Users & access", permission: "users.manage" },
    ],
  },
];
export const dashboardLinks = navigation.flatMap<(typeof navigation)[number]["items"][number]>((group) => group.items);

export const permittedNavigation = (permissions: string[]) => navigation
  .map(group => ({ ...group, items: group.items.filter(item => !item.permission || permissions.includes(item.permission)) }))
  .filter(group => group.items.length > 0);

export const roleName = (groups: string[]) => groups.includes("admins") ? "Administrator" : "Member";
