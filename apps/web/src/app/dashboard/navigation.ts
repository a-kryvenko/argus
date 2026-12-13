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
