export const navigation = [
  {
    title: "Analytics",
    items: [
      {
        href: "/dashboard",
        title: "Overview",
        permission: null,
      },
    ],
  },
  {
    title: "Risk assessments",
    items: [
      {
        href: "/dashboard/risk/leo",
        title: "Drag risk",
        permission: null,
      },
      {
        href: "/dashboard/risk/gic",
        title: "GIC risk",
        permission: null,
      },
    ],
  },
  {
    title: "Administration",
    items: [
      {
        href: "/dashboard/users",
        title: "Users & access",
        permission: "users.manage",
      },
    ],
  },
];
export const dashboardLinks = navigation.flatMap<(typeof navigation)[number]["items"][number]>((group) => group.items);
