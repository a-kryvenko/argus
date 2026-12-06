# Web

Before editing Next.js code, read the relevant guide in `apps/web/node_modules/next/dist/docs/` from the repository root and follow its deprecation notices.

## Application scope

- Web owns the Next.js public pages, dashboard, and demo, including routes, charts, forms, and presentation of data.
- Use the API's `/api/v1` contracts for live data, authentication, and user actions. Fetch published assets using the URLs supplied by the API.
