/** @type {import('next').NextConfig} */
const nextConfig = {
    output: "standalone",
    distDir: process.env.NEXT_DIST_DIR || ".next",

    async redirects() {
        // Pages moved in the 2026 information architecture; older aliases point straight at the final URL.
        return [
            { source: "/live/:path*", destination: "/observations/:path*", permanent: true },
            { source: "/forecast/:path*", destination: "/forecasts/:path*", permanent: true },
            { source: "/products/:path*", destination: "/forecasts/:path*", permanent: true },
            { source: "/metrics", destination: "/accuracy", permanent: true },
            { source: "/metrics/:slug", destination: "/forecasts/:slug/accuracy", permanent: true },
            { source: "/risk/drag", destination: "/impacts/satellite-drag", permanent: true },
            { source: "/risk/gic", destination: "/impacts/power-grid", permanent: true },
            { source: "/demo/forecast/:path*", destination: "/demo/forecasts/:path*", permanent: true },
            { source: "/demo/products/:path*", destination: "/demo/forecasts/:path*", permanent: true },
            { source: "/demo/live", destination: "/demo/forecasts", permanent: true },
            { source: "/demo/risk/drag", destination: "/demo/impacts/satellite-drag", permanent: true },
            { source: "/demo/leo", destination: "/demo/impacts/satellite-drag", permanent: true },
            { source: "/demo/risk/gic", destination: "/demo/impacts/power-grid", permanent: true },
        ];
    },

    async rewrites() {
        if (process.env.NODE_ENV !== "development") {
            return [];
        }

        return [
            {
                source: "/api/v1/risk/gic",
                destination: "http://127.0.0.1:8000/api/v1/risk/gic",
            },
            {
                source: "/api/v1/dashboard/:path*",
                destination: "http://127.0.0.1:8000/api/v1/dashboard/:path*",
            },
            {
                source: "/api/v1/:path*",
                destination: "http://127.0.0.1:8003/api/v1/:path*",
            },
        ];
    },
};

export default nextConfig;
