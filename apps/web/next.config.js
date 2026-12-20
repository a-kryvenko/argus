/** @type {import('next').NextConfig} */
const nextConfig = {
    allowedDevOrigins: process.env.APP_NAME ? [process.env.APP_NAME] : [],
    output: "standalone",
    distDir: process.env.NEXT_DIST_DIR || ".next",
};

export default nextConfig;
