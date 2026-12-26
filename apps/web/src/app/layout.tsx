import type { Metadata, Viewport } from "next";
import localFont from "next/font/local";
import { SessionProvider } from "@/app/dashboard/session";
import ServiceWorkerRegistration from "@/components/ServiceWorkerRegistration";
import SiteShell from "@/components/SiteShell";
import { THEME_COLOR } from "@/lib/themeColor";
import "./globals.css";

const font = localFont({
  src: "../fonts/GeistVF.woff2",
  display: "swap",
  weight: "100 900",
  variable: "--font-sans",
});

// Geist and Geist Mono 1.10 (SIL OFL 1.1, see fonts/OFL.txt) from the `geist` package.
const mono = localFont({
  src: "../fonts/GeistMonoVF.woff2",
  display: "swap",
  weight: "100 900",
  variable: "--font-mono",
  // Keep aligned columns while the font loads or if it fails.
  adjustFontFallback: false,
  fallback: ["ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
});

export const metadata: Metadata = {
  title: {
    default: "Forecast | Argus SunWatch",
    template: "%s | Argus SunWatch",
  },
  icons: {
    icon: [
      { url: "/sun.svg", type: "image/svg+xml" },
      { url: "/favicon.ico", sizes: "16x16 32x32 48x48" },
    ],
    apple: "/apple-touch-icon.png",
  },
  description: "Solar wind observations, geomagnetic indices and forecasts.",
};

export const viewport: Viewport = { themeColor: THEME_COLOR };

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className={`${font.className} ${font.variable} ${mono.variable}`}>
        <SessionProvider><SiteShell>{children}</SiteShell></SessionProvider>
        <ServiceWorkerRegistration />
      </body>
    </html>
  );
}
