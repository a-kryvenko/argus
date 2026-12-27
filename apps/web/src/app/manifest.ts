import type { MetadataRoute } from 'next';
import { THEME_COLOR } from '@/lib/themeColor';

export default function manifest(): MetadataRoute.Manifest {
  return {
    // Identifies installed apps; keep it unchanged when start_url changes.
    id: '/',
    name: 'Argus SunWatch',
    short_name: 'SunWatch',
    description: 'Solar wind observations, geomagnetic indices and forecasts.',
    start_url: '/',
    scope: '/',
    display: 'standalone',
    background_color: THEME_COLOR,
    theme_color: THEME_COLOR,
    // Rendered from public/sun.svg. Installed apps may keep the old icon unless a new one gets a new address.
    icons: [
      { src: '/icons/app-192.png', sizes: '192x192', type: 'image/png' },
      { src: '/icons/app-512.png', sizes: '512x512', type: 'image/png' },
      { src: '/icons/app-maskable-512.png', sizes: '512x512', type: 'image/png', purpose: 'maskable' },
    ],
  };
}
