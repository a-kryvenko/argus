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
    icons: [
      { src: '/icons/icon-192.png', sizes: '192x192', type: 'image/png' },
      { src: '/icons/icon-512.png', sizes: '512x512', type: 'image/png' },
      { src: '/icons/icon-maskable-512.png', sizes: '512x512', type: 'image/png', purpose: 'maskable' },
    ],
  };
}
