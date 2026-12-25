'use client';
import { useEffect } from 'react';

export default function ServiceWorkerRegistration() {
  useEffect(() => {
    // Browsers expose service workers only on HTTPS and localhost.
    if (process.env.NODE_ENV !== 'production' || !('serviceWorker' in navigator)) return;
    navigator.serviceWorker.register('/sw.js').catch(error => console.warn('Offline page is unavailable', error));
  }, []);
  return null;
}
