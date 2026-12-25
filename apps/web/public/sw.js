// Shows an offline page when a navigation cannot reach the network. Pages and API
// responses are never cached: old forecasts must not look current, dashboard data
// must not outlive its session, and old HTML may reference removed build assets.
// Change the cache name whenever offline.html changes.
const CACHE = 'offline-v1';
const OFFLINE_URL = '/offline.html';

self.addEventListener('install', event => {
  self.skipWaiting();
  event.waitUntil(caches.open(CACHE).then(cache => cache.add(new Request(OFFLINE_URL, { cache: 'reload' }))));
});

self.addEventListener('activate', event => {
  event.waitUntil(caches.keys().then(names =>
    Promise.all(names.filter(name => name !== CACHE).map(name => caches.delete(name)))));
});

self.addEventListener('fetch', event => {
  if (event.request.mode !== 'navigate') return;
  // HTTP errors, including the 503 maintenance page, pass through unchanged.
  event.respondWith(fetch(event.request).catch(async () =>
    (await caches.match(OFFLINE_URL)) ?? Response.error()));
});
