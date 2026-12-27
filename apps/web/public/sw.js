// Shows push messages, and an offline page when a navigation cannot reach the network. Pages and API
// responses are never cached: old forecasts must not look current, dashboard data
// must not outlive its session, and old HTML may reference removed build assets.
// Change the cache name whenever offline.html changes.
const CACHE = 'offline-v2';
const OFFLINE_URL = '/offline.html';

self.addEventListener('install', event => {
  self.skipWaiting();
  event.waitUntil(caches.open(CACHE).then(cache => cache.add(new Request(OFFLINE_URL, { cache: 'reload' }))));
});

self.addEventListener('activate', event => {
  event.waitUntil(caches.keys().then(names =>
    Promise.all(names.filter(name => name !== CACHE).map(name => caches.delete(name)))));
});

self.addEventListener('push', event => {
  const { title, body, at, url, tag } = event.data.json();
  // The server does not know the reader's time zone.
  const time = at && new Date(at).toLocaleString(undefined,
    { weekday: 'long', day: 'numeric', month: 'long', hour: '2-digit', minute: '2-digit', timeZoneName: 'short' });
  event.waitUntil(self.registration.showNotification(title, {
    body: body.replace('{time}', time), icon: '/icons/app-192.png', data: { url },
    // News of one event type replace each other, with a new sound.
    tag, renotify: true,
  }));
});

self.addEventListener('notificationclick', event => {
  event.notification.close();
  event.waitUntil(self.clients.openWindow(event.notification.data.url));
});

self.addEventListener('fetch', event => {
  if (event.request.mode !== 'navigate') return;
  // HTTP errors, including the 503 maintenance page, pass through unchanged.
  event.respondWith(fetch(event.request).catch(async () =>
    (await caches.match(OFFLINE_URL)) ?? Response.error()));
});
