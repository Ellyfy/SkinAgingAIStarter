
const CACHE_NAME = "agel-shell-v1";
const ASSETS = [
  "/manifest.webmanifest",
  "/agel-icon-192.png",
  "/agel-icon-512.png",
  "/agel-apple-touch-icon.png"
];

self.addEventListener("install", event => {
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then(cache => cache.addAll(ASSETS))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", event => {
  event.waitUntil(
    caches.keys()
      .then(names => Promise.all(
        names.filter(name =>
          name.startsWith("agel-shell-") &&
          name !== CACHE_NAME
        ).map(name => caches.delete(name))
      ))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", event => {
  if (event.request.method !== "GET") return;

  if (event.request.mode === "navigate") {
    event.respondWith(
      fetch(event.request).catch(() =>
        new Response(
          "Agel is offline. Please reconnect to analyze photographs.",
          {
            status: 503,
            headers: {"Content-Type": "text/plain; charset=utf-8"}
          }
        )
      )
    );
  }
});
