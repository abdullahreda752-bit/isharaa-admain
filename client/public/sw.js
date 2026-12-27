const CACHE_NAME = "ishara-alphabet-v5";
const SHELL = [
  "/",
  "/manifest.webmanifest",
  "/ishara-mark.svg",
  "/ishara-mark-512.png",
  "/models/ishara-arsl30/model.json",
  "/models/ishara-arsl30/group1-shard1of1.bin",
  "/models/ishara-arsl30/classes.json",
  "/models/ishara-arsl30/training_metrics.json",
  "/models/ishara-arabic31/model.json",
  "/models/ishara-arabic31/weights.bin",
  "/models/ishara-arabic31/classes.json",
  "/models/ishara-words27-16f/model.json",
  "/models/ishara-words27-16f/weights.bin",
  "/models/ishara-words27-16f/classes.json",
  "/models/hand_landmarker.task",
];

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(caches.keys().then((keys) => Promise.all(keys.filter((key) => key.startsWith("ishara-") && key !== CACHE_NAME).map((key) => caches.delete(key)))).then(() => self.clients.claim()));
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  const url = new URL(request.url);
  if (request.method !== "GET" || url.origin !== self.location.origin) return;

  event.respondWith((async () => {
    const cache = await caches.open(CACHE_NAME);
    if (request.mode === "navigate") {
      try {
        const response = await fetch(request);
        if (response.ok) await cache.put("/", response.clone());
        return response;
      } catch {
        return (await cache.match("/")) ?? Response.error();
      }
    }
    const cached = await cache.match(request);
    if (cached) return cached;
    try {
      const response = await fetch(request);
      if (response.ok && response.type === "basic") await cache.put(request, response.clone());
      return response;
    } catch {
      return Response.error();
    }
  })());
});
