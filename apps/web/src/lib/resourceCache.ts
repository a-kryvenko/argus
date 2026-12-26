import { apiRequest } from './http';

type Resource<T> = { data: T; receivedAt: number };

/** Live values refresh at this interval, so a younger response is still current. */
export const FRESH_MS = 60_000;

// Lives as long as the tab, so returning to a page does not repeat its requests.
const resources = new Map<string, Resource<unknown>>();

const isFresh = (resource: Resource<unknown>) => {
  const age = Date.now() - resource.receivedAt;
  // A negative age means the clock moved back, so the real age is unknown.
  return age >= 0 && age < FRESH_MS;
};

export function freshResource<T>(path: string): Resource<T> | undefined {
  const resource = resources.get(path);
  return resource && isFresh(resource) ? resource as Resource<T> : undefined;
}

/** Requests the path and keeps the response. Responses under /dashboard belong to one account and are never kept. */
export async function loadResource<T>(path: string, options?: RequestInit): Promise<Resource<T>> {
  const resource = { data: await apiRequest<T>(path, options), receivedAt: Date.now() };
  if (!path.startsWith('/dashboard/')) {
    for (const [key, kept] of resources) if (!isFresh(kept)) resources.delete(key);
    resources.set(path, resource);
  }
  return resource;
}
