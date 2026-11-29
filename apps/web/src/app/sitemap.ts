import type { MetadataRoute } from 'next';

export default function sitemap(): MetadataRoute.Sitemap {
  return ['/', '/live', '/forecast', '/metrics', '/risk/drag', '/risk/gic', '/help'].map(path => ({ url: `https://argussun.com${path}` }));
}
