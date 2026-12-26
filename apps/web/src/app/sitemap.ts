import type { MetadataRoute } from 'next';
import { products } from '@/forecast/products';

export default function sitemap(): MetadataRoute.Sitemap {
  return ['/', '/observations', '/forecasts', '/forecasts/solar-events', ...products.map(product => `/forecasts/${product.slug}`), '/accuracy', '/impacts/satellite-drag', '/impacts/power-grid', '/access', '/help', '/terms-of-service'].map(path => ({ url: `https://argussun.com${path}` }));
}
