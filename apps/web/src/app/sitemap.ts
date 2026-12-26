import type { MetadataRoute } from 'next';
import { products } from '@/forecast/products';

export default function sitemap(): MetadataRoute.Sitemap {
  return ['/', '/conditions', '/conditions/solar-events', ...products.map(product => `/conditions/${product.slug}`), '/aurora', '/accuracy', '/impacts/satellite-drag', '/impacts/power-grid', '/access', '/help', '/terms-of-service'].map(path => ({ url: `https://argussun.com${path}` }));
}
