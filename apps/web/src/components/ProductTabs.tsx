'use client';
import { useDemo } from '@/app/demo/_components/DemoContext';
import type { ProductConfig } from '@/forecast/products';
import { TabLinks } from './ui/Tabs';

export default function ProductTabs({ product, current }: { product: ProductConfig; current: 'forecast' | 'accuracy' }) {
  // The replay shows each hour as it was, so it has no accuracy pages to switch to.
  if (useDemo()) return null;
  const base = `/conditions/${product.slug}`;
  return <TabLinks label={`${product.title} views`} items={[
    { href: base, label: 'Measured & forecast', current: current === 'forecast' },
    { href: `${base}/accuracy`, label: 'Accuracy', current: current === 'accuracy' },
  ]} />;
}
