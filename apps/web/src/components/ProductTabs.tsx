import type { ProductConfig } from '@/forecast/products';
import { TabLinks } from './ui/Tabs';

export default function ProductTabs({ product, current }: { product: ProductConfig; current: 'forecast' | 'accuracy' }) {
  const base = `/forecasts/${product.slug}`;
  return <TabLinks label={`${product.title} views`} items={[
    { href: base, label: 'Forecast', current: current === 'forecast' },
    { href: `${base}/accuracy`, label: 'Accuracy', current: current === 'accuracy' },
  ]} />;
}
