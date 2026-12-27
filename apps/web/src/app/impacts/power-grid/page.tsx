import type { Metadata } from 'next';
import GicExample from '@/components/gic/GicExample';

export const metadata: Metadata = {
  title: 'Power grid',
  description: 'Geomagnetically induced current for a reference line in western Montana and live magnetometer observations.',
};

export default function GicPublicPage() {
  return <GicExample />;
}
