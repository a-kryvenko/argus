import type { Metadata } from 'next';
import ObservationOverview from '@/components/ObservationOverview';

export const metadata: Metadata = {
  title: 'Space weather now',
  description: 'Current geomagnetic conditions, solar wind and the storm outlook for the next days.',
};

export default function Home() {
  return <ObservationOverview />;
}
