import type { Metadata } from 'next';
import AuroraForecast from './_components/AuroraForecast';

export const metadata: Metadata = {
  title: 'Aurora forecast',
  description: 'Where the northern and southern lights may be seen over the next two days: the chance by place, hour by hour, on a map and a globe.',
};

export default function AuroraPage() {
  return <AuroraForecast />;
}
