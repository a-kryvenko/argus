import GicForecastView from '@/components/gic/GicForecastView';
import referenceRiskModel from '@/components/gic/gic-reference-line-v1.json';
import { buildGicOutlook } from '@/components/gic/gicOutlook';
import type { Forecast } from '@/forecast/types';

export default function DemoGicRisk({ forecast, now }: { forecast: Forecast | null; now: number }) {
  const outlook = buildGicOutlook(now, { data: forecast ?? undefined, failed: false, loading: false }, referenceRiskModel);
  return <GicForecastView outlook={outlook} />;
}
