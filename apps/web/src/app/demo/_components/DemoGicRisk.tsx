import GicForecastView from '@/components/gic/GicForecastView';
import referenceRiskModel from '../../../../../../configs/models/gic-reference-line-v1.json';
import { buildGicOutlook } from '@/components/gic/gicOutlook';
import type { Forecast } from '@/forecast/types';
import { formatForecastTime } from '@/forecast/format';
import type { DemoIssue } from '../_lib/replay';

const amps = new Intl.NumberFormat('en-GB', { maximumFractionDigits: 4 });

export default function DemoGicRisk({ forecast, now, gic, showFuture }: {
  forecast: Forecast | null; now: number; gic?: DemoIssue['gic']; showFuture: boolean;
}) {
  const outlook = gic?.outlook ?? buildGicOutlook(now, { data: forecast ?? undefined, failed: false, loading: false }, referenceRiskModel);
  return <>
    {gic?.currentAt && gic.currentA !== null
      ? <p>Modelled current at simulated now: <strong>{amps.format(gic.currentA)} A</strong> · {formatForecastTime(gic.currentAt)}</p>
      : <p>Modelled current at simulated now is unavailable.</p>}
    <GicForecastView outlook={outlook} showCurrent={Boolean(gic) && showFuture} />
  </>;
}
