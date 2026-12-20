import GicForecastView from '@/components/gic/GicForecastView';
import { formatForecastTime } from '@/forecast/format';
import type { DemoIssue } from '../_lib/replay';

const amps = new Intl.NumberFormat('en-GB', { maximumFractionDigits: 4 });

export default function DemoGicRisk({ gic }: { gic?: DemoIssue['gic'] }) {
  if (!gic) return <p role="status">No power grid assessment is available for this hour.</p>;
  return <>
    {gic.currentAt && gic.currentA !== null
      ? <p>Modelled current at simulated now: <strong>{amps.format(gic.currentA)} A</strong> · {formatForecastTime(gic.currentAt)}</p>
      : <p>Modelled current at simulated now is unavailable.</p>}
    <GicForecastView outlook={gic.outlook} showCurrent />
  </>;
}
