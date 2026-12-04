import { formatForecastTime } from '../../../forecast/format';
import forecastStyles from '../../../components/forecast.module.css';
import type { DemoL1Front } from '../_lib/replay';

export default function DemoFastL1({ front }: { front: DemoL1Front }) {
  return <aside aria-label="Fast L1 replay" className={forecastStyles.notice}>
    <strong>Latest L1 front candidate</strong> <time dateTime={front.front_time}>{formatForecastTime(front.front_time)}</time>
    {' · Replay detection '}<time dateTime={front.available_at}>{formatForecastTime(front.available_at)}</time>
    {front.update_issued_at && <> · Kp/ap update issued <time dateTime={front.update_issued_at}>{formatForecastTime(front.update_issued_at)}</time></>}
    {' · '}{front.receipt_delay_minutes}-minute assumed data receipt delay
  </aside>;
}
