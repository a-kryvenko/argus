'use client';

import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { axisTick, chartColor, tooltipStyle } from '../chartTheme';

const minute = 60_000;
export const historyMinutes = 360;
export const utcClock = new Intl.DateTimeFormat('en-GB', { hour: '2-digit', minute: '2-digit', hourCycle: 'h23', timeZone: 'UTC' });

export default function HistoryChart({ values, generatedAt, minutes, height, label, unit, format, threshold }: {
  values: Map<number, number>; generatedAt: string; minutes: number; height: number;
  label: string; unit: string; format: Intl.NumberFormat; threshold?: number;
}) {
  const end = Math.floor(Date.parse(generatedAt) / minute) * minute;
  const start = end - minutes * minute;
  const history = Array.from({ length: minutes + 1 }, (_, index) => {
    const time = start + index * minute;
    return {
      time,
      value: values.get(time) ?? null,
      isolated: values.has(time) && !values.has(time - minute) && !values.has(time + minute),
    };
  });

  return <ResponsiveContainer width="100%" height={height} minWidth={0}>
    <LineChart data={history} margin={{ top: 14, right: 16, bottom: 6, left: 0 }}>
      <CartesianGrid vertical={false} stroke={chartColor.grid} />
      <XAxis dataKey="time" type="number" domain={[start, end]} tickCount={5} tickFormatter={time => utcClock.format(time)}
        tick={axisTick} tickLine={false} axisLine={false} minTickGap={24} />
      <YAxis width={48} domain={[0, 'auto']} tickFormatter={value => format.format(value)}
        tick={axisTick} tickLine={false} axisLine={false} />
      <Tooltip labelFormatter={time => `${utcClock.format(Number(time))} UTC`}
        formatter={value => [`${format.format(Number(value))} ${unit}`, label]}
        contentStyle={tooltipStyle} />
      {threshold !== undefined && <ReferenceLine y={threshold} stroke={chartColor.watch} strokeDasharray="4 4" />}
      <Line dataKey="value" type="linear" stroke={chartColor.series[0]} strokeWidth={1.7} connectNulls={false}
        dot={({ cx, cy, payload }: { cx?: number; cy?: number; payload?: { isolated: boolean } }) =>
          payload?.isolated && cx != null && cy != null ? <circle cx={cx} cy={cy} r={2} fill={chartColor.series[0]} /> : <g />}
        isAnimationActive={false} />
    </LineChart>
  </ResponsiveContainer>;
}
