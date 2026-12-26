import { useState } from 'react';
import type { TimeWindow } from './timeline';

/** The time under the pointer. A touched time outlives the touch, so it is dropped once it leaves the visible period. */
export function usePointerTime(window: TimeWindow | undefined) {
  const [time, setTime] = useState<number>();
  const visible = time !== undefined && window && time >= window.from && time <= window.to;
  return [visible ? time : undefined, setTime] as const;
}
