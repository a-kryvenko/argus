'use client';
import { useEffect, useState } from 'react';
import { useDemo } from '@/app/demo/_components/DemoContext';

/** The current time, or the simulated time in the replay. */
export function useClock() {
  const demo = useDemo();
  const [now, setNow] = useState<number>();
  useEffect(() => {
    const initial = setTimeout(() => setNow(Date.now()), 0);
    const timer = setInterval(() => setNow(Date.now()), 30000);
    return () => { clearTimeout(initial); clearInterval(timer); };
  }, []);
  return demo ? demo.now : now;
}
