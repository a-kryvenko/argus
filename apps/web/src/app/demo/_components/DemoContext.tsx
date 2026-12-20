'use client';
import { createContext, useContext } from 'react';
import type { DemoObservation } from '../_lib/replay';

export const DemoContext = createContext<{
  sectionPath: string;
  actuals: DemoObservation[];
  eventTime: number;
  now: number;
  href: (path: string) => string;
} | null>(null);
export const useDemo = () => useContext(DemoContext);
