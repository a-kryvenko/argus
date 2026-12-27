'use client';
import { createContext, useContext } from 'react';
import type { HistoryWindow } from '../../../hooks/useLiveQuery';
import type { DemoObservation } from '../_lib/replay';

/** Present only in the replay, where the site's own pages show an earlier hour. */
export const DemoContext = createContext<{
  sectionPath: string;
  actuals: DemoObservation[];
  eventTime: number;
  eventDescription: string;
  now: number;
  /** Whether the archive holds this site path. */
  has: (path: string) => boolean;
  /** The replay's address of a site path; paths it does not hold stay on the live site. */
  href: (path: string) => string;
  /** Answers an API path from the archive, or undefined when it has no data for it. */
  read: (path: string, range?: HistoryWindow) => unknown;
  retry: () => void;
} | null>(null);
export const useDemo = () => useContext(DemoContext);

const same = (path: string) => path;
/** Maps a site path to the current context, so links inside the replay keep its hour. */
export const useSiteHref = () => useContext(DemoContext)?.href ?? same;
