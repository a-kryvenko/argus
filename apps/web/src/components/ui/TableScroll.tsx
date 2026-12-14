import type { ReactNode } from 'react';

/** Horizontally scrollable table wrapper; focusable and named so keyboard users can scroll it (WCAG 2.1.1). */
export default function TableScroll({ className, label, children }: { className: string; label: string; children: ReactNode }) {
  return <div className={className} role="region" aria-label={label} tabIndex={0}>{children}</div>;
}
