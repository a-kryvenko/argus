'use client';
import type { ReactNode } from 'react';
import { usePathname } from 'next/navigation';
import WorkspaceShell from './WorkspaceShell';

/** One shell for the whole site, so the menu survives navigation. The replay renders its own inside its time context. */
export default function SiteShell({ children }: { children: ReactNode }) {
  return usePathname().split('/')[1] === 'demo' ? children : <WorkspaceShell>{children}</WorkspaceShell>;
}
