import type { ComponentProps, ReactNode } from 'react';
import Link from 'next/link';
import { ArrowUpRight } from 'lucide-react';
import styles from './page.module.css';

// The skip link in WorkspaceShell targets the page's id, so every page passes one.
export function Page({ id, children }: { id: string; children: ReactNode }) {
  return <main id={id} className={styles.page}>{children}</main>;
}

export function PageHeader({ title, badge, description, status, statusWarning = false, actions }: {
  title: ReactNode;
  /** The page's conclusion as a status, e.g. a StatusBadge with the current storm level. */
  badge?: ReactNode;
  description?: ReactNode;
  /** Short live state shown beside the actions, e.g. data freshness. */
  status?: ReactNode;
  /** Marks the status as degraded (stale or failed data). */
  statusWarning?: boolean;
  actions?: ReactNode;
}) {
  return <header className={styles.header}>
    <div className={styles.heading}>
      {badge ? <div className={styles.titleRow}><h1>{title}</h1>{badge}</div> : <h1>{title}</h1>}
      {description && <p className={styles.description}>{description}</p>}
    </div>
    {(status || actions) && <div className={styles.aside}>
      {status && <span className={styles.status} data-warning={statusWarning}>{status}</span>}
      {actions}
    </div>}
  </header>;
}

type ActionLink = { href: string; external?: boolean; children: ReactNode; 'aria-label'?: string };
type ActionButton = Omit<ComponentProps<'button'>, 'className' | 'type'>;

/** A header action: a link when given href, otherwise a button. External links show an arrow. */
export function PageAction(props: ActionLink | ActionButton) {
  if ('href' in props && props.href) {
    const { href, external, children, ...rest } = props;
    return external
      ? <a className={styles.action} href={href} {...rest}>{children}<ArrowUpRight size={13} aria-hidden="true" /></a>
      : <Link className={styles.action} href={href} {...rest}>{children}</Link>;
  }
  return <button type="button" className={styles.action} {...props as ActionButton} />;
}

export function PageFooter({ note = 'All times UTC', children }: { note?: ReactNode; children?: ReactNode }) {
  return <footer className={styles.footer}>
    <span>{note}</span>
    <span className={styles.footerLinks}>{children}<Link href="/terms-of-service">Terms of service</Link></span>
  </footer>;
}
