import type { Metadata } from 'next';
import Link from 'next/link';
import WorkspaceShell from '@/components/WorkspaceShell';
import { Page, PageAction, PageFooter, PageHeader } from '@/components/ui/Page';
import { accessRequestHref, contactEmail } from '@/contact';
import styles from './page.module.css';

export const metadata: Metadata = {
  title: 'Client access',
  description: 'Space weather risk for your own spacecraft and power lines, in a private workspace.',
};

const offers = [
  {
    title: 'Spacecraft drag',
    text: 'Enter each spacecraft’s orbit (periapsis, apoapsis, inclination) and, optionally, its mass and area. Argus compares forecast atmospheric density with your review thresholds and keeps a history of past forecasts.',
    example: '/impacts/satellite-drag',
  },
  {
    title: 'Power-grid GIC',
    text: 'The chance that geomagnetically induced current on the western Montana reference line exceeds 1 A over the coming days, with the magnetometer observations behind it.',
    example: '/impacts/power-grid',
  },
  {
    title: 'Team accounts',
    text: 'Separate sign-ins for your team, with access managed through groups. The same forecasts are available through the API.',
  },
];

export default function Access() {
  return <WorkspaceShell section="Client access" contentId="access-content">
    <Page id="access-content">
      <PageHeader title="Client access"
        description="Argus turns its space weather forecasts into a status for your own assets. Client workspaces are set up on request."
        actions={<><PageAction href={accessRequestHref} external>Request access</PageAction><PageAction href="/dashboard">Sign in</PageAction></>} />

      <section aria-labelledby="offer-heading" className={styles.section}>
        <h2 id="offer-heading">What a workspace includes</h2>
        <ul className={styles.offers}>
          {offers.map(offer => <li key={offer.title}>
            <h3>{offer.title}</h3>
            <p>{offer.text}</p>
            {offer.example && <Link href={offer.example}>See the reference example</Link>}
          </li>)}
        </ul>
      </section>

      <section aria-labelledby="steps-heading" className={styles.section}>
        <h2 id="steps-heading">How to get access</h2>
        <ol className={styles.steps}>
          <li><strong>Email us</strong> at <a href={accessRequestHref}>{contactEmail}</a> with the spacecraft you want to monitor.</li>
          <li><strong>We create your workspace</strong> and the accounts for your team.</li>
          <li><strong>Sign in</strong> to see your assets’ status next to the public forecasts.</li>
        </ol>
      </section>

      <PageFooter note="Already a client?"><Link href="/dashboard">Sign in to your workspace</Link></PageFooter>
    </Page>
  </WorkspaceShell>;
}
