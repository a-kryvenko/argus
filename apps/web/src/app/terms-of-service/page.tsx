import type { Metadata } from 'next';
import WorkspaceShell from '@/components/WorkspaceShell';
import { Page, PageHeader } from '@/components/ui/Page';
import { contactEmail, permissionRequestHref } from '@/contact';
import styles from './page.module.css';

export const metadata: Metadata = {
  title: 'Terms of service',
  description: 'Argus SunWatch is free for personal, non-commercial use. Any other use requires the owner’s explicit permission.',
};

export default function Terms() {
  return <WorkspaceShell section="Terms of service" contentId="terms-content">
    <Page id="terms-content">
      <PageHeader title="Terms of service"
        description={<><strong>Personal, non-commercial use only.</strong> Any other use requires the owner’s explicit written permission.</>}
        status={<>Effective <time dateTime="2026-12-26">26 December 2026</time></>} />

      <div className={styles.terms}>
        <section>
          <h2>1. Scope</h2>
          <p>These terms apply to argussun.com, its public API, and the forecasts, assessments, charts and data they provide (the “Service”). The Service is owned by Andrii Kryvenko (the “Owner”). By using the Service you accept these terms; if you do not accept them, do not use it.</p>
        </section>

        <section>
          <h2>2. Permitted use</h2>
          <p>You may view the Service, call its public API and save its output for your own personal, non-commercial purposes. This permission is limited, non-transferable and can be withdrawn at any time.</p>
        </section>

        <section>
          <h2>3. Use that requires permission</h2>
          <p>Everything not permitted in section 2 requires the Owner’s explicit prior written permission. This includes:</p>
          <ul>
            <li>use by or on behalf of a company, public body or other organization, including internal use;</li>
            <li>use in connection with paid work, or in a product or service, whether paid or free;</li>
            <li>republishing, redistributing, selling or sublicensing the Service or its output.</li>
          </ul>
        </section>

        <section>
          <h2>4. Requesting permission</h2>
          <p>Email <a href={permissionRequestHref}>{contactEmail}</a> and describe the intended use. Permission is valid only when the Owner confirms it in writing, and only for the use it describes. No reply is not permission. Client workspaces are governed by the permission or agreement under which they were provided.</p>
        </section>

        <section>
          <h2>5. Third-party data and source code</h2>
          <p>Observations from third-party providers remain subject to those providers’ own terms, and nothing here restricts rights you have to obtain or use that data directly from them. The source code is covered separately by its <a href="https://github.com/a-kryvenko/argus/blob/master/LICENSE">license</a>.</p>
        </section>

        <section>
          <h2>6. No warranty</h2>
          <p>The Service is provided “as is” and “as available”. Forecasts are uncertain, and data may be delayed, incomplete or wrong. Do not rely on the Service as the sole basis for decisions affecting safety, spacecraft or infrastructure. To the extent permitted by law, the Owner is not liable for loss arising from use of the Service.</p>
        </section>

        <section>
          <h2>7. Changes and suspension</h2>
          <p>The Owner may change these terms by publishing a new version on this page with a new effective date, and may limit or block access that breaches them.</p>
        </section>
      </div>
    </Page>
  </WorkspaceShell>;
}
