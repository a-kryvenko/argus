import type { Metadata } from 'next';
import { Page, PageHeader } from '@/components/ui/Page';
import { contactEmail, permissionRequestHref } from '@/contact';
import styles from './page.module.css';

export const metadata: Metadata = {
  title: 'Terms of service',
  description: 'Argus SunWatch is free for personal, non-commercial use. Any other use requires the owner’s explicit permission.',
};

export default function Terms() {
  return (
    <Page>
      <PageHeader title="Terms of service"
        description={<><strong>Personal, non-commercial use only.</strong> Any other use requires the owner’s explicit written permission.</>}
        status={<>Effective <time dateTime="2026-12-27">27 December 2026</time></>} />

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

        <section id="personal-data">
          <h2>7. Personal data</h2>
          <p>The Owner is responsible for the personal data the Service holds. It is used only to run and protect the Service. It is not sold or used for advertising.</p>
          <ul>
            <li><strong>Account:</strong> your username, email, a one-way hash of your password, the registration date and your access groups. Client workspaces also hold the data you enter there. The email is used to sign you in, confirm your address, reset your password and send the notifications you turn on.</li>
            <li><strong>Notifications:</strong> the event types you choose, and for push the browser name and the address its push service gave it. Sent messages are recorded for 30 days. You can turn notifications off in Settings; every notification email also has a link that stops emails of its type.</li>
            <li><strong>Visits:</strong> the server log records the IP address, browser type, requested address, the page you came from and the time of each request. It is used to find faults, stop abuse and count traffic.</li>
            <li><strong>Cookies:</strong> signing in sets one cookie, which keeps you signed in for up to 12 hours. Cloudflare may set its own cookies to tell people from bots.</li>
          </ul>
          <p>Some data passes through companies that help run the Service: Cloudflare (site traffic and the security check at registration), Resend (email delivery), the push service of your browser (Google, Mozilla, Apple or Microsoft) if you turn on push, and hosting and monitoring providers. Images and videos of the Sun load directly from NASA, which receives your IP address and browser type. These organizations may process the data in other countries.</p>
          <p>Account data is kept until the account is deleted. You can change your email or delete a free account in Settings; backups may hold a copy until they are replaced. To delete a client account, or to get a copy of your data, correct it or object to its use, email <a href={`mailto:${contactEmail}`}>{contactEmail}</a>.</p>
        </section>

        <section>
          <h2>8. Changes and suspension</h2>
          <p>The Owner may change these terms by publishing a new version on this page with a new effective date, and may limit or block access that breaches them.</p>
        </section>
      </div>
    </Page>
  );
}
