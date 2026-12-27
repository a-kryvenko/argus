import type { Metadata } from "next";
import Link from "next/link";
import { products } from "@/forecast/products";
import { Page, PageAction, PageFooter, PageHeader } from "@/components/ui/Page";
import { contactEmail } from "@/contact";
import styles from "./page.module.css";

export const metadata: Metadata = {
  title: "Methodology",
  description: "Forecast charts, observation freshness, model metrics and API access.",
};

const sections = [
  ["start", "Getting started"],
  ["forecasts", "Reading forecasts"],
  ["products", "Forecasts"],
  ["observations", "Observations"],
  ["metrics", "Accuracy"],
  ["notifications", "Notifications"],
  ["api", "API & support"],
] as const;

export default function Help() {
  return (
    <Page id="help-content">
      <PageHeader title="Reading charts and data"
        description="Chart values, forecast probabilities, observation timestamps and model evaluation metrics."
        actions={<PageAction href="/conditions">Conditions &amp; forecast</PageAction>} />

      <div className={styles.layout}>
        <nav className={styles.contents} aria-label="Help topics">
          <p>ON THIS PAGE</p>
          {sections.map(([id, label]) => <a href={`#${id}`} key={id}>{label}</a>)}
        </nav>

        <div className={styles.content}>
          <section id="start" className={styles.section}>
            <h2>Getting started</h2>
            <ol className={styles.steps}>
              <li><strong>Check current conditions.</strong> Open <Link href="/conditions">Conditions &amp; forecast</Link>: every quantity on one time axis, measured on the left and expected on the right. Point at the charts to read one time.</li>
              <li><strong>Choose a quantity.</strong> Follow its name to the detailed page with hourly values, the time of the last measurement and API links.</li>
              <li><strong>Read the uncertainty.</strong> Inspect the median and quantiles where available, or the probability of crossing a specified threshold.</li>
              <li><strong>Check past performance.</strong> Open the <strong>Accuracy</strong> tab of that product and compare results at the lead time you care about.</li>
            </ol>
          </section>

          <section id="forecasts" className={styles.section}>
            <h2>Reading forecasts</h2>
            <p>A forecast describes possible future conditions. An observation describes recorded conditions. Charts separate the two with a line at the present time; measurements are grey.</p>
            <div className={styles.cards}>
              <article className={styles.card}>
                <h3>Most likely value & likely range</h3>
                <p><strong>Most likely</strong> is the median (q50), the model’s central estimate. The <strong>likely range</strong> runs from the 10th to the 90th percentile (q10–q90).</p>
                <p>The model expects 8 in 10 outcomes inside the likely range. It is not a guaranteed minimum or maximum; actual coverage depends on calibration and is reported on each Accuracy tab.</p>
              </article>
              <article className={styles.card}>
                <h3>Chance of reaching a level</h3>
                <p>Each row names a level, such as <strong>Kp ≥ 5</strong>. Each colored block gives the highest chance of reaching it at any one hour within the block; point at it to see the number.</p>
                <p>A value of <strong>70%</strong> means a 70% estimated chance of meeting that threshold. It does not mean a 70% increase in speed or a 70% chance of infrastructure damage.</p>
              </article>
            </div>
            <dl className={styles.definitions}>
              <div id="storm-scale"><dt>Storm level (G-scale)</dt><dd>The Now page reports geomagnetic conditions on the NOAA G-scale from the latest Kp: G1 (minor) at Kp 5 up to G5 (extreme) at Kp 9. Kp 4 is shown as active and Kp 0–3 as quiet. Ahead, a storm is called likely when its highest hourly chance is 50% or more, possible from 10%, and unlikely below that.</dd></div>
              <div id="aurora"><dt>Aurora</dt><dd>The <Link href="/aurora">Aurora page</Link> uses NOAA’s rule of thumb: the edge of the aurora oval is near 66° magnetic latitude at Kp 0 and moves 2° towards the equator with each Kp level. A place gets the chance of the lowest forecast level (Kp 4, 5 or 6) that brings the edge there while the Sun is at least 8° below the horizon. Aurora is called common where Kp 2 is enough, including the polar cap, where it is rarer in practice. Low on the horizon it can be seen from farther away. Magnetic latitude is the corrected one (AACGM), which follows the real field lines.</dd></div>
              <div><dt>Issue time</dt><dd>The reference time from which a forecast is made.</dd></div>
              <div><dt>Lead time</dt><dd>How far ahead a prediction looks, in hours after issue time. Lead hour 24 refers to one day ahead.</dd></div>
              <div><dt>Valid time</dt><dd>The time a prediction applies to. The API exposes this as <code>valid_time</code> for each prediction.</dd></div>
              <div><dt>Time zones</dt><dd>Live observations are labelled in UTC. Forecast charts also use UTC, with dates and times taken from the forecast. Check the timestamp and time zone when comparing data.</dd></div>
            </dl>
          </section>

          <section id="products" className={styles.section}>
            <h2>Forecasts</h2>
            <p>Products differ in the quantities and forecast types they provide. Some variables may not yet have a forecast available.</p>
            <div className={styles.cards}>
              {products.map(product => (
                <article key={product.slug} className={styles.card}>
                  <span className={styles.badge}>API</span>
                  <h3><Link href={`/conditions/${product.slug}`}>{product.title}</Link></h3>
                  <p>{product.description}</p>
                  <p className={styles.units}>{product.variables.map(variable => `${variable.label}: ${variable.unit}`).join(" · ")}</p>
                </article>
              ))}
            </div>
          </section>

          <section id="observations" className={styles.section}>
            <h2>Observations & freshness</h2>
            <p><Link href="/conditions">Conditions &amp; forecast</Link> shows current measurements and up to 30 days of hourly history. It checks for updates every minute. All observation times are UTC.</p>
            <dl className={styles.definitions}>
              <div><dt>Freshness</dt><dd>Solar wind is marked delayed after ten minutes. Kp and Dst use time since the observation interval ended: four hours for Kp and two for Dst. Daily solar indices are delayed after 48 hours. A recent page refresh can still return old data.</dd></div>
              <div><dt>History resolution</dt><dd>All periods use normalized UTC hours. Each hour shows the stored solar wind and index values. Wind history can include both L1 and near-Earth data.</dd></div>
              <div><dt>Missing values</dt><dd>A dash marks an unavailable value. Missing hours leave gaps in the charts.</dd></div>
              <div><dt>Coverage</dt><dd>The percentage shows how many hours in the period have usable values.</dd></div>
              <div><dt>Collection status</dt><dd>Expand “About the measurements” on a detailed page for the source, the last observation and coverage. If a page refresh fails, previously loaded data remain visible while it retries.</dd></div>
            </dl>
          </section>

          <section id="metrics" className={styles.section}>
            <h2>Understanding accuracy</h2>
            <p>The <Link href="/accuracy">Accuracy pages</Link> compare published forecasts with what was later observed. Each one opens with a summary at 24 hours ahead: the average error and how often outcomes fell inside the likely range, or, for event forecasts, how often hours with the event were given a higher chance than other hours (ROC AUC).</p>
            <p>Detailed results are shown by forecast lead hour. Compare the same variable, threshold, and lead time: a single score does not describe every forecast situation. Each Accuracy tab lists the model version, evaluation period, sample and known limitations under <strong>Technical details</strong>.</p>
            <dl className={styles.definitions}>
              <div><dt>Brier score</dt><dd>Measures the error of event probabilities against observed outcomes. Lower is better; zero is perfect.</dd></div>
              <div><dt>ROC AUC</dt><dd>Measures how well the model ranks events above non-events. Higher is better; 0.5 corresponds to random ranking and 1 to perfect ranking. It does not measure probability calibration.</dd></div>
              <div><dt>Average precision</dt><dd>This chart uses average precision, which summarizes the precision–recall trade-off across thresholds. Higher is better; interpret it alongside how common the event is.</dd></div>
              <div><dt>Reliability</dt><dd>Compares predicted probabilities with observed event frequencies. For a well-calibrated model, events assigned about 70% probability should occur about 70% of the time across many comparable predictions.</dd></div>
              <div><dt>Continuous metrics</dt><dd>For quantile forecasts, the available metrics are shown separately for each variable. MAE and RMSE, when provided, measure prediction error in the variable’s units; lower values are better.</dd></div>
            </dl>
            <p>Historical evaluation describes performance on past observations. It does not guarantee the accuracy of an individual forecast.</p>
          </section>

          <section id="notifications" className={styles.section}>
            <h2>Notifications</h2>
            <p>Choose event types in <Link href="/dashboard/settings">Settings</Link>, by email and by push on each device. Each event is announced once; a storm also when it reaches G3.</p>
            <dl className={styles.definitions}>
              <div><dt>Geomagnetic storm</dt><dd>The chance of Kp 5 is at least 20% within 6 hours, or at least 50% from solar wind already measured near Earth. In a replay of past forecasts, about three in four such warnings were followed by a storm. Most storms came without a warning; these are announced once they start.</dd></div>
              <div><dt>CME arrival</dt><dd>A direct hit is predicted within 24 hours. The actual arrival is often half a day earlier or later. Glancing blows are not announced.</dd></div>
              <div><dt>High-speed solar wind</dt><dd>600 km/s is observed, or more likely than not within 12 hours.</dd></div>
            </dl>
          </section>

          <section id="api" className={styles.section}>
            <h2>API & support</h2>
            <p>Use the <a href="/api/v1/docs">API documentation</a> to explore endpoints and response schemas. Product pages link directly to their forecast and metrics JSON responses.</p>
            <div className={styles.resources}>
              <a href="/api/v1/observations">Current observations <span aria-hidden="true">↗</span></a>
              <a href="/api/v1/observations/history?observations=bx,by,bz,bt,v,n,t">Solar wind history <span aria-hidden="true">↗</span></a>
              <a href="/api/v1/observations/history?observations=kp,dst">Kp/Dst history <span aria-hidden="true">↗</span></a>
              <a href="/api/v1/forecasts/solar-wind-speed">Solar wind forecast <span aria-hidden="true">↗</span></a>
              <a href="/api/v1/forecasts/solar-wind-speed/metrics">Solar wind metrics <span aria-hidden="true">↗</span></a>
            </div>
            <p>API probabilities are numbers from 0 to 1; charts display them as percentages. Forecast responses include the available variables and prediction times, so check these before using a value.</p>
            <div className={styles.contact}>
              <h3>Questions or unexpected results?</h3>
              <p>Email <a href={`mailto:${contactEmail}`}>{contactEmail}</a> or visit the <a href="https://github.com/a-kryvenko/argus" target="_blank" rel="noopener noreferrer">GitHub repository</a>. Include the page or endpoint, the relevant timestamp and time zone, and what you expected to see.</p>
            </div>
          </section>
        </div>
      </div>
      <PageFooter note="ARGUS Sunwatch · Methodology"><a href="#help-content">Back to top ↑</a></PageFooter>
    </Page>
  );
}
