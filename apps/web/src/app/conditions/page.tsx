import type { Metadata } from 'next';
import { variables } from '@/lib/variables';
import ConditionsOverview from './_components/ConditionsOverview';

const origin = 'https://argussun.com';
const title = 'Live Solar Wind, Bz & Kp Index';
const description = 'Live solar wind speed, Bz/Bt magnetic field, proton density, Kp, Dst and F10.7 solar flux with forecasts for the next days on one time axis. 30-day history and JSON data.';

export const metadata: Metadata = {
  metadataBase: new URL(origin),
  title,
  description,
  alternates: { canonical: '/conditions' },
  openGraph: {
    type: 'website', url: '/conditions', siteName: 'Argus SunWatch', locale: 'en_US',
    title: `${title} | Argus SunWatch`, description,
  },
  twitter: { card: 'summary_large_image', title: `${title} | Argus SunWatch`, description, images: ['/conditions/opengraph-image'] },
};

const dataset = {
  '@context': 'https://schema.org',
  '@type': 'Dataset',
  '@id': `${origin}/conditions#observations`,
  name: 'Argus SunWatch live space weather observations',
  description,
  url: `${origin}/conditions`,
  inLanguage: 'en',
  isAccessibleForFree: true,
  license: `${origin}/terms-of-service`,
  publisher: { '@type': 'Organization', name: 'Argus SunWatch', url: origin },
  isBasedOn: [
    { '@type': 'CreativeWork', name: 'NOAA SWPC observations', url: 'https://www.spaceweather.gov/' },
    { '@type': 'CreativeWork', name: 'WDC Kyoto Dst index', url: 'https://wdc.kugi.kyoto-u.ac.jp/dstdir/' },
  ],
  variableMeasured: [
    ['Solar wind speed', 'v', variables.v.unit], ['Proton density', 'n', variables.n.unit],
    ['GSM Bz magnetic field', 'bz', variables.bz.unit], ['Total magnetic field Bt', 'bt', variables.bt.unit],
    ['Planetary Kp index', 'kp', ''], ['Dst index', 'dst', variables.dst.unit],
    ['F10.7 solar radio flux', 'f10_7', variables.f10_7.unit],
  ].map(([name, propertyID, unitText]) => ({ '@type': 'PropertyValue', name, propertyID, ...(unitText ? { unitText } : {}) })),
  distribution: [
    { '@type': 'DataDownload', name: 'Current observations', encodingFormat: 'application/json', contentUrl: `${origin}/api/v1/observations` },
    { '@type': 'DataDownload', name: 'Hourly observation history', encodingFormat: 'application/json', contentUrl: `${origin}/api/v1/observations/history?observations=v,n,bz,bt,kp,dst` },
  ],
};

// The canonical address and the dataset belong to the overview only, so they are not in a layout.
export default function ConditionsPage() {
  return <>
    <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify(dataset).replace(/</g, '\\u003c') }} />
    <ConditionsOverview />
  </>;
}
