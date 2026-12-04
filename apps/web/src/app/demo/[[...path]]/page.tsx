import { notFound } from 'next/navigation';
import { isDemoSectionPath, readDemoBundle } from '../_lib/bundle';
import { parseOffset } from '../_lib/replay';
import DemoWorkspace from '../_components/DemoWorkspace';

export const dynamic = 'force-dynamic';
export const metadata = { title: 'Historical demo', robots: { index: false, follow: false } };

export default async function DemoPage({ params, searchParams }: {
  params: Promise<{ path?: string[] }>;
  searchParams: Promise<{ offset?: string | string[] }>;
}) {
  const { path = [] } = await params;
  const sectionPath = `/${path.join('/')}`;
  if (!isDemoSectionPath(sectionPath)) notFound();
  const { offset } = await searchParams;
  const initialOffset = parseOffset((Array.isArray(offset) ? offset[0] : offset) ?? null);
  return <DemoWorkspace bundle={await readDemoBundle(sectionPath, initialOffset)} sectionPath={sectionPath} />;
}
