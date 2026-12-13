import { isDemoSectionPath, isDemoVersion, readDemoIssue } from '../_lib/bundle';

const noCache = { 'Cache-Control': 'no-store' };

export async function GET(request: Request) {
  const params = new URL(request.url).searchParams;
  const section = params.get('section');
  const offsetText = params.get('offset');
  const version = params.get('version');
  const offset = Number(offsetText);
  if (!section || !isDemoSectionPath(section) || !Number.isSafeInteger(offset) || String(offset) !== offsetText || !isDemoVersion(version)) {
    return new Response(null, { status: 400, headers: noCache });
  }

  const issue = await readDemoIssue(section, offset, version);
  if (!issue) return new Response(null, { status: 404, headers: noCache });
  if (issue === 'invalid_offset') return new Response(null, { status: 400, headers: noCache });
  if (issue === 'version_mismatch') return new Response(null, { status: 409, headers: noCache });
  return new Response(issue.body, { headers: {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'public, max-age=3600, immutable',
  } });
}
