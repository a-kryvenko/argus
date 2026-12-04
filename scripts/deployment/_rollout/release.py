"""Verify and install the prepared release bundle."""
import json
import shlex
from pathlib import Path

from .checksum import get_checksum


DEMO_DIR = Path('data/demo')


class Release:
    def __init__(self, root: Path, bundle: Path, execute):
        self.root = root
        self.bundle = bundle
        self.execute = execute

    def read_manifest(self) -> dict:
        manifest = json.loads((self.root / '.release_manifest').read_text())
        if not isinstance(manifest, dict) or 'mode' not in manifest:
            raise RuntimeError('Missing release mode in .release_manifest')
        mode = manifest['mode']
        if mode not in ('rolling', 'maintenance'):
            raise RuntimeError(f'Unknown release mode: {mode!r}')
        return manifest

    def verify(self, manifest):
        checksum = get_checksum(self.bundle)
        if checksum != manifest['checksum']:
            raise RuntimeError('Release checksum mismatch')

    def install(self):
        if self.root == self.bundle or self.root.is_relative_to(self.bundle):
            raise RuntimeError('Release bundle must be separate from the application root')
        
        self.execute('rsync', '-a', '--no-owner', '--no-group', '--inplace',
                     '--exclude=/.docker/nginx-proxy/', '--exclude=/data/demo/current.json',
                     '--exclude=/data/demo/hourly/', str(self.bundle) + '/', str(self.root) + '/')
        demo_source = self.bundle / DEMO_DIR
        demo_destination = self.root / DEMO_DIR
        if (demo_source / 'current.json').is_file():
            demo_destination.mkdir(parents=True, exist_ok=True)
            self.execute('rsync', '-a', '--no-owner', '--no-group', '--checksum',
                         str(demo_source / 'current.json'), str(demo_destination / 'current.json'))
        if (demo_source / 'hourly/current.json').is_file():
            from demo_archive import install_hourly_archive

            install_hourly_archive(demo_source / 'hourly', demo_destination / 'hourly')
        (self.root / '.argus-mode').write_text('prod\n')
        (self.root / 'data/next-static').mkdir(parents=True, exist_ok=True)

    def install_crontab(self):
        if any(char in str(self.root) for char in ('\n', '\r', '%')):
            raise RuntimeError('Cron deployment path must not contain newlines or %')
        contents = (self.root / 'cronjobs.txt').read_text().rstrip()
        self.execute('crontab', '-', input=contents.replace('@ROOT@', shlex.quote(str(self.root))) + '\n', text=True)
