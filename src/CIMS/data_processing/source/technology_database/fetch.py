"""
Fetch the technology database release into data/processed/technology-database/.

The database is built in its own repository (brad-griffin/technology-database) and
released as a zip. This stage replaces the build that used to run here. It reads
the pin in data/config/techdb-adapter/release.toml (version and sha256), finds the
zip, checks its sha256, unpacks it into paths.TECHDB_OUTPUT, and then checks the
node map (utils/techdb_export.check_mapping).

Where the zip comes from, in order:
    TECHDB_RELEASE_ZIP                      an environment variable naming a zip
    data/config/techdb-adapter/release.local.toml, key `zip`   (untracked)
    the FRDR record in release.toml (`doi`)                     (not yet published)

TECHDB_RELEASE_DIR skips the fetch: the adapter reads that folder as it is, for
work against a local tech_data build. The stage still checks the node map.

Usage
-----
    python -m CIMS.data_processing.source.technology_database.fetch
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tomllib
import zipfile
from pathlib import Path

from CIMS.data_processing.common import paths

PIN = paths.TECHDB_ADAPTER / 'release.toml'
LOCAL = paths.TECHDB_ADAPTER / 'release.local.toml'
NEEDED = ['archetype-parameter.csv', 'archetype-service-request.csv', 'archetype.csv',
          'cims-hierarchy.csv', 'cims-hierarchy_technology.csv', 'archetype-service-unit.csv',
          'archetype-alternative-carrier.csv', 'archetype-flow.csv']


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _zip_path(pin: dict) -> Path:
    if os.environ.get('TECHDB_RELEASE_ZIP'):
        return Path(os.environ['TECHDB_RELEASE_ZIP'])
    if LOCAL.exists():
        local = tomllib.loads(LOCAL.read_text(encoding='utf-8'))
        if local.get('zip'):
            return Path(local['zip'])
    if pin.get('doi'):
        raise SystemExit(f'Downloading release {pin["version"]} from FRDR ({pin["doi"]}) is not built yet: '
                         f'download the zip and name it in {LOCAL.name} or TECHDB_RELEASE_ZIP.')
    raise SystemExit(f'No technology database release zip: set TECHDB_RELEASE_ZIP, or `zip` in {LOCAL}, '
                     'or TECHDB_RELEASE_DIR to read a folder as it is.')


def _check_mapping() -> None:
    from CIMS.data_processing.utils import techdb_export as tx
    problems = tx.check_mapping()
    if problems:
        print(f'Node map: {len(problems)} problem(s) (config/techdb-adapter/service_cims-node.csv):')
        for p in problems[:20]:
            print(f'  {p}')
        raise SystemExit(1)
    print('Node map: every database service and CIMS node is mapped.')


def main() -> None:
    out = paths.TECHDB_OUTPUT
    if os.environ.get('TECHDB_RELEASE_DIR'):
        missing = [f for f in NEEDED if not (out / f).exists()]
        if missing:
            raise SystemExit(f'TECHDB_RELEASE_DIR={out} lacks {", ".join(missing)}')
        print(f'Reading the technology database from {out} as it is (TECHDB_RELEASE_DIR); no fetch.')
        _check_mapping()
        return

    pin = tomllib.loads(PIN.read_text(encoding='utf-8'))
    zpath = _zip_path(pin)
    if not zpath.exists():
        raise SystemExit(f'Release zip not found: {zpath}')
    digest = _sha256(zpath)
    if not pin.get('sha256'):
        raise SystemExit(f'{PIN} has no sha256 for version {pin.get("version")}: set it to {digest} '
                         f'(from the .sha256 file beside {zpath.name}) after checking that file.')
    if digest != pin['sha256']:
        raise SystemExit(f'{zpath.name}: sha256 {digest} does not match release.toml ({pin["sha256"]})')

    with zipfile.ZipFile(zpath) as z:
        info = json.loads(z.read('build-info.json'))
        if info.get('version') != pin.get('version'):
            raise SystemExit(f'{zpath.name} holds version {info.get("version")}, release.toml pins {pin.get("version")}')
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        z.extractall(out)
    missing = [f for f in NEEDED if not (out / f).exists()]
    if missing:
        raise SystemExit(f'release {info["version"]} lacks {", ".join(missing)}')
    print(f'Technology database {info["version"]} (commit {info.get("git-commit", "")[:8]}, '
          f'built {info.get("built", "")}) unpacked into {out}')
    _check_mapping()


if __name__ == '__main__':
    sys.exit(main())
