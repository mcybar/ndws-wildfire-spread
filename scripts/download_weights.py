"""Download the paper's inference weights and frozen reference maps (no dataset).

Python 3.12 standard library only. Existing matching files are left untouched;
conflicting local files are never overwritten. See README for map regeneration.
"""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import urllib.request


BASE_URL = 'https://github.com/mcybar/ndws-wildfire-spread/releases/download/weights-v1'
# Pin the file manifest as well as each archive: release edits cannot silently
# change the model tensors accepted by this downloader.
MANIFEST_SHA256 = '1ed38c34136944e4c94656d89c48776f602108275a89b1c734ed2f267d6ed7b6'
SUMS_SHA256 = 'f66d58bfb7b3528d287f988603a423e5eec2638b5bd919f64729c349d5d21682'
ASSETS = {
    'benchmark.tar.gz': 'runs/',
    'native64.tar.gz': 'climb/runs/',
    'connected.tar.gz': 'conn/runs/',
    'splits.tar.gz': 'data/splits/',
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def download(name, destination):
    request = urllib.request.Request(f'{BASE_URL}/{name}', headers={'User-Agent': 'ndws-weights-v1'})
    with urllib.request.urlopen(request, timeout=120) as response, destination.open('wb') as stream:
        shutil.copyfileobj(response, stream, length=1024 * 1024)


def checksums(path):
    result = {}
    for line in path.read_text().splitlines():
        digest, name = line.split('  ', 1)
        relative = PurePosixPath(name)
        if (len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)
                or relative.is_absolute() or '..' in relative.parts or name in result):
            raise ValueError(f'Invalid checksum entry: {name}')
        result[name] = digest
    return result


def install(archive_path, root, expected):
    with tarfile.open(archive_path, 'r:gz') as archive:
        members = [member for member in archive.getmembers() if not member.isdir()]
        names = [member.name for member in members]
        if len(names) != len(set(names)) or set(names) != set(expected):
            raise ValueError(f'Unexpected archive contents: {archive_path.name}')
        # Validate the entire archive before writing anything. Reject symlinks,
        # hardlinks and special files; every regular file has a pinned checksum.
        for member in members:
            if not member.isfile():
                raise ValueError(f'Non-regular archive member: {member.name}')
            with archive.extractfile(member) as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != expected[member.name]:
                raise ValueError(f'File checksum mismatch: {member.name}')
        for member in members:
            destination = root / member.name
            if destination.exists():
                continue  # Conflicts were rejected before any download.
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source:
                # Same-filesystem temporary file + rename avoids partial outputs.
                with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                    try:
                        shutil.copyfileobj(source, stream, length=1024 * 1024)
                    except BaseException:
                        temporary.unlink(missing_ok=True)
                        raise
                temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1],
                        help='Repository root to populate (default: repository containing this script)')
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='ndws-weights-') as directory:
        staging = Path(directory)
        manifest_path = staging / 'FILES.sha256'
        download('FILES.sha256', manifest_path)
        if sha256(manifest_path) != MANIFEST_SHA256:
            raise ValueError('Release file manifest checksum mismatch')
        files = checksums(manifest_path)
        if any(not any(name.startswith(prefix) for prefix in ASSETS.values()) for name in files):
            raise ValueError('Unexpected destination in release manifest')
        # Never replace training checkpoints or any other conflicting local data.
        matching = set()
        for name, digest in files.items():
            destination = root / name
            if destination.exists():
                if not destination.is_file() or sha256(destination) != digest:
                    raise FileExistsError(f'Local file differs: {destination}; use a clean --root')
                matching.add(name)
        sums_path = staging / 'SHA256SUMS'
        download('SHA256SUMS', sums_path)
        if sha256(sums_path) != SUMS_SHA256:
            raise ValueError('Release archive checksum index mismatch')
        sums = checksums(sums_path)
        for asset, prefix in ASSETS.items():
            expected = {name: digest for name, digest in files.items() if name.startswith(prefix)}
            if not expected:
                raise ValueError(f'Missing files for {asset}')
            if set(expected) <= matching:
                print(f'{asset}: already installed ({len(expected)} files)', flush=True)
                continue
            archive_path = staging / asset
            print(f'Downloading {asset} ...', flush=True)
            download(asset, archive_path)
            if sha256(archive_path) != sums[asset]:
                raise ValueError(f'Archive checksum mismatch: {asset}')
            install(archive_path, root, expected)
            archive_path.unlink()
            print(f'{asset}: installed and verified ({len(expected)} files)', flush=True)
    print(f'Weights ready in {root}. Download NDWS separately, then regenerate maps as documented in README.')


if __name__ == '__main__':
    main()
