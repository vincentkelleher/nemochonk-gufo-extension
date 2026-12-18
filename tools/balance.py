"""Build a second, byte-balanced safetensors layout without changing the source."""
import argparse
import hashlib
import json
import os
import shutil
import struct
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path


NAMES = [f'consolidated-{i:05d}-of-00004.safetensors' for i in range(1, 5)]
INDEX = 'consolidated.safetensors.index.json'
SHA = {
    INDEX: '9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c',
    NAMES[0]: 'f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e',
    NAMES[1]: '6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e',
    NAMES[2]: 'c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5',
    NAMES[3]: '259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54',
}


@dataclass(frozen=True)
class Tensor:
    name: str
    dtype: str
    shape: list[int]
    path: Path
    start: int
    size: int


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inventory(path):
    with path.open('rb') as f:
        length, = struct.unpack('<Q', f.read(8))
        header = json.loads(f.read(length))
    for key, desc in header.items():
        start, end = desc['data_offsets']
        yield Tensor(key, desc['dtype'], desc['shape'], path, 8 + length + start, end - start)


def split(items):
    # Largest first; break ties by name, then read in source file order.
    shards = ([], [])
    used = [0, 0]
    for t in sorted(items, key=lambda x: (-x.size, x.name)):
        i = int(used[1] < used[0])
        shards[i].append(t)
        used[i] += t.size
    for shard in shards:
        shard.sort(key=lambda t: (t.path.name, t.start))
    return shards


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':')).encode('utf-8')


def write_shard(path, items):
    header = {}
    offset = 0
    for t in items:
        if t.name in header:
            raise ValueError(f'duplicate tensor: {t.name}')
        header[t.name] = dict(dtype=t.dtype, shape=t.shape, data_offsets=[offset, offset + t.size])
        offset += t.size
    raw = encode(header)
    raw += b' ' * (-len(raw) % 8)
    with ExitStack() as stack:
        sources = {p: stack.enter_context(p.open('rb')) for p in {t.path for t in items}}
        out = stack.enter_context(path.open('xb'))
        out.write(struct.pack('<Q', len(raw)))
        out.write(raw)
        for t in items:
            src = sources[t.path]
            src.seek(t.start)
            left = t.size
            while left:
                buf = src.read(min(left, 8 << 20))
                if not buf:
                    raise EOFError(t.name)
                out.write(buf)
                left -= len(buf)
        out.flush()
        os.fsync(out.fileno())
    return path.stat().st_size, digest(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('secondary', type=Path, help='existing directory on second disk')
    args = p.parse_args()
    root, secondary = args.model.resolve(strict=True), args.secondary.resolve(strict=True)
    if root.stat().st_dev == secondary.stat().st_dev:
        p.error('requires two filesystems')
    dest, other = root / 'balanced', secondary / 'balanced'
    for disk in (dest, other):
        if os.path.lexists(disk):
            p.error(f'refusing to overwrite {disk}')
        if shutil.disk_usage(disk.parent).free < 12_000_000_000:
            p.error(f'insufficient space: {disk.parent}')
    for name, disk in [(NAMES[0], root), (NAMES[2], secondary)]:
        if (root / name).stat().st_dev != disk.stat().st_dev:
            p.error(f'{name} must already reside on {disk.stat().st_dev}')
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, sha in zip(SHA, pool.map(digest, [root / k for k in SHA]), strict=True):
            if sha != SHA[name]:
                raise ValueError(f'not the pinned checkpoint: {name}')
        # Shards one and three already match within 76 KiB. Reuse both.
        parts = split(t for i in (1, 3) for t in inventory(root / NAMES[i]))
        index = json.loads((root / INDEX).read_bytes())
        dest.mkdir()
        other.mkdir()
        jobs = []
        for i, folder, items in zip((1, 3), (dest, other), parts, strict=True):
            for t in items:
                index['weight_map'][t.name] = NAMES[i]
            path = folder / NAMES[i]
            jobs.append((path, pool.submit(write_shard, path, items)))
        for path, job in jobs:
            print(path, *job.result(), flush=True)
        for name in ('LICENSE.md', 'tekken.json', 'params.json', NAMES[0], NAMES[2]):
            (dest / name).symlink_to(Path('..') / name)
        (dest / NAMES[3]).symlink_to(other / NAMES[3])
        # The probe cannot accept the directory until both shards are durable.
        with (dest / INDEX).open('xb') as f:
            f.write(encode(index))
        print(dest / INDEX, (dest / INDEX).stat().st_size, digest(dest / INDEX))


if __name__ == '__main__':
    main()
