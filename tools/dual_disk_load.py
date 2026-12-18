"""Cold-cache dual-disk load evidence for the balanced NemoChonk shards.

Evicts the four shards from the page cache, runs the extension's full
load+verify, and reports per-NVMe-device read bytes and wall time from
/proc/diskstats. Proves the symlinks resolve and that the primary
(nvme1n1) and secondary (nvme0n1) disks are read concurrently.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

if len(sys.argv) != 3:
    sys.exit('usage: dual_disk_load.py MODEL_DIR NEMOCHONK_HOST_TEST')
MODEL, BIN = map(Path, sys.argv[1:])
SHARDS = [f"consolidated-0000{n}-of-00004.safetensors" for n in range(1, 5)]
DEVS = {"nvme1n1": "primary /", "nvme0n1": "secondary /mnt/ai-secondary-dsk"}

def diskstats():
    out = {}
    for line in Path("/proc/diskstats").read_text().splitlines():
        f = line.split()
        if f[2] in DEVS:
            out[f[2]] = int(f[5]) * 512  # sectors read * 512
    return out

# Evict clean pages for every shard (follows symlinks; both devices).
for name in SHARDS:
    fd = os.open(MODEL / name, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)

before = diskstats()
t0 = time.monotonic()
proc = subprocess.Popen([str(BIN), str(MODEL), 'verify'], stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True)
prev = before
both = 0
while True:
    try:
        output, _ = proc.communicate(timeout=0.1)
        break
    except subprocess.TimeoutExpired:
        now = diskstats()
        both += int(all(now[k] - prev[k] >= 1024**2 for k in DEVS))
        prev = now
wall = time.monotonic() - t0
after = diskstats()

print(output.strip())
if proc.returncode != 0 or 'inventory: 60861' not in output:
    sys.exit(f"load failed rc={proc.returncode}")
total = 0
for dev, label in DEVS.items():
    rb = after.get(dev, 0) - before.get(dev, 0)
    total += rb
    print(f"{label:38s} read during load: {rb / 2**30:7.2f} GiB")
print(f"total read: {total / 2**30:.2f} GiB in {wall:.1f}s "
      f"({total / wall / 2**30:.2f} GiB/s aggregate)")
primary = after["nvme1n1"] - before["nvme1n1"]
secondary = after["nvme0n1"] - before["nvme0n1"]
print(f'Overlapping ~100 ms samples with >=1 MiB read on both: {both}')
if not both or min(primary, secondary) < 28 * 2**30 or abs(primary - secondary) > 0.02 * total:
    sys.exit('balanced cold read not demonstrated; inspect placement, cache and other I/O')
print('Both disks read concurrently within 2% of total bytes')
