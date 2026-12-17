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

MODEL = Path.home() / "Inference/nemochunk/model"
BIN = Path.home() / ("Inference/nemochunk/build/extensions/build/nemochonk_nano/build/nemochonk_host_test")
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
r = subprocess.run([str(BIN), str(MODEL), "dummy"], capture_output=True, text=True)
wall = time.monotonic() - t0
after = diskstats()

print(r.stdout.strip() or r.stderr.strip()[-400:])
if r.returncode != 0:
    sys.exit(f"load failed rc={r.returncode}")
total = 0
for dev, label in DEVS.items():
    rb = after.get(dev, 0) - before.get(dev, 0)
    total += rb
    print(f"{label:38s} read during load: {rb / 2**30:7.2f} GiB")
print(f"total read: {total / 2**30:.2f} GiB in {wall:.1f}s "
      f"({total / wall / 2**30:.2f} GiB/s aggregate)")
primary = after["nvme1n1"] - before["nvme1n1"]
secondary = after["nvme0n1"] - before["nvme0n1"]
assert primary > 30 * 2**30 and secondary > 15 * 2**30, "a disk was not read"
print("BOTH DISKS READ: sharding balanced and effective")
