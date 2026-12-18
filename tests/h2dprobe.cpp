// Why is expert H2D only ~5 GiB/s when the same device streams at 231 GB/s?
//
// On this box (Strix Halo, gfx1151) host and GPU share one physical memory
// pool, so a "copy to device" is not crossing a bus — it is a memcpy. If that
// runs at 5 GiB/s the cost is the copy machinery, not bandwidth: pageable
// staging, per-call synchronisation, or page faults on a file mapping.
//
// This measures the same payload copied four ways so the fix is chosen from
// evidence:
//   anonymous  heap buffer (already faulted in)
//   mmap       file mapping touched for the first time (page faults included)
//   mmap-warm  the same mapping after it has been read once
//   pinned     hipHostMalloc, i.e. what a staged async path would use
//
// Usage: nemochonk_h2dprobe WEIGHTS_FILE [MiB]
#include <fcntl.h>
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace gch = std::chrono;

namespace {
void check(hipError_t e) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "hip: %s\n", hipGetErrorString(e));
    std::exit(1);
  }
}
// Copy `bytes` into `dev` from `src` and report GiB/s using the best of `reps`.
double rate(const void* src, void* dev, size_t bytes, int reps,
            void (*copy)(void*, const void*, size_t)) {
  double best = 0;
  for (int i = 0; i < reps; i++) {
    const auto t0 = gch::steady_clock::now();
    copy(dev, src, bytes);
    const auto t1 = gch::steady_clock::now();
    const double s = gch::duration<double>(t1 - t0).count();
    best = std::max(best, double(bytes) / s / 1e9);
  }
  return best;
}
void sync_copy(void* d, const void* s, size_t n) {
  check(hipMemcpy(d, s, n, hipMemcpyHostToDevice));
}
void async_copy(void* d, const void* s, size_t n) {
  check(hipMemcpyAsync(d, s, n, hipMemcpyHostToDevice, nullptr));
  check(hipStreamSynchronize(nullptr));
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: nemochonk_h2dprobe WEIGHTS_FILE [MiB]\n");
    return 2;
  }
  size_t bytes = (argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 512) << 20;
  const int reps = 3;
  void* dev = nullptr;
  check(hipMalloc(&dev, bytes));

  std::printf("%-18s %10s %10s %10s\n", "source", "MiB", "GiB/s", "reps");
  // 1. Anonymous heap memory, already resident.
  {
    void* heap = std::malloc(bytes);
    std::memset(heap, 1, bytes);
    const double r = rate(heap, dev, bytes, reps, sync_copy);
    std::printf("%-18s %10zu %10.2f %10d\n", "anonymous", bytes >> 20, r, reps);
    std::free(heap);
  }
  // 2. File mapping, cold: first touch pays page faults from storage.
  int fd = open(argv[1], O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    std::fprintf(stderr, "cannot open %s\n", argv[1]);
    return 2;
  }
  struct stat st{};
  if (fstat(fd, &st) || size_t(st.st_size) < bytes) {
    std::fprintf(stderr, "file too small\n");
    return 2;
  }
  void* map = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
  if (map == MAP_FAILED) {
    std::fprintf(stderr, "mmap failed\n");
    return 2;
  }
  {
    const double r = rate(map, dev, bytes, reps, sync_copy);
    std::printf("%-18s %10zu %10.2f %10d\n", "mmap cold", bytes >> 20, r, reps);
  }
  // 3. The same mapping now resident in the page cache.
  {
    const double r = rate(map, dev, bytes, reps, sync_copy);
    std::printf("%-18s %10zu %10.2f %10d\n", "mmap warm", bytes >> 20, r, reps);
    const double a = rate(map, dev, bytes, reps, async_copy);
    std::printf("%-18s %10zu %10.2f %10d\n", "mmap warm async", bytes >> 20, a,
                reps);
  }
  // 4. Pinned host memory, what a staged async path would use.
  {
    void* pin = nullptr;
    check(hipHostMalloc(&pin, bytes, hipHostMallocDefault));
    check(hipMemcpy(pin, map, bytes, hipMemcpyHostToHost));
    const double r = rate(pin, dev, bytes, reps, sync_copy);
    std::printf("%-18s %10zu %10.2f %10d\n", "pinned (after copy)", bytes >> 20,
                r, reps);
    const double a = rate(pin, dev, bytes, reps, async_copy);
    std::printf("%-18s %10zu %10.2f %10d\n", "pinned async", bytes >> 20, a,
                reps);
    check(hipHostFree(pin));
  }
  munmap(map, bytes);
  close(fd);
  check(hipFree(dev));
  return 0;
}
