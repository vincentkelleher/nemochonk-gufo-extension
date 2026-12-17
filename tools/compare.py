"""Compare raw float32 distributions for identical, predetermined histories."""
import argparse
import json
from pathlib import Path

import numpy as np


def metrics(teacher, candidate, labels):
    if teacher.ndim != 2 or teacher.shape != candidate.shape:
        raise ValueError('incompatible logits')
    count, width = teacher.shape
    if not count or labels.shape != (count,) or np.any((labels < 0) | (labels >= width)):
        raise ValueError('invalid labels')
    kl, delta, match, rms = [], [], [], []
    for t, c, label in zip(teacher, candidate, labels, strict=True):
        def logp(x):
            if not np.isfinite(x).all():
                raise ValueError('nonfinite logits')
            z = x.astype(np.float64) - x.max()
            return z - np.log(np.exp(z).sum())
        a, b = logp(t), logp(c)
        kl.append(float(np.exp(a) @ (a - b)))
        delta.append(a[label] - b[label])
        match.append(a.argmax() == b.argmax())
        rms.append(np.sqrt(np.mean(((a-a.mean())-(b-b.mean()))**2)))
    return dict(count=count, mean_kl=float(np.mean(kl)), p99_kl=float(np.percentile(kl,99)),
                worst_position=int(np.argmax(kl)), max_kl=max(kl), top1=float(np.mean(match)),
                avg_centered_rmse=float(np.mean(rms)), ppl_ratio=float(np.exp(np.mean(delta))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('history', type=Path, help='whitespace-separated token IDs, including next labels')
    p.add_argument('teacher', type=Path, help='raw FP32 row after each token except last')
    p.add_argument('candidate', type=Path)
    args = p.parse_args()
    if args.teacher.samefile(args.candidate):
        p.error('distinct artifacts required')
    ids = np.asarray([int(v) for v in args.history.read_text().split()], dtype=np.int64)
    if ids.size < 2 or np.any((ids < 0) | (ids >= 262144)):
        p.error('invalid history')
    def load(f):
        if f.stat().st_size != (len(ids)-1)*262144*4:
            p.error(f'wrong trace length: {f}')
        return np.memmap(f, mode='r', dtype='<f4').reshape(-1,262144)
    m = metrics(load(args.teacher), load(args.candidate), ids[1:])
    print(json.dumps(m, indent=2, allow_nan=False))
    if not (m['count'] >= 1024 and m['mean_kl'] <= .01 and m['p99_kl'] <= .1
            and m['top1'] >= .95 and m['ppl_ratio'] <= 1.01):
        raise SystemExit('insufficient evidence or numeric gate failed')


if __name__ == '__main__':
    main()
