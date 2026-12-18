import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import balance


class BalanceTest(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'weights'
            path.write_bytes(bytes(range(128)))
            tensors = [balance.Tensor(str(i), 'U8', [size], path, offset, size)
                       for i, (offset, size) in enumerate([(0, 64), (64, 32), (96, 32)])]
            a, b = balance.split(tensors)
            self.assertEqual((a, b), balance.split(reversed(tensors)))
            self.assertEqual([sum(t.size for t in s) for s in (a, b)], [64, 64])
            out = Path(d) / 'part'
            balance.write_shard(out, b)
            data = out.read_bytes()
            length, = struct.unpack_from('<Q', data)
            self.assertEqual(length % 8, 0)
            header = json.loads(data[8:8+length])
            self.assertEqual(header['1']['data_offsets'], [0, 32])
            self.assertEqual(header['2']['data_offsets'], [32, 64])
            self.assertEqual(data[8+length:], bytes(range(64, 128)))
            with self.assertRaises(FileExistsError):
                balance.write_shard(out, b)
            path.write_bytes(b'')
            with self.assertRaises(EOFError):
                balance.write_shard(Path(d) / 'broken', a)


if __name__ == '__main__':
    unittest.main()
