"""Start a temporary, loopback-only server; always tear down the child."""
import argparse
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError


def main():
    p = argparse.ArgumentParser()
    p.add_argument('binary')
    p.add_argument('model')
    p.add_argument('--tools', action='store_true')
    p.add_argument('--context', default='512')
    p.add_argument('--disk', type=Path, help='new, empty test cache for cold and restart checks')
    p.add_argument('--cancel', action='store_true')
    args = p.parse_args()
    if args.disk:
        args.disk.mkdir(parents=True, exist_ok=False)
    serve(args, False)
    if args.disk:
        serve(args, True)


def serve(args, replay):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = str(sock.getsockname()[1])
    cmd = [os.path.abspath(args.binary), 'serve', 'llm', '--model', os.path.abspath(args.model),
           '--host', '127.0.0.1', '--port', port, '--sessions', '1', '--context', args.context,
           '--cache-ram-bytes', '134217728']
    if args.disk:
        cmd += ['--cache-disk', str(args.disk.resolve()), '--cache-disk-bytes', '536870912']
    with subprocess.Popen(cmd) as child:
        try:
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                if child.poll() is not None:
                    raise RuntimeError(f'server exited {child.returncode}')
                try:
                    with urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=3) as r:
                        if r.status == 200:
                            break
                except URLError:
                    time.sleep(1)
            else:
                raise TimeoutError('server did not become ready')
            subprocess.run([sys.executable, str(Path(__file__).with_name('live_nano.py')),
                            '--port', port] + (['--tools'] if args.tools else []) +
                           (['--cancel'] if args.cancel else []) +
                           (['--replay'] if replay else []), check=True)
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


if __name__ == '__main__':
    main()
