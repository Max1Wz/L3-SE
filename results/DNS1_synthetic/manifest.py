"""Validate both DNS1 synthetic output splits and write manifest.csv (stdlib only)."""
import argparse
import csv
import hashlib
import re
import wave
from pathlib import Path


def rows(root):
    for split in ('no_reverb', 'with_reverb'):
        paths = {}
        for path in (root / split).glob('*.wav'):
            match = re.fullmatch(r'fileid_([0-9]+)\.wav', path.name)
            if not match or int(match[1]) in paths:
                raise ValueError(f'Unexpected or duplicate ID: {path}')
            paths[int(match[1])] = path
        if len(paths) != 150:
            raise ValueError(f'{split}: found {len(paths)} WAVs; expected 150')
        for fid, path in sorted(paths.items()):
            with wave.open(str(path), 'rb') as stream:
                n = stream.getnframes()
                if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
                    raise ValueError(f'Expected 16 kHz mono PCM-16: {path}')
                if n == 0 or len(stream.readframes(n)) != 2 * n:
                    raise ValueError(f'Empty or incomplete WAV: {path}')
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            yield split, fid, path.relative_to(root).as_posix(), 16000, n, path.stat().st_size, digest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Directory containing no_reverb/ and with_reverb/')
    args = parser.parse_args()
    manifest = args.output / 'manifest.csv'
    try:
        records = list(rows(args.output))
        with manifest.open('x', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(('split', 'file_id', 'path', 'sample_rate', 'frames', 'bytes', 'sha256'))
            writer.writerows(records)
    except (OSError, ValueError, EOFError, wave.Error) as exc:
        parser.error(str(exc))
    print(f'Verified {len(records)} WAVs: {manifest}')
