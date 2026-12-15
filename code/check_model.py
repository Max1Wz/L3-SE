"""Check the two files of the reference L3-SE release without PyTorch or a GPU."""
import argparse
import hashlib
from pathlib import Path

WEIGHTS = Path(__file__).resolve().parents[1] / 'weights'
DEFAULT_MODEL = WEIGHTS / 'l3se'
CONFIG = 'config.json'
TENSORS = 'model.safetensors'


def model_directory(path):
    path = Path(path).expanduser()
    if path.name == TENSORS and not path.is_dir():
        path = path.parent
    if path.is_file():
        raise ValueError(f'Expected a model directory or {TENSORS}, got {path}')
    for name in (CONFIG, TENSORS):
        file = path / name
        if not file.is_file() or not file.stat().st_size:
            raise FileNotFoundError(f'Missing or empty {file}. Place {CONFIG} and {TENSORS} together.')
    return path


def verify(directory):
    lines = (WEIGHTS / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    expected = {name: sha for sha, name in (line.split() for line in lines)}
    if set(expected) != {CONFIG, TENSORS} or len(lines) != 2:
        raise ValueError('Invalid weights/SHA256SUMS')
    for name, sha in expected.items():
        digest = hashlib.sha256()
        with (directory / name).open('rb') as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != sha:
            raise ValueError(f'{directory / name} does not match the reference release (SHA-256)')
        print(f'{name}: SHA-256 OK', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL,
                        help='Local directory or model.safetensors (default: weights/l3se)')
    args = parser.parse_args()
    try:
        verify(model_directory(args.model))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
