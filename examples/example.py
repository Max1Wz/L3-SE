"""Enhance the four noisy demo inputs in one run, then compare with L3-SE(ours)."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audio', type=Path, help='Demo audio folder with noisy and L3-SE(ours) WAVs')
    parser.add_argument('output', type=Path, help='New directory for the enhanced WAVs')
    parser.add_argument('--model', type=Path, help='Local model directory or model.safetensors (default: weights/l3se)')
    parser.add_argument('--device', default='cuda:0', help='PyTorch device (default: cuda:0)')
    parser.add_argument('--strict-wav', action='store_true', help='Require identical WAV bytes, including headers')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Choose a new output directory: {args.output}')

    python = [sys.executable, '-I']
    with TemporaryDirectory(prefix='l3se-demo-') as staging:
        for i in range(1, 5):
            noisy = args.audio / f'sample_{i}_noisy.wav'
            reference = args.audio / f'sample_{i}_L3-SE(ours).wav'
            for path in (noisy, reference):
                if not path.is_file():
                    parser.error(f'Missing demo file: {path}')
            shutil.copyfile(noisy, Path(staging) / noisy.name)
        command = [*python, ROOT / 'code/enhance.py', staging, args.output, '--device', args.device]
        if args.model is not None:
            command.extend(['--model', args.model])
        subprocess.run(command, check=True)
    compare = [*python, ROOT / 'code/check_demo.py', args.audio, args.output]
    if args.strict_wav:
        compare.append('--strict-wav')
    return subprocess.run(compare).returncode


if __name__ == '__main__':
    raise SystemExit(main())
