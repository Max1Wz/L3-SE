"""L3-SE: enhance a WAV, a flat WAV directory or the DNS1 synthetic splits."""
import argparse
import re
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from check_model import DEFAULT_MODEL, model_directory

SR = 16000
SPLITS = ('no_reverb', 'with_reverb')


def plan(source, output, dns1):
    jobs = []
    targets = set()
    for split in SPLITS if dns1 else ('',):
        folder = source / split / 'noisy' if dns1 else source
        if folder.is_dir():
            files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == '.wav')
        elif not dns1 and folder.is_file() and folder.suffix.lower() == '.wav':
            files = [folder]
        else:
            raise FileNotFoundError(folder)
        if not files:
            raise ValueError(f'No WAV files in {folder}')
        for path in files:
            name = path.name
            if dns1:
                match = re.search(r'(?:^|_)(fileid_[0-9]+)\.wav$', name, re.I)
                if not match:
                    raise ValueError(f'Missing DNS1 file ID: {path}')
                name = match[1].lower() + '.wav'
            target = output / split / name
            if target in targets or target.exists():
                raise FileExistsError(f'Output collision: {target}. Choose a new output directory.')
            targets.add(target)
            jobs.append((path, target))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='WAV, WAV directory, or synthetic root with --dns1')
    parser.add_argument('output', type=Path, help='Separate directory for enhanced WAVs')
    parser.add_argument('--dns1', action='store_true', help='Process both splits and use fileid_N.wav')
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL,
                        help='Local model directory or model.safetensors (default: weights/l3se)')
    parser.add_argument('--device', default='cuda:0', help='PyTorch device (default: cuda:0)')
    args = parser.parse_args()
    try:
        jobs = plan(args.input, args.output, args.dns1)
        directory = model_directory(args.model)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    from tqdm import tqdm

    from l3se import L3SE

    try:
        model = L3SE.from_pretrained(directory, device=args.device)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for src, dst in tqdm(jobs, unit='wav'):
        samples, _ = librosa.load(src, sr=SR, mono=True)
        if not 640 <= len(samples) <= 10 * SR or not np.isfinite(samples).all():
            raise ValueError(f'Expected a finite clip of 40 ms to 10 s: {src}')
        wav = torch.from_numpy(samples).unsqueeze(0).to(args.device)
        result = model(wav)[0].cpu().numpy()
        if not np.isfinite(result).all():
            raise RuntimeError(f'Non-finite model output: {src}')
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open('x+b') as stream:
            sf.write(stream, result, SR, format='WAV', subtype='PCM_16')
    print(f'Enhanced {len(jobs)} WAVs in {args.output}')


if __name__ == '__main__':
    main()
