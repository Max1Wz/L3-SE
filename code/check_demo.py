"""Compare all four enhanced demo outputs with the supplied L3-SE(ours) references."""
import argparse
import wave
from pathlib import Path


def read_pcm(path):
    with wave.open(str(path), 'rb') as wav:
        fmt = (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes())
        data = wav.readframes(fmt[3])
        if fmt[3] == 0 or len(data) != fmt[1] * fmt[2] * fmt[3]:
            raise ValueError(f'Empty or truncated: {path}')
        return fmt, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('references', type=Path)
    parser.add_argument('outputs', type=Path)
    parser.add_argument('--strict-wav', action='store_true', help='Require identical WAV bytes, including headers')
    args = parser.parse_args()
    matches = 0
    identical = 0
    for i in range(1, 5):
        ref = args.references / f'sample_{i}_L3-SE(ours).wav'
        pred = args.outputs / f'sample_{i}_noisy.wav'
        try:
            same_pcm = read_pcm(ref) == read_pcm(pred)
            same_file = ref.read_bytes() == pred.read_bytes()
        except (OSError, EOFError, wave.Error, ValueError) as exc:
            print(f'sample_{i}: {exc}')
            continue
        print(f'sample_{i}: same PCM={same_pcm}, identical WAV bytes={same_file}')
        matches += int(same_pcm)
        identical += int(same_file)
    print(f'PCM matches: {matches}/4; identical WAV files: {identical}/4')
    return 0 if matches == 4 and (not args.strict_wav or identical == 4) else 1


if __name__ == '__main__':
    raise SystemExit(main())
