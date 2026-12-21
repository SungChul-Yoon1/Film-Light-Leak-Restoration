"""Replay fixed frequency combinations from an input, mask and cached LaMa output."""
import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import restoration_methods as methods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', type=Path, default=ROOT / 'data/samples/test_b05_B_neutral')
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs/frequency')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    read = lambda name: np.array(Image.open(args.sample / name).convert('RGB'))
    image = read('deg.jpg')
    full = np.load(args.sample / 'masks.npz')['extent'].astype(bool)
    lama = methods.blend_inner(read('lama_raw.png'), image, full)
    candidates = {'input': image, 'LaMa': lama,
                  'B0': methods.b0(image, full, lama, inner=True)}
    dcp = methods.blend_inner(read('dcp_raw.png'), image, full)
    for name in ('C1b', 'C1e'):
        candidates[name] = methods.vbf(image, full, dcp, lama,
                                      **methods.C1KW[name], inner=True)[0]
    for name, output in candidates.items():
        if not np.array_equal(output[~full], image[~full]):
            raise ValueError(f'Protected pixels changed in {name}')
        Image.fromarray(output).save(args.out / (name + '.png'))
    print(args.out)


if __name__ == '__main__':
    main()
