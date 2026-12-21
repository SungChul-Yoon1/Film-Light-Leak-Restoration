"""Inspect archived information statistics and replay bandwise structure correlation."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from restoration_methods import bands, blend_inner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', type=Path, default=ROOT / 'data/samples/test_b05_B_neutral')
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs/band_correlations.csv')
    args = parser.parse_args()
    read = lambda name: np.array(Image.open(args.sample / name).convert('RGB'))
    image, target = read('deg.jpg'), read('gt.png')
    masks = np.load(args.sample / 'masks.npz')
    full = masks['extent'].astype(bool)
    region = (masks['level'] == 2) & (masks['transition'] == 0)
    predictions = {'input': image, 'LaMa': blend_inner(read('lama_raw.png'), image, full)}
    truth = bands(target)
    rows = []
    for method, prediction in predictions.items():
        for index, (predicted, original) in enumerate(zip(bands(prediction), truth)):
            correlation = np.corrcoef(predicted[region].ravel(), original[region].ravel())[0, 1]
            rows.append(dict(method=method, band=index, correlation=correlation))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print('\nArchived development information analysis')
    print(pd.read_csv(ROOT / 'data/information_summary.csv').to_string(index=False))


if __name__ == '__main__':
    main()
