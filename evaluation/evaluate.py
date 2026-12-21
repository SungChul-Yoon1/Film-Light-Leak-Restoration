"""Evaluate an RGB prediction in named research masks or summarize archived results."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2lab, deltaE_ciede2000
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return np.array(Image.open(path).convert('RGB'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prediction', type=Path)
    parser.add_argument('--target', type=Path)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--masks', type=Path)
    parser.add_argument('--lpips', action='store_true', help='AlexNet spatial LPIPS, may download pretrained weights')
    parser.add_argument('--summary', action='store_true')
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs/metrics.csv')
    args = parser.parse_args()
    if args.summary:
        table = pd.read_csv(ROOT / 'data/synthetic_white_test.csv')
        scores = table[table.region == 'R1_oc'].pivot(index=['base', 'iid'], columns='method', values='psnr')
        gains = (scores.FINAL_e - scores.M0).groupby('base').mean()
        print('Source-mean PSNR gain median', gains.median(), 'dB; improved sources', int((gains > 0).sum()), '/', len(gains))
        return
    if any(value is None for value in (args.prediction, args.target, args.input, args.masks)):
        parser.error('Prediction, target, input and masks are required for image evaluation')
    output, target, image = map(read, (args.prediction, args.target, args.input))
    if output.shape != target.shape or output.shape != image.shape:
        raise ValueError('Image shapes differ')
    masks = np.load(args.masks)
    full = masks['extent'].astype(bool)
    core = (masks['beta'] >= .5) & full
    transition = np.isin(masks['transition'], [1, 2])
    regions = {'normal': ~full, 'R1_oc': (((masks['level'] == 2) & (masks['transition'] == 0)) | transition) & ~core,
               'core': core, 'boundary': full & ~core & (ndi.distance_transform_edt(~core) <= 24)}
    error = ((output.astype(float) - target) ** 2).mean(-1)
    changed = np.abs(output.astype(int) - image.astype(int)).max(-1)
    color = deltaE_ciede2000(rgb2lab(target / 255.), rgb2lab(output / 255.))
    ssim = structural_similarity(target, output, channel_axis=2, data_range=255, full=True)[1].mean(-1)
    perceptual = None
    if args.lpips:
        import torch
        import lpips
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = lpips.LPIPS(net='alex', spatial=True, verbose=False).to(device).eval()
        def tensor(array):
            return torch.from_numpy(array.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(device)
        with torch.inference_mode():
            perceptual = model(tensor(output), tensor(target))[0, 0].cpu().numpy()
    rows = []
    for name, mask in regions.items():
        if not mask.any():
            continue
        row = dict(region=name, pixels=int(mask.sum()), psnr=10 * np.log10(255**2 / max(error[mask].mean(), 1e-6)),
                   delta_e=float(color[mask].mean()), ssim=float(ssim[mask].mean()),
                   changed_pixels=int((changed[mask] > 0).sum()))
        if perceptual is not None:
            row['lpips'] = float(perceptual[mask].mean())
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
