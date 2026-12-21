"""Compare full reference with crop/token removal from one prepared pipeline run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import MethodType

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from klein_loader import Flux2KleinInpaintPipeline
from restore import rd, finish, ndi, GEN_PAD, KLEIN


def select_reference(mask):
    """Original integrated-probe rule on a padded 16-pixel latent grid."""
    height, width = mask.shape
    columns = np.where(mask)[1]
    low, high = 0, width
    if columns.min() == 0:
        low = (int(columns.max()) // 16 + 1) * 16
    if columns.max() == width - 1:
        high = int(columns.min() // 16 * 16)
    keep = ~mask.reshape(height // 16, 16, width // 16, 16).any(axis=(1, 3))
    mode = 'filter'
    if (low or high < width) and low < high:
        mode = 'crop'
        keep[:] = False
        keep[:, low // 16:high // 16] = True
    if not keep.any():
        raise ValueError('No reference tokens remain outside the generation mask')
    return mode, keep, low, high


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True, help='Output folder of src/restore.py with a core')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.prepared / 'meta.json').read_text())
    prompt = meta['core']['prompt']
    guide = rd(args.prepared / 'flux_input.png')
    background = rd(args.prepared / 'background.png')
    image = rd(args.prepared / 'input_work.png')
    core = rd(args.prepared / 'core_mask.png')[..., 0] > 127
    full = rd(args.prepared / 'range_mask.png')[..., 0] > 127
    if not core.any():
        raise ValueError('A nonempty generation core is required')
    gen = ndi.binary_dilation(core, iterations=GEN_PAD)
    height, width = core.shape
    padding = ((0, -height % 16), (0, -width % 16))
    mask = np.pad(gen, padding, mode='edge')
    picture = Image.fromarray(np.pad(guide, padding + ((0, 0),), mode='edge'))
    mode, keep, low, high = select_reference(mask)
    args.out.mkdir(parents=True, exist_ok=False)
    pipe = Flux2KleinInpaintPipeline.from_pretrained(
        str(KLEIN), local_files_only=True, torch_dtype=torch.bfloat16).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    original_prepare = pipe.prepare_image_latents
    for condition in ('full', mode):
        def prepare_references(self, *positional, **keywords):
            latents, ids = original_prepare(*positional, **keywords)
            if condition == 'full':
                return latents, ids
            selected = torch.as_tensor(keep.ravel(), device=latents.device)
            if selected.numel() != ids.shape[1]:
                raise ValueError('Unexpected reference token layout')
            if condition == 'crop':
                crop = self.image_processor.preprocess(
                    picture.crop((low, 0, high, mask.shape[0])),
                    height=mask.shape[0], width=high - low).to(latents)
                reference = self._pack_latents(self._encode_vae_image(image=crop, generator=None))
            else:
                reference = latents[:, selected]
            if reference.shape != latents[:, selected].shape:
                raise ValueError('Crop and position ID dimensions differ')
            return reference, ids[:, selected]

        pipe.prepare_image_latents = MethodType(prepare_references, pipe)
        with torch.inference_mode():
            prediction = pipe(prompt=prompt, image=picture,
                              mask_image=Image.fromarray(mask.astype('uint8') * 255),
                              width=mask.shape[1], height=mask.shape[0], strength=1.,
                              guidance_scale=4., num_inference_steps=50,
                              generator=torch.Generator(device='cuda').manual_seed(meta['seed'])).images[0]
        raw = np.array(prediction)[:height, :width]
        mixed, _, diagnostics = finish(raw, background, core, gen)
        alpha = np.where(core, 1., np.minimum(1., ndi.distance_transform_edt(full) / 4))
        final = np.rint(image + (mixed.astype(float) - image) * alpha[..., None]).astype('uint8')
        if not np.array_equal(final[~full], image[~full]):
            raise ValueError('Protected pixels changed')
        Image.fromarray(raw).save(args.out / (condition + '_raw.png'))
        path = args.out / (condition + '.png')
        Image.fromarray(final).save(path)
        record = dict(condition=condition, prompt=prompt, seed=meta['seed'],
                      total_tokens=int(keep.size), retained_tokens=int(keep.size if condition == 'full' else keep.sum()),
                      finish=diagnostics, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (args.out / (condition + '.json')).write_text(json.dumps(record, indent=2))
        print(condition, 'completed', flush=True)


if __name__ == '__main__':
    main()
