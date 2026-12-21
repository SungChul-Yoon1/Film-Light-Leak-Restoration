"""Run F/C0/C5 or fixed-caption/automatic-caption comparisons on one image."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo', type=Path)
    parser.add_argument('range_mask', type=Path)
    parser.add_argument('--core', type=Path, required=True)
    parser.add_argument('--colour', choices=['white', 'red'], required=True)
    parser.add_argument('--comparison', choices=['reference', 'caption'], default='reference')
    parser.add_argument('--prompt', help='Reference comparison only. Otherwise generate one shared caption.')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.comparison == 'caption' and args.prompt:
        parser.error('--prompt is only supported by the reference comparison')
    args.out.mkdir(parents=True, exist_ok=False)
    conditions = [('F', 'F', False), ('C0', 'C0', False), ('C5', 'C5', False)]
    if args.comparison == 'caption':
        conditions = [('automatic', 'F', False), ('fixed', 'F', True)]
    shared_prompt = args.prompt
    guide_hash = None
    for name, arm, fixed in conditions:
        dest = args.out / name
        command = [sys.executable, str(ROOT / 'src/restore.py'), str(args.photo.resolve()),
                   str(args.range_mask.resolve()), '--core', str(args.core.resolve()),
                   '--colour', args.colour, '--arm', arm, '--out', str(dest), '--no-compare']
        if fixed:
            command.append('--fixed-prompt')
        elif shared_prompt:
            command.extend(['--prompt', shared_prompt])
        subprocess.run(command, check=True)
        digest = hashlib.sha256((dest / 'flux_input.png').read_bytes()).hexdigest()
        if guide_hash is not None and digest != guide_hash:
            raise ValueError('Condition changed the prefilled guide')
        guide_hash = digest
        if args.comparison == 'reference' and shared_prompt is None:
            shared_prompt = json.loads((dest / 'caption.json').read_text())['caption']
    if args.comparison == 'reference':
        prompts = {json.loads((args.out / name / 'meta.json').read_text())['core']['prompt']
                   for name, _, _ in conditions}
        if len(prompts) != 1:
            raise ValueError('Prompts differ across reference conditions')
    print('Finished', args.out)


if __name__ == '__main__':
    main()
