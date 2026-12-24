"""Hyperparameter sweep of stage 1: writes one train + one infer config per run; launches nothing.

  python misc/sweep.py --stage 1 [--best lr=0.0005 latent_dim=128 encoder_blocks=2 ...]

Run from methods/UCAE. Configs go to ../../configs/UCAE/sweep/s<stage>_<name>/, artifacts to
../../output/ucae/sweep/s<stage>_<name>/. Every run keeps all other values of the base train config
(configs/UCAE/structural/config_train_ucae.txt), including the training budget, so runs compare at equal steps.
Selection metric: median over analyses of the table-A relative L2 with the DECODED mean and scale (inference
summary.txt); a smaller model wins a tie (difference below the seed spread of stage 7).

Stages (each starts from the best values of the stages before it, passed with --best):
  1  learning rate            learningr in {0.0002, 0.0005, 0.001}            at the base network
  2  token size               latent_dim in {32, 64, 128, 256}            (encoder_blocks of the base)
  3  encoder depth            encoder_blocks in {1, 2, 4, 8}                  at the best latent_dim
  4  head size                head_size in {8, 16, 32} (heads = d / head_size)
  5  decoder depth            decoder_blocks in {1, 2, 4}
  6  scale-loss weight        lambda_ell in {1, 10, 100, 1000}
  7  seeds                    the best config and the runner-up of stages 2-3, seeds 1 and 2
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(HERE, '..', '..', 'configs', 'UCAE', 'structural', 'config_train_ucae.txt')
INFER = os.path.join(HERE, '..', '..', 'configs', 'UCAE', 'structural', 'config_infer_ucae.txt')

GRID = {
    1: [('lr', {'learningr': x}) for x in (0.0002, 0.0005, 0.001)],
    2: [(f'd{d}', {'latent_dim': d}) for d in (32, 64, 128, 256)],
    3: [(f'L{L}', {'encoder_blocks': L}) for L in (1, 2, 4, 8)],
    4: [(f'head{h}', {'head_size': h}) for h in (8, 16, 32)],
    5: [(f'M{m}', {'decoder_blocks': m}) for m in (1, 2, 4)],
    6: [(f'lambda_ell{x}', {'lambda_ell': float(x)}) for x in (1, 10, 100, 1000)],
}
SEEDS = 7


def runs(stage, best, runner_up=None):
    """-> list of (run name, overrides of the base config)."""
    if stage == SEEDS:
        out = [(f'best_seed{s}', dict(best, seed=s)) for s in (1, 2)]
        if runner_up:
            out += [(f'second_seed{s}', dict(best, **runner_up, seed=s)) for s in (1, 2)]
        return out
    out = []
    for name, over in GRID[stage]:
        if name == 'lr':
            name = f"lr{over['learningr']}"
        cfg = dict(best, **over)
        d, h = cfg.get('latent_dim', 128), cfg.get('head_size', 16)
        if d % h == 0 and d >= h:                                       # at least one head of size h
            out.append((name, cfg))
    return out


def rewrite(text, values):
    """Replace the value of every key in `values` in a flat config text (comments kept); append missing keys."""
    lines, done = [], set()
    for line in text.splitlines():
        parts = line.split()
        key = parts[0].lower() if parts and not line.lstrip().startswith('%') else None
        if key in values:
            comment = ('    #' + line.split('#', 1)[1]) if '#' in line else ''
            line = f'{key:22s} {values[key]}{comment}'
            done.add(key)
        lines.append(line)
    lines += [f'{k:22s} {v}' for k, v in values.items() if k not in done]
    return '\n'.join(lines) + '\n'


def parse_pairs(pairs):
    out = {}
    for p in pairs or []:
        k, v = p.split('=', 1)
        out[k if k != 'lr' else 'learningr'] = float(v) if '.' in v else int(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', type=int, required=True, choices=range(1, SEEDS + 1))
    ap.add_argument('--best', nargs='*', help='key=value of the best runs so far, e.g. lr=0.0005 latent_dim=128')
    ap.add_argument('--runner-up', nargs='*', help='stage 7 only: key=value of the second-best config of stages 2-3')
    args = ap.parse_args(argv)
    base, infer = open(BASE, encoding='utf-8').read(), open(INFER, encoding='utf-8').read()
    for name, over in runs(args.stage, parse_pairs(args.best), parse_pairs(args.runner_up)):
        tag = f's{args.stage}_{name}'
        out = f'../../output/ucae/sweep/{tag}'
        folder = os.path.join(HERE, '..', '..', 'configs', 'UCAE', 'sweep', tag)
        os.makedirs(folder, exist_ok=True)
        head = f'% sweep stage {args.stage}, run {name}: {over} (written by methods/UCAE/misc/sweep.py)\n'
        train = rewrite(base, dict(over, modelpath=f'{out}/model.pth', log_file_dir=f'{out}/train.log'))
        test = rewrite(infer, dict(modelpath=f'{out}/model.pth', inference_output_dir=f'{out}/infer'))
        for fname, text in (('config_train_ucae.txt', train), ('config_infer_ucae.txt', test)):
            with open(os.path.join(folder, fname), 'w', encoding='utf-8', newline='\n') as f:
                f.write(head + text)
        print(f'python UCAE_main.py --config ../../configs/UCAE/sweep/{tag}/config_train_ucae.txt')


if __name__ == '__main__':
    sys.exit(main())
