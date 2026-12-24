"""Score one checkpoint exactly the way the LUCID paper was scored (docs/REPRODUCE.md).

1. Dehazed outputs are written as PNG files:
   - CORUN checkpoints: the paper's own corun_colabator/simple_test.py, unchanged.
   - PRISM / HazeFlow: the same steps (cv2 read, optional cv2.resize to 256, run,
     clamp, 8-bit PNG), with RGB input as these networks expect, and each
     wrapper's official padding.
2. Paired sets: the paper's scripts/eval/evaluate_full.py on those files
   (PSNR, SSIM, LPIPS, BRISQUE, NIMA, NIQE, MUSIQ).
   SOTS-Indoor at native size, I-HAZE and O-HAZE with --size 256, as in the paper.
3. RTTS: BRISQUE and NIMA as scripts/eval/evaluate.py computes them (pyiqa on the
   files), plus NIQE, MUSIQ and the PRISM paper's PAQ2PIQ, CLIPIQA and NIMA-VGG,
   plus FADE with PyFADE on the folder, as fade_results/run_fade_rtts.py does.

One row per set goes to results/paper_v2.csv. Interrupted runs continue.
Outputs stay in results/paper_v2/<run>/ for figures; RTTS outputs (about 2 GB)
are deleted after scoring unless --keep_rtts is given.

    python scripts/eval/paper_eval.py --kind prism --weights <net_g.pth> --run v2_prism_final_v2 --keep_rtts
"""
import argparse
import csv
import glob
import os
import os.path as osp
import re
import shutil
import subprocess
import sys

import cv2
import numpy as np
import torch

HERE = osp.dirname(osp.abspath(__file__))
ROOT = osp.abspath(osp.join(HERE, '..', '..'))
sys.path[:0] = [osp.join(HERE, '..'), HERE]

# name, hazy folder, clean folder, size (0 = native), as in docs/REPRODUCE.md
SETS = [
    ('sots_indoor', 'Datasets/SOTS/indoor/hazy', 'Datasets/SOTS/indoor/gt_aligned', 0),
    ('ihaze', 'Datasets/ihaze/I-HAZE/test/hazy', 'Datasets/ihaze/I-HAZE/test/clear', 256),
    ('ohaze', 'Datasets/ohaze/O-HAZY/hazy', 'Datasets/ohaze/O-HAZY/GT', 256),
    ('rtts', 'Datasets/RTTS/RTTS/JPEGImages', None, 0),
]
PAIRED_KEYS = {'PSNR': 'psnr', 'SSIM': 'ssim', 'LPIPS': 'lpips', 'BRISQUE': 'brisque', 'NIMA': 'nima',
               'NIQE': 'niqe', 'MUSIQ': 'musiq'}
RTTS_METRICS = {'brisque': ('brisque', {}), 'nima': ('nima', {}), 'niqe': ('niqe', {}), 'musiq': ('musiq', {}),
                'paq2piq': ('paq2piq', {}), 'clipiqa': ('clipiqa', {}),
                'nima_vgg': ('nima', dict(base_model_name='vgg16', train_dataset='ava', num_classes=10))}
COLUMNS = ['run', 'generator', 'weights', 'dataset', 'size', 'n', 'psnr', 'ssim', 'lpips', 'brisque', 'nima', 'niqe',
           'musiq', 'paq2piq', 'clipiqa', 'nima_vgg', 'fade']
ENV = dict(os.environ, HF_HUB_OFFLINE='True',
           PYTHONPATH=os.pathsep.join(['.', 'basicsr_modified', os.environ.get('PYTHONPATH', '')]).rstrip(os.pathsep))


def inputs(folder):
    """The files simple_test.py reads."""
    return glob.glob(osp.join(folder, '*.png')) + glob.glob(osp.join(folder, '*.jpg'))


def generate_corun(weights, hazy, out_root, name, size):
    cmd = [sys.executable, 'corun_colabator/simple_test.py', '--opt', 'dehazing_options/valid_corun.yml',
           '--input_dir', hazy, '--result_dir', out_root, '--weights', weights, '--dataset', name]
    if size:
        cmd += ['--size', str(size)]
    subprocess.run(cmd, check=True, env=ENV)


@torch.no_grad()
def generate_wrapped(net, hazy, out_dir, size, device):
    os.makedirs(out_dir, exist_ok=True)
    for path in inputs(hazy):
        dst = osp.join(out_dir, osp.splitext(osp.basename(path))[0] + '.png')
        if osp.exists(dst):
            continue
        img = cv2.imread(path)
        if size:
            img = cv2.resize(img, (size, size))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
        out = net(x)[0].clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        out = cv2.cvtColor(np.rint(out * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(dst + '.tmp.png', out)
        os.replace(dst + '.tmp.png', dst)
        torch.cuda.empty_cache()


def score_paired(out_dir, gt, size):
    cmd = [sys.executable, 'scripts/eval/evaluate_full.py', '--input_dir', out_dir, '--gt_dir', gt]
    if size:
        cmd += ['--size', str(size)]
    text = subprocess.run(cmd, check=True, env=ENV, capture_output=True, text=True).stdout
    row = {PAIRED_KEYS[k]: f'{float(v):.4f}' for k, v in re.findall(r'Average (\w+):\s+([-\d.eE+]+)', text)}
    n = re.search(r'Evaluated (\d+) paired', text)
    row['n'] = n.group(1) if n else '0'
    return row


# PyFADE needs numpy >= 2.2, the training environment has 1.26, so FADE runs in its own Python,
# named in this file (written once by hand, see docs). Without it, this Python is tried.
FADE_PYTHON = 'experiments/fade_python'
FADE_CODE = ('import sys; from pyfade import fade; '
             'print("FADE_MEAN", float(fade(sys.argv[1], workers=8, progress=False).mean_score))')


def fade_python():
    return open(FADE_PYTHON).read().strip() if osp.exists(FADE_PYTHON) else sys.executable


def fade_env():
    return {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'PYTHONHOME')}


def fade_mean(folder):
    res = subprocess.run([fade_python(), '-c', FADE_CODE, folder], capture_output=True, text=True, env=fade_env())
    found = re.search(r'FADE_MEAN ([\d.eE+-]+)', res.stdout)
    if not found:
        sys.exit('FADE failed:\n' + (res.stderr or res.stdout)[-800:])
    return float(found.group(1))


def score_rtts(out_dir, device):
    import pyiqa
    # FADE is the paper's main RTTS metric: no row without it. The outputs stay, so a rerun scores them.
    check = subprocess.run([fade_python(), '-c', 'import pyfade'], capture_output=True, text=True, env=fade_env())
    if check.returncode:
        sys.exit(f'FADE missing: PyFADE cannot be imported by {fade_python()} (set it in {FADE_PYTHON})')
    files = sorted(inputs(out_dir))
    row = {'n': str(len(files))}
    for key, (name, options) in RTTS_METRICS.items():
        try:
            metric = pyiqa.create_metric(name, device=device, **options)
        except Exception as exc:  # noqa: BLE001 - a metric whose weights cannot be fetched is left empty
            print(f'SKIP {key}: {type(exc).__name__}: {exc}')
            continue
        total = sum(float(metric(f)) for f in files)
        row[key] = f'{total / len(files):.4f}'
        print(key, row[key], flush=True)
        del metric
        torch.cuda.empty_cache()
    row['fade'] = f'{fade_mean(out_dir):.4f}'
    print('fade', row['fade'], flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', choices=['prism', 'corun', 'hazeflow'], required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--keep_rtts', action='store_true', help='keep the RTTS outputs for figures')
    ap.add_argument('--csv', default='results/paper_v2.csv')
    args = ap.parse_args()
    os.chdir(ROOT)

    done = set()
    if osp.exists(args.csv):
        with open(args.csv, newline='') as f:
            done = {(r['run'], r['dataset']) for r in csv.DictReader(f)}
    out_root = f'results/paper_v2/{args.run}'
    device = torch.device('cuda')
    net = None
    for name, hazy, gt, size in SETS:
        if (args.run, name) in done:
            continue
        if not osp.isdir(hazy) or (gt and not osp.isdir(gt)):
            print(f'SKIP {name}: data not found')
            continue
        out_dir = f'{out_root}/{name}'
        print(f'== {args.run} {name}', flush=True)
        if len(inputs(out_dir)) < len(inputs(hazy)):
            if args.kind == 'corun':
                generate_corun(args.weights, hazy, out_root, name, size)
            else:
                if net is None:
                    from lucid_nets import load_generator
                    net = load_generator(args.kind, args.weights, device)
                generate_wrapped(net, hazy, out_dir, size, device)
        torch.cuda.empty_cache()
        row = score_paired(out_dir, gt, size) if gt else score_rtts(out_dir, device)
        row.update(run=args.run, generator=args.kind, weights=args.weights, dataset=name,
                   size=str(size) if size else 'native')
        new = not osp.exists(args.csv)
        with open(args.csv, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS, restval='')
            if new:
                writer.writeheader()
            writer.writerow(row)
        print(row, flush=True)
        if name == 'rtts' and not args.keep_rtts:
            shutil.rmtree(out_dir, ignore_errors=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
