"""The extra runs after the final set, in order, then one results bundle.

 1. final_plain       the published PRISM fine-tuned 10k iterations without LUCID (the control)
 2. interp_a*         weight blends PRISM -> LUCID on PRISM at alpha 0.25 / 0.5 / 0.75 (scoring only)
 3. final_tau003      LUCID on PRISM with tau_ASM = 0.03
 4. final_tau002      LUCID on PRISM with tau_ASM = 0.02
 5. final_tgate       LUCID on PRISM with the transmission-aware gate (same block count as LUCID)
 6. <best>_seed1      a second seed of the best of 3-5, only if it beats LUCID on PRISM
                      by more than the seed noise on at least 3 of the 4 paired sets
 7. results/extra_runs_bundle.zip   everything to copy to the Mac

Every training run has the final set's recipe (published PRISM, same length, seed 0) and is
scored the same way. Started by scripts/start_extra_queue.sh. Safe to start again: what is
done is skipped and an interrupted run resumes. Waits for any other runner to finish first.
"""
import argparse
import csv
import fcntl
import glob
import json
import os
import os.path as osp
import re
import sys
import time
import zipfile

import yaml

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import run_ablation as ra  # noqa: E402  (also changes to the repository root)

PUB = {'_published': True}
CANDIDATES = [  # (name, colabator flags, model_type)
    ('final_tau003', dict(PUB, uncertainty_threshold=0.03), None),
    ('final_tau002', dict(PUB, uncertainty_threshold=0.02), None),
    ('final_tgate', dict(PUB), 'Colabator_by_Depth_TGate'),
]
CONTROL = ('final_plain', dict(PUB, mc_K=1, use_quadtree=False), 'Colabator_by_Depth_Plain')
ALPHAS = (0.25, 0.5, 0.75)
LUCID_RUNS = ('v2_prism_final_lucid', 'v2_prism_final_lucid_seed1')
NOISE_DB = 0.15  # about the largest PSNR difference between the two seeds of one configuration
MIN_RETENTION = 0.30
INTERP_DIR = 'experiments/interp_prism_lucid'
DECISION = f'{ra.OUT}/extra_decision.txt'
BUNDLE = 'results/extra_runs_bundle.zip'


def one_run(name, flags, model_type, iters):
    """Train (resuming if needed) and score one run. Returns the weights path, or None."""
    exp, log = f'v2_prism_{name}', f'train_prism_{name}.log'
    weights = f'experiments/{exp}/models/net_g_latest.pth'
    config = ra.write_config('prism', exp, flags, iters)
    if model_type:
        with open(config) as f:
            opt = yaml.safe_load(f)
        opt['model_type'] = model_type
        with open(config, 'w') as f:
            yaml.safe_dump(opt, f, sort_keys=False)
    attempt = 0
    while attempt < 5 and not osp.isfile(weights):
        attempt += 1
        ra.say(f'training {exp} (attempt {attempt})')
        if ra.train(config, log):
            text = ra.tail(log, 40)
            if 'OutOfMemoryError' in text or 'CUDA out of memory' in text:
                attempt -= 1  # someone else took the GPU
                ra.say(f'{exp} ran out of GPU memory (shared GPU), waiting and resuming')
                ra.wait_for_gpu(ra.TRAIN_GB)
            else:
                ra.say(f'{exp} stopped early:\n' + ra.tail(log))
            time.sleep(30)
    if not osp.isfile(weights):
        ra.say(f'FAILED {exp} after 5 attempts, moving on')
        return None
    if not osp.exists(f'{ra.OUT}/finished_{exp}'):
        ra.say(f'finished {exp}: {ra.summary(log)}' + gate_note(log))
        ra.prune(exp)
        open(f'{ra.OUT}/finished_{exp}', 'w').close()
    ra.paper_score('prism', weights, exp)
    ra.extra_scores('prism', weights, exp, flags)
    return weights


def last(log, key):
    path = f'{ra.OUT}/{log}'
    if not osp.exists(path):
        return None
    found = re.findall(rf'{key}: ([\d.e+-]+)', open(path, errors='replace').read())
    return float(found[-1]) if found else None


def gate_note(log):
    keys = ('gate_pass_tgate_avg', 'gate_same_as_lucid_avg', 'gate_pass_jspace_fixed_avg')
    vals = [last(log, k) for k in keys]
    if None in vals:
        return ''
    return (f'; gate kept {vals[0]:.1%} of blocks, {vals[1]:.1%} of them the same as LUCID\'s '
            f'(a fixed tau on the clean-image error would keep {vals[2]:.1%})')


def interpolations():
    lucid = f'experiments/{LUCID_RUNS[0]}/models/net_g_latest.pth'
    for alpha in ALPHAS:
        name = f'interp_a{int(alpha * 100):03d}'
        path = f'{INTERP_DIR}/{name}.pth'
        if not osp.isfile(path):
            code = ra.run([sys.executable, 'scripts/eval/interpolate_weights.py', '--a', ra.PUBLISHED, '--b', lucid,
                           '--alpha', str(alpha), '--out', path], f'{name}.log')
            if code:
                ra.say(f'FAILED blending {name}:\n' + ra.tail(f'{name}.log', 5))
                continue
        ra.paper_score('prism', path, name)


def paired(exp):
    """PSNR on the 4 paired sets, as in the analysis tables."""
    out = {}
    with open('results/paper_v2.csv', newline='') as f:
        for r in csv.DictReader(f):
            if r['run'] == exp and (r['dataset'], r['size']) in {('sots_indoor', 'native'), ('ihaze', '256'),
                                                                 ('ohaze', '256')}:
                out[r['dataset']] = float(r['psnr'])
    with open('results/ablation_v2.csv', newline='') as f:
        for r in csv.DictReader(f):
            if r['run'] == exp and (r['dataset'], r['size']) == ('sots_outdoor', '256'):
                out['sots_outdoor'] = float(r['psnr'])
    return out if len(out) == 4 else None


def choose():
    """The candidate worth a second seed, or None. Writes the reasoning to DECISION."""
    refs = [paired(e) for e in LUCID_RUNS]
    if None in refs:
        ra.say('decision skipped: the LUCID on PRISM scores are missing')
        return None
    ref = {k: sum(r[k] for r in refs) / len(refs) for k in refs[0]}
    lines = ['LUCID on PRISM (mean of 2 seeds): ' + ', '.join(f'{k} {v:.2f}' for k, v in ref.items())]
    best, best_gain = None, None
    for name, flags, model_type in CANDIDATES:
        exp = f'v2_prism_{name}'
        got, retention = paired(exp), last(f'train_prism_{name}.log', 'data_retention_avg')
        if got is None:
            lines.append(f'{exp}: not scored')
            continue
        diff = {k: got[k] - ref[k] for k in ref}
        wins = sum(d > NOISE_DB for d in diff.values())
        gain = sum(diff.values()) / len(diff)
        ok = wins >= 3 and (retention is None or retention >= MIN_RETENTION)
        lines.append(f'{exp}: retention {retention if retention is None else f"{retention:.1%}"}, '
                     + ', '.join(f'{k} {d:+.2f}' for k, d in diff.items())
                     + f' dB, beats by > {NOISE_DB} dB on {wins}/4, mean {gain:+.2f} dB'
                     + (' -> QUALIFIES' if ok else ''))
        if ok and (best_gain is None or gain > best_gain):
            best, best_gain = (name, flags, model_type), gain
    lines.append(f'second seed: {best[0] if best else "none (no candidate beats LUCID on PRISM beyond noise)"}')
    with open(DECISION, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    ra.say('decision:\n' + '\n'.join(lines))
    return best


def bundle():
    curves = f'{ra.OUT}/val_curves.txt'
    with open(curves, 'w') as out:
        for log in sorted(glob.glob(f'{ra.OUT}/train_prism_final_*.log')):
            keep = [l.rstrip() for l in open(log, errors='replace')
                    if 'Validation' in l or re.search(r'# (psnr|ssim|lpips)', l)]
            out.write(f'== {osp.basename(log)}\n' + '\n'.join(keep) + '\n\n')
    files = ['results/paper_v2.csv', 'results/ablation_v2.csv', f'{ra.OUT}/status.txt', curves, DECISION]
    os.makedirs('results', exist_ok=True)
    with zipfile.ZipFile(BUNDLE, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if osp.exists(f):
                z.write(f)
    ra.say(f'=== EXTRA RUNS DONE. Copy {BUNDLE} to the Mac ===')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hours', type=float, default=None, help='pause by itself after this many hours')
    args = ap.parse_args()
    os.makedirs(ra.OUT, exist_ok=True)
    lock = open(f'{ra.OUT}/lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        ra.say('extra queue: another run is going, waiting for it to finish')
        fcntl.flock(lock, fcntl.LOCK_EX)  # blocks until the other runner exits
    if osp.exists(ra.PAUSE):
        os.remove(ra.PAUSE)
    if args.hours:
        ra.DEADLINE = time.time() + args.hours * 3600
    ra.say('=== EXTRA RUNS: started ===')
    for test in ('tests/test_e1_matched_gate.py', 'tests/test_transmission_aware_gate.py'):
        if ra.run([sys.executable, test], 'tests_extra.log'):
            ra.stop(f'{test} failed:\n' + ra.tail('tests_extra.log'))
    ra.say('PASS unit tests')
    if not ra.prepare_fade():
        ra.stop('FADE is needed for the RTTS score')
    with open(f'{ra.OUT}/decision_prism.json') as f:
        iters = json.load(f)['iters']  # the same length as the final set

    one_run(*CONTROL, iters)
    interpolations()
    for cand in CANDIDATES:
        one_run(*cand, iters)
    best = choose()
    if best:
        name, flags, model_type = best
        one_run(f'{name}_seed1', dict(flags, _seed=1), model_type, iters)
    bundle()


if __name__ == '__main__':
    main()
