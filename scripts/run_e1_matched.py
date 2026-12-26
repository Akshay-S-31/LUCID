"""One extra final run: E1 with the matched ASM gate, trained and scored like the final set.

v2_prism_final_e1_matched = the published PRISM + LUCID + per-image airlight, with the
gate keeping as many blocks per image as LUCID's A = 1 gate (model_type
Colabator_by_Depth_E1Matched). It is the counterpart of v2_prism_final_airlight_only,
whose gate used the fixed tau_ASM and kept ~90% of pixels.

Started by scripts/start_e1_matched.sh; safe to start again (resumes, skips what is done).
Scores land in the same files as the final set: results/paper_v2.csv and
results/ablation_v2.csv (SOTS-Outdoor).
"""
import argparse
import fcntl
import json
import os
import os.path as osp
import sys
import time

import yaml

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import run_ablation as ra  # noqa: E402  (also changes to the repository root)

NAME = 'final_e1_matched'
FLAGS = {'_published': True, 'use_airlight_est': True}
MODEL_TYPE = 'Colabator_by_Depth_E1Matched'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hours', type=float, default=None, help='pause by itself after this many hours')
    args = ap.parse_args()
    os.makedirs(ra.OUT, exist_ok=True)
    lock = open(f'{ra.OUT}/lock', 'w')  # the same lock as the main runner: never both at once
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit('already running')
    if osp.exists(ra.PAUSE):
        os.remove(ra.PAUSE)
    if args.hours:
        ra.DEADLINE = time.time() + args.hours * 3600
    ra.say('=== E1 with the matched gate: started ===')
    if ra.run([sys.executable, 'tests/test_e1_matched_gate.py'], 'tests_e1_matched.log'):
        ra.stop('matched-gate unit tests failed:\n' + ra.tail('tests_e1_matched.log'))
    ra.say('PASS matched-gate unit tests')
    if not ra.prepare_fade():
        ra.stop('FADE is needed for the RTTS score')

    with open(f'{ra.OUT}/decision_prism.json') as f:
        iters = json.load(f)['iters']  # the same length as the final set
    exp, log = f'v2_prism_{NAME}', f'train_prism_{NAME}.log'
    weights = f'experiments/{exp}/models/net_g_latest.pth'
    config = ra.write_config('prism', exp, FLAGS, iters)
    with open(config) as f:
        opt = yaml.safe_load(f)
    opt['model_type'] = MODEL_TYPE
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
        ra.stop(f'{exp} failed after 5 attempts')
    if not osp.exists(f'{ra.OUT}/finished_{exp}'):
        ra.say(f'finished {exp}: {ra.summary(log)}; {gate_summary(log)}')
        ra.prune(exp)
        open(f'{ra.OUT}/finished_{exp}', 'w').close()
    ra.paper_score('prism', weights, exp)
    ra.extra_scores('prism', weights, exp, FLAGS)
    ra.say('=== E1 with the matched gate: DONE. Results: results/paper_v2.csv, results/ablation_v2.csv ===')


def gate_summary(log):
    import re
    text = open(f'{ra.OUT}/{log}', errors='replace').read()
    m = re.findall(r'gate_pass_matched_avg: ([\d.e+-]+)', text)
    f = re.findall(r'gate_pass_e1_fixed_avg: ([\d.e+-]+)', text)
    if not m or not f:
        return 'gate pass rates not logged'
    return f'gate kept {float(m[-1]):.1%} of blocks (the first E1 gate would have kept {float(f[-1]):.1%})'


if __name__ == '__main__':
    main()
