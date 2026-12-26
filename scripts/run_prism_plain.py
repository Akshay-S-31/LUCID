"""One extra final run: the published PRISM fine-tuned 10k iterations without LUCID.

v2_prism_final_plain = the published PRISM + the same Stage-2 training as the final set
(data, losses, seed, length), with LUCID's parts off (model_type Colabator_by_Depth_Plain):
no MC Dropout, no ASM gate, no quadtree router. It puts the raw published PRISM on the
same 10k-iteration footing as LUCID on PRISM and V2.

Started by scripts/start_prism_plain.sh; safe to start again (resumes, skips what is done).
Scores land in results/paper_v2.csv and results/ablation_v2.csv (SOTS-Outdoor).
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

NAME = 'final_plain'
FLAGS = {'_published': True, 'mc_K': 1, 'use_quadtree': False}
MODEL_TYPE = 'Colabator_by_Depth_Plain'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hours', type=float, default=None, help='pause by itself after this many hours')
    args = ap.parse_args()
    os.makedirs(ra.OUT, exist_ok=True)
    lock = open(f'{ra.OUT}/lock', 'w')  # the same lock as the main runner: never two at once
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit('already running')
    if osp.exists(ra.PAUSE):
        os.remove(ra.PAUSE)
    if args.hours:
        ra.DEADLINE = time.time() + args.hours * 3600
    ra.say('=== PRISM fine-tuned without LUCID: started ===')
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
        # Retention is 100% here by design (no gate, no router), so the "stuck near 100%" alert is expected.
        ra.say(f'finished {exp}: {ra.summary(log)} (100% is expected: no LUCID filtering)')
        ra.prune(exp)
        open(f'{ra.OUT}/finished_{exp}', 'w').close()
    ra.paper_score('prism', weights, exp)
    ra.extra_scores('prism', weights, exp, FLAGS)
    ra.say('=== PRISM fine-tuned without LUCID: DONE. Results: results/paper_v2.csv, results/ablation_v2.csv ===')


if __name__ == '__main__':
    main()
