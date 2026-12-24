"""Run the LUCID v2 ablation end to end: setup, checks, timing, training, evaluation.

The runs use PRISM's generator. CORUN is the fallback, used only if PRISM fails.

Started by scripts/start_ablation.sh. Safe to start again at any point: finished
runs are skipped and an interrupted run resumes from its last checkpoint.

Creating experiments/ablation_v2/PAUSE (scripts/pause_ablation.sh), or reaching
the --hours limit, saves at the current iteration and frees the GPU.
"""
import argparse
import csv
import datetime
import fcntl
import glob
import json
import os
import os.path as osp
import re
import shutil
import subprocess
import sys
import time

import yaml

ROOT = osp.abspath(osp.join(osp.dirname(osp.abspath(__file__)), '..'))
os.chdir(ROOT)
OUT = 'experiments/ablation_v2'
PAUSE = osp.join(ROOT, OUT, 'PAUSE')
DEADLINE = None
PLATFORMS = ('prism', 'corun')  # the first usable one is used
# Official checkpoints, from the README of each repository.
PRISM = 'pretrained_weights/prism'
PRISM_IDS = {'s1': '1YU09dIpD6AWsI6r8uRn8Tdi_HZeQm6ya', 's2': '1s_233VtaVAK6spduHL1uDDdapYlauWQd'}
HAZEFLOW = 'pretrained_weights/hazeflow'
HAZEFLOW_ID = '1m8OVRi-3m7-u0bGWFS5W2ZpZM06XyLJd'
MAX_HOURS_PER_RUN = 20.0
TRAIN_GB = 12  # free GPU memory a training run waits for
SCORE_GB = 6  # and a scoring job
LENGTHS = (10000, 5000)

# The ablation, in order. Each row adds one modification.
RUNS = [
    ('lucid_v1', {}),
    ('e1', {'use_airlight_est': True}),
    ('e1_e7', {'use_airlight_est': True, 'memory_bank_mode': 'region'}),
    ('e1_e7_e5', {'use_airlight_est': True, 'memory_bank_mode': 'region', 'use_aleatoric': True}),
]
# Full v2 minus one part, after everything else. v2 without E5 is e1_e7 above.
EXTRA_RUNS = [
    ('e7_e5', {'memory_bank_mode': 'region', 'use_aleatoric': True}),
    ('e1_e5', {'use_airlight_est': True, 'use_aleatoric': True}),
]
# P1 and P4 again with another seed, to tell a real difference from run-to-run noise.
SEED_RUNS = [
    ('lucid_v1_seed1', {'_seed': 1}),
    ('e1_e7_e5_seed1', {'_seed': 1, 'use_airlight_est': True, 'memory_bank_mode': 'region', 'use_aleatoric': True}),
]
# The final set: the same recipe as the LUCID paper, which started from the
# published, already real-haze-adapted CORUN+. Here: the published PRISM.
# Most important first, so a shortened session still has the main comparison.
PUBLISHED = f'{PRISM}/s2.pth'  # the published PRISM model (file name from its download)
V2 = {'use_airlight_est': True, 'memory_bank_mode': 'region', 'use_aleatoric': True}
FINAL_RUNS = [
    ('final_v2', dict(V2, _published=True)),                                          # LUCID v2
    ('final_lucid', {'_published': True}),                                            # LUCID, no additions
    ('final_no_aleatoric', {'_published': True, 'use_airlight_est': True, 'memory_bank_mode': 'region'}),
    ('final_no_airlight', {'_published': True, 'memory_bank_mode': 'region', 'use_aleatoric': True}),
    ('final_no_labelpool', {'_published': True, 'use_airlight_est': True, 'use_aleatoric': True}),
    ('final_airlight_only', {'_published': True, 'use_airlight_est': True}),
]
# V2 and LUCID again with seed 1: shows which differences are larger than run-to-run noise.
FINAL_SEED_RUNS = [
    ('final_v2_seed1', dict(V2, _published=True, _seed=1)),
    ('final_lucid_seed1', {'_published': True, '_seed': 1}),
]
# Outputs kept in full for the figures (RTTS outputs of the other runs are deleted after scoring).
FIGURE_RUNS = {'v2_prism_final_v2', 'v2_prism_final_lucid', 'prism_published'}
ENV = dict(os.environ, LUCID_PAUSE_FILE=PAUSE, HF_HUB_OFFLINE='True', MPLBACKEND='Agg', PYTHONUNBUFFERED='1',
           PYTHONPATH=os.pathsep.join(['.', 'basicsr_modified', os.environ.get('PYTHONPATH', '')]).rstrip(os.pathsep))


def say(msg):
    line = f'{datetime.datetime.now():%d %b %H:%M} | {msg}'
    print(line, flush=True)
    with open(f'{OUT}/status.txt', 'a') as f:
        f.write(line + '\n')


def run(cmd, log, env=ENV):
    """Run a command, streaming its output to `log`. Returns the exit code.

    On a pause, training gets time to save at its current iteration. Anything
    else is stopped and repeated next time. The runner then exits.
    """
    saves_itself = any(c.endswith('train.py') for c in cmd)
    if any(c.endswith('.py') and (c.startswith('corun_colabator/') or c.startswith('scripts/')) for c in cmd):
        wait_for_gpu(TRAIN_GB if saves_itself else SCORE_GB)
    with open(f'{OUT}/{log}', 'a') as f:
        f.write(f'\n$ {" ".join(cmd)}\n')
        f.flush()
        job = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        asked = None
        while True:
            try:
                code = job.wait(timeout=5)
                break
            except subprocess.TimeoutExpired:
                pass
            if DEADLINE and time.time() > DEADLINE and not osp.exists(PAUSE):
                say('time limit reached')
                open(PAUSE, 'w').close()
            if osp.exists(PAUSE):
                asked = asked or time.time()
                if not saves_itself or time.time() - asked > 900:
                    job.terminate()
    if osp.exists(PAUSE):
        say('PAUSED, the GPU is free. Continue with: bash scripts/start_ablation.sh')
        sys.exit(0)
    return code


def gpu_free_gb():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits', '-i', '0'],
                             capture_output=True, text=True, timeout=30).stdout
        return float(out.split()[0]) / 1024
    except Exception:
        return None


def wait_for_gpu(need):
    """The GPU is shared: wait until `need` GB are free instead of crashing with out-of-memory."""
    told = 0
    while True:
        free = gpu_free_gb()
        if free is None or free >= need:
            if told:
                say(f'GPU free again ({free:.1f} GB), continuing')
            return
        if DEADLINE and time.time() > DEADLINE:
            say('time limit reached')
            open(PAUSE, 'w').close()
        if osp.exists(PAUSE):
            say('PAUSED, the GPU is free. Continue with: bash scripts/start_ablation.sh')
            sys.exit(0)
        if time.time() - told > 1800:
            say(f'waiting for the GPU: {free:.1f} GB free, {need} GB needed (other users\' jobs are on it)')
            told = time.time()
        time.sleep(60)


def tail(log, n=15):
    with open(f'{OUT}/{log}', errors='replace') as f:
        return ''.join(f.readlines()[-n:])


def stop(msg):
    say(f'STOPPED: {msg}')
    sys.exit(1)


# ---------------------------------------------------------------- setup
ONLINE = dict(ENV, HF_HUB_OFFLINE='False')


def download(drive_id, path):
    """Fetch one Google Drive file. An interrupted download never looks finished."""
    if osp.isfile(path):
        return True
    os.makedirs(osp.dirname(path), exist_ok=True)
    say(f'downloading {osp.basename(path)}')
    code = run([sys.executable, '-m', 'gdown', drive_id, '-O', path + '.part'], 'setup.log', ONLINE)
    if code or not osp.isfile(path + '.part'):
        say('download failed:\n' + tail('setup.log', 5))
        return False
    os.replace(path + '.part', path)
    return True


def prepare_prism():
    """Download, convert and check PRISM's two official checkpoints."""
    for stage, drive_id in PRISM_IDS.items():
        raw, out = f'{PRISM}/raw/PRISM_{stage.upper()}.pth', f'{PRISM}/{stage}.pth'
        if osp.isfile(out):
            continue
        ok = download(drive_id, raw) and not run(
            [sys.executable, 'scripts/data/convert_prism_ckpt.py', '--src', raw, '--dst', out], 'setup.log')
        if not ok:
            say(f'PRISM {stage} is not usable:\n' + tail('setup.log', 8))
            if stage == 's1':
                return False
    code = run([sys.executable, 'scripts/checks/check_prism.py', '--raw', f'{PRISM}/raw/PRISM_S1.pth',
                '--converted', f'{PRISM}/s1.pth'], 'check_prism.log')
    say('PRISM check:\n' + tail('check_prism.log', 5))
    return code == 0


def prepare_references():
    """Files that only the comparison rows need. A failure here never stops a run."""
    if not osp.isfile(f'{HAZEFLOW}/published.pth') and download(HAZEFLOW_ID, f'{HAZEFLOW}/raw/hazeflow.pth'):
        run([sys.executable, 'scripts/data/convert_hazeflow_ckpt.py', '--src', f'{HAZEFLOW}/raw', '--dst', HAZEFLOW],
            'setup.log')


def prepare_metrics():
    """Cache the weights of the metrics the PRISM paper reports. True if available."""
    if osp.exists(f'{OUT}/metrics_ready'):
        return True
    code = run([sys.executable, '-c', 'import sys; sys.path.insert(0, "scripts/eval"); import pyiqa, eval_v2; '
                '[pyiqa.create_metric(n, device="cpu", **o) for n, o in eval_v2.PAPER.values()]'], 'setup.log', ONLINE)
    if code:
        say('the extra metrics could not be downloaded:\n' + tail('setup.log', 8))
        return False
    open(f'{OUT}/metrics_ready', 'w').close()
    return True


# ------------------------------------------------------------- training
def write_config(platform, name, flags, iters, **logger):
    with open(f'dehazing_options/train_lucid_v2_{platform}.yml') as f:
        opt = yaml.safe_load(f)
    opt['name'] = name
    flags = dict(flags)
    if '_seed' in flags:
        opt['manual_seed'] = flags.pop('_seed')
    if flags.pop('_published', False):  # start from the published PRISM model
        opt['path']['pretrain_network_g'] = f'./{PUBLISHED}'
    opt['colabator'].update(flags)
    opt['train']['total_iter'] = iters
    opt['logger'].update(logger)
    if 'print_freq' in logger:  # preflight only
        opt.pop('val')
        opt['datasets'].pop('val')
        opt['colabator']['ale_warmup_iters'] = 6
    path = f'{OUT}/{name}.yml'
    with open(path, 'w') as f:
        yaml.safe_dump(opt, f, sort_keys=False)
    return path


def train(config, log):
    return run([sys.executable, 'corun_colabator/train.py', '-opt', config, '--auto_resume'], log)


def preflight(platform):
    """Short real training runs of all four configurations.

    Returns (seconds per iteration, names of the configurations that work).
    """
    for d in glob.glob('experiments/preflight_*') + glob.glob('tb_logger/preflight_*'):
        shutil.rmtree(d)
    speed, good = None, []
    for i, (name, flags) in enumerate(RUNS):
        exp, log = f'preflight_{platform}_{name}', f'preflight_{platform}_{name}.log'
        if osp.exists(f'{OUT}/{log}'):
            os.remove(f'{OUT}/{log}')
        iters = 60 if i == 0 else 16
        code = train(write_config(platform, exp, flags, iters, print_freq=2, save_checkpoint_freq=8), log)
        if code == 0:  # the same experiment again, so that resuming is tested too
            code = train(write_config(platform, exp, flags, iters + 4, print_freq=2, save_checkpoint_freq=8), log)
        text = open(f'{OUT}/{log}', errors='replace').read()
        rows = re.findall(r'(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ INFO: .*?iter:\s*([\d,]+), lr.*', text)
        bad = code != 0 or not rows or re.search(r'l_pix: (nan|inf)', text)
        if bad:
            say(f'FAIL short run {exp}:\n' + tail(log))
            continue
        good.append(name)
        say(f'PASS short run {exp}')
        if i == 0:
            at = {int(n.replace(',', '')): datetime.datetime.strptime(t, '%Y-%m-%d %H:%M:%S') for t, n in reversed(rows)}
            speed = (at[60] - at[20]).total_seconds() / 40
        shutil.rmtree(f'experiments/{exp}', ignore_errors=True)
    return speed, good


def prune(name):
    """Drop the bulky resume files of a finished run; keep weights and pool images."""
    shutil.rmtree(f'experiments/{name}/training_states', ignore_errors=True)
    for pkl in glob.glob(f'experiments/{name}/models/memory_bank/*/memory_bank.pkl'):
        os.remove(pkl)


def summary(log):
    """Last logged retention and skipped steps, with alerts."""
    text = open(f'{OUT}/{log}', errors='replace').read()
    ret = re.findall(r'data_retention_avg: ([\d.e+-]+)', text)
    skipped = re.findall(r'skipped_steps: ([\d.e+-]+)', text)
    if not ret:
        return 'no retention logged'
    r = float(ret[-1])
    note = ' ALERT: below 20%' if r < 0.2 else ' ALERT: stuck near 100%' if r > 0.995 else ''
    return f'mean mask retention {r:.1%}{note}, skipped steps {float(skipped[-1]) if skipped else 0:.0f}'


def evaluate(kind, weights, name):
    done = f'{OUT}/evaluated_{name}'
    if osp.exists(done) or not osp.isfile(weights):
        return
    waiting = [d for d in ('Datasets/SOTS/indoor/gt_aligned', 'Datasets/SOTS/outdoor/gt', 'Datasets/RTTS/RTTS/JPEGImages')
               if not osp.isdir(d)]
    if waiting:
        say(f'evaluation of {name} postponed, test sets not copied yet: {waiting}')
        return
    code = run([sys.executable, 'scripts/eval/eval_v2.py', '--kind', kind, '--weights', weights, '--run', name], f'eval_{name}.log')
    say(f'{"evaluated" if code == 0 else "EVALUATION FAILED for"} {name}')
    if code == 0:
        open(done, 'w').close()


def prepare_fade():
    """PyFADE runs in its own Python (experiments/fade_python): it needs a newer numpy than training."""
    py = open('experiments/fade_python').read().strip() if osp.exists('experiments/fade_python') else sys.executable
    env = {k: v for k, v in ENV.items() if k not in ('PYTHONPATH', 'PYTHONHOME')}
    if run([py, '-c', 'import numpy, pyfade; pyfade.fade(numpy.zeros((64, 64, 3), "uint8") + 128)'], 'setup.log', env):
        say('FADE is not available yet; RTTS will be scored once experiments/fade_python names a Python with PyFADE')
        return False
    return True


def paper_score(kind, weights, name):
    """Score the way the LUCID paper did (scripts/eval/paper_eval.py). Never stops the runner."""
    done = f'{OUT}/paper_{name}'
    if osp.exists(done):
        return True
    if not osp.isfile(weights):
        say(f'paper scoring of {name} skipped: {weights} not found')
        return False
    say(f'scoring {name} with the paper\'s protocol')
    cmd = [sys.executable, 'scripts/eval/paper_eval.py', '--kind', kind, '--weights', weights, '--run', name]
    code = run(cmd + (['--keep_rtts'] if name in FIGURE_RUNS else []), f'paper_{name}.log')
    say(f'{"scored" if code == 0 else "PAPER SCORING FAILED for"} {name}' + ('' if code == 0 else ':\n' + tail(f'paper_{name}.log', 8)))
    if code == 0:
        open(done, 'w').close()
    return code == 0


def extra_scores(platform, weights, exp, flags):
    """SOTS-Outdoor (not in the paper's protocol) and, with aleatoric, the sigma check."""
    done = f'{OUT}/outdoor_{exp}'
    if not osp.exists(done):
        code = run([sys.executable, 'scripts/eval/eval_v2.py', '--kind', platform, '--weights', weights, '--run', exp,
                    '--datasets', 'sots_outdoor'], f'eval_{exp}.log')
        if code == 0:
            open(done, 'w').close()
    done = f'{OUT}/alecheck_{exp}'
    if flags.get('use_aleatoric') and not osp.exists(done):
        code = run([sys.executable, 'scripts/checks/check_aleatoric.py', '--exp', exp], f'alecheck_{exp}.log')
        say(f'aleatoric check {exp}:\n' + tail(f'alecheck_{exp}.log', 3))
        if code in (0, 2):  # 2 = ran, but the correlation was not positive
            open(done, 'w').close()


def efficiency():
    done = f'{OUT}/efficiency'
    if osp.exists(done):
        return
    models = [f'prism={PUBLISHED}']
    if run([sys.executable, 'scripts/eval/efficiency_v2.py', *sum([['--model', m] for m in models], [])],
           'efficiency.log') == 0:
        say('efficiency:\n' + tail('efficiency.log', 2))
        open(done, 'w').close()


def compare_with_paper():
    """Our scores for the published PRISM model next to the paper's (RTTS, native size)."""
    paper = {'musiq': 70.02, 'paq2piq': 74.05, 'clipiqa': 0.456, 'nima_vgg': 5.347}
    if not osp.exists('results/ablation_v2.csv'):
        return
    with open('results/ablation_v2.csv', newline='') as f:
        rows = [r for r in csv.DictReader(f) if (r['run'], r['dataset'], r['size']) == ('prism_published', 'rtts', 'native')]
    if rows:
        say('published PRISM on RTTS, ours (paper): '
            + ', '.join(f'{k} {rows[0].get(k) or "missing"} ({v})' for k, v in paper.items()))


def decide(platform):
    """Check a generator and pick its run length once. None if it cannot be used."""
    path = f'{OUT}/decision_{platform}.json'
    for saved in (path, f'{OUT}/decision.json'):  # the second is from the CORUN-only version
        if osp.exists(saved):
            with open(saved) as f:
                choice = json.load(f)
            if choice['platform'] == platform:
                return choice
    if platform == 'prism' and not prepare_prism():
        return None
    speed, good = preflight(platform)
    if speed is None:
        say(f'{platform}: the LUCID v1 short run failed')
        return None
    fits = [n for n in LENGTHS if n * speed / 3600 <= MAX_HOURS_PER_RUN]
    say(f'{platform}: {speed:.2f} s/iteration = {speed * 10000 / 3600:.1f} h per 10k')
    choice = dict(platform=platform, iters=fits[0] if fits else LENGTHS[-1], speed=speed, runs=good)
    with open(path, 'w') as f:
        json.dump(choice, f, indent=2)
    return choice


def ablation(platform, choice, runs, final=False):
    """Train and evaluate `runs` on one generator."""
    iters = choice['iters']
    hours = iters * choice['speed'] / 3600
    tested = [name for name, _ in RUNS]
    runs = [(name, flags) for name, flags in runs if name not in tested or name in choice['runs']]
    say(f'PLAN: {len(runs)} runs of {iters} iterations on {platform}, about {hours:.1f} h each')
    for name, flags in runs:
        exp, log = f'v2_{platform}_{name}', f'train_{platform}_{name}.log'
        weights = f'experiments/{exp}/models/net_g_latest.pth'
        config = write_config(platform, exp, flags, iters)
        attempt = 0
        while attempt < 5 and not osp.isfile(weights):
            attempt += 1
            say(f'training {exp} (attempt {attempt})')
            if train(config, log):
                text = tail(log, 40)
                if 'OutOfMemoryError' in text or 'CUDA out of memory' in text:
                    attempt -= 1  # someone else took the GPU; not a fault of the run
                    say(f'{exp} ran out of GPU memory (shared GPU), waiting and resuming')
                    wait_for_gpu(TRAIN_GB)
                else:
                    say(f'{exp} stopped early:\n' + tail(log))
                time.sleep(30)
        if not osp.isfile(weights):
            say(f'FAILED {exp} after 5 attempts')
            continue
        if not osp.exists(f'{OUT}/finished_{exp}'):
            say(f'finished {exp}: {summary(log)}')
            prune(exp)
            open(f'{OUT}/finished_{exp}', 'w').close()
        if final:
            paper_score(platform, weights, exp)
            extra_scores(platform, weights, exp, flags)
        else:
            evaluate(platform, weights, exp)


def main():
    global DEADLINE
    ap = argparse.ArgumentParser()
    ap.add_argument('--hours', type=float, default=None, help='pause by itself after this many hours')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    # Held for the life of this process; the shell scripts test it with flock.
    lock = open(f'{OUT}/lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit('already running')
    if osp.exists(PAUSE):
        os.remove(PAUSE)
    if args.hours:
        DEADLINE = time.time() + args.hours * 3600
    say('=== started ===' + (f' (pausing by itself after {args.hours:g} h)' if args.hours else ''))
    missing = [p for p in ('CORUN+.pth', 'daclip_ViT-B-32.pt', 'Datasets/RIDCP/rgb_500', 'Datasets/RIDCP/depth_500',
                           'Datasets/URHI', 'third_party/PRISM/prism/archs/psar_arch.py') if not osp.exists(p)]
    if missing:
        stop(f'missing: {missing}')
    free = shutil.disk_usage('.').free / 1e9
    if free < 60:
        stop(f'only {free:.0f} GB of disk free, 60 GB needed')
    if run([sys.executable, 'tests/test_lucid_v2.py'], 'tests.log'):
        stop('unit tests failed:\n' + tail('tests.log'))
    say('PASS unit tests')
    if len(glob.glob('Datasets/val_v2/gt/*')) < 10 or len(glob.glob('Datasets/ohaze_v2_test/gt/*')) < 5:
        if run([sys.executable, 'scripts/data/make_v2_sets.py'], 'setup.log'):
            stop('could not build the validation set:\n' + tail('setup.log'))

    prepare_metrics()
    usable = []
    for platform in PLATFORMS:
        choice = decide(platform)
        if choice is None:
            say(f'{platform} is not usable, moving on')
            continue
        usable.append(platform)
        for name, _ in RUNS:
            if name not in choice['runs']:
                say(f'SKIPPED {name}: its short run failed')
        ablation(platform, choice, RUNS)
        if platform == 'prism':  # the starting point, and PRISM's own adaptation to real haze
            evaluate('prism', f'{PRISM}/s1.pth', 'prism_s1')
            evaluate('prism', PUBLISHED, 'prism_published')
            compare_with_paper()
        break
    if not usable:
        stop('no generator passed its short runs')

    # Reference rows under the same evaluation. No training involved.
    prepare_references()
    evaluate('hazeflow', f'{HAZEFLOW}/published.pth', 'hazeflow_published')
    evaluate('corun', 'CORUN+.pth', 'corun_plus')
    say('main results complete, continuing with the two extra ablation runs')
    ablation(platform, choice, EXTRA_RUNS)
    say('extra ablation runs complete, repeating P1 and P4 with seed 1')
    ablation(platform, choice, SEED_RUNS)

    # Final set, scored with the paper's own protocol (scripts/eval/paper_eval.py).
    if platform == 'prism':
        prepare_fade()
        say('FINAL SET: 6 runs from the published PRISM, PRISM itself scored, then 2 repeats with seed 1')
        ablation(platform, choice, FINAL_RUNS[:2], final=True)
        paper_score('prism', PUBLISHED, 'prism_published')
        ablation(platform, choice, FINAL_RUNS[2:], final=True)
        efficiency()
        say('final set complete, repeating V2 and LUCID with seed 1')
        ablation(platform, choice, FINAL_SEED_RUNS, final=True)
        say('=== FINAL SET DONE. Results: results/paper_v2.csv (main), results/ablation_v2.csv (SOTS-Outdoor), '
            'results/aleatoric_check.csv, results/efficiency_v2.csv, images in results/paper_v2/ ===')
    if not glob.glob(f'{OUT}/evaluated_*'):
        stop('training is finished but nothing was evaluated; copy the test sets and start again')
    say('=== all done. Results: results/ablation_v2.csv ===')


if __name__ == '__main__':
    main()
