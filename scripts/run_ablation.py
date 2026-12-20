"""Run the LUCID v2 ablation end to end: setup, checks, timing, training, evaluation.

Started by scripts/start_ablation.sh. Safe to start again at any point: finished
runs are skipped and an interrupted run resumes from its last checkpoint.

Creating experiments/ablation_v2/PAUSE (scripts/pause_ablation.sh), or reaching
the --hours limit, saves at the current iteration and frees the GPU.
"""
import argparse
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
import tarfile
import time
import zipfile

import yaml

ROOT = osp.abspath(osp.join(osp.dirname(osp.abspath(__file__)), '..'))
os.chdir(ROOT)
OUT = 'experiments/ablation_v2'
PAUSE = osp.join(ROOT, OUT, 'PAUSE')
DEADLINE = None
WEIGHTS = 'pretrained_weights/hazeflow'
CKPT_ID = '1m8OVRi-3m7-u0bGWFS5W2ZpZM06XyLJd'
MAX_HOURS_PER_RUN = 20.0
LENGTHS = (10000, 5000)

# The ablation, in order. Each row adds one modification.
RUNS = [
    ('lucid_v1', {}),
    ('e1', {'use_airlight_est': True}),
    ('e1_e7', {'use_airlight_est': True, 'memory_bank_mode': 'region'}),
    ('e1_e7_e5', {'use_airlight_est': True, 'memory_bank_mode': 'region', 'use_aleatoric': True}),
]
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


def tail(log, n=15):
    with open(f'{OUT}/{log}', errors='replace') as f:
        return ''.join(f.readlines()[-n:])


def stop(msg):
    say(f'STOPPED: {msg}')
    sys.exit(1)


# ---------------------------------------------------------------- setup
def fetch_hazeflow():
    """Download, unpack and convert the official checkpoints. True if usable."""
    raw = f'{WEIGHTS}/raw'
    if osp.isfile(f'{WEIGHTS}/pretrained.pth'):
        return True
    os.makedirs(raw, exist_ok=True)
    if not any(not f.endswith('.part') for _, _, files in os.walk(raw) for f in files):
        say('downloading the HazeFlow checkpoints')
        if run([sys.executable, '-m', 'gdown', CKPT_ID, '-O', f'{raw}/'], 'setup.log', dict(ENV, HF_HUB_OFFLINE='False')):
            say('download failed:\n' + tail('setup.log', 5))
            return False
    for path in glob.glob(f'{raw}/*'):
        if osp.isfile(path) and tarfile.is_tarfile(path):
            os.makedirs(f'{raw}/unpacked', exist_ok=True)
            run(['tar', '-xf', path, '-C', f'{raw}/unpacked'], 'setup.log')
        elif path.endswith('.zip') and zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                z.extractall(f'{raw}/unpacked')
    code = run([sys.executable, 'scripts/data/convert_hazeflow_ckpt.py', '--src', raw, '--dst', WEIGHTS], 'setup.log')
    say('checkpoint conversion:\n' + tail('setup.log', 8))
    return code == 0


def raw_pretrained():
    hits = [p for p in glob.glob(f'{WEIGHTS}/raw/**/*', recursive=True)
            if osp.isfile(p) and 'pretrain' in osp.basename(p).lower() and p.endswith(('.pth', '.pt', '.ckpt'))]
    return hits[0] if hits else None


# ------------------------------------------------------------- training
def write_config(platform, name, flags, iters, **logger):
    with open(f'dehazing_options/train_lucid_v2_{platform}.yml') as f:
        opt = yaml.safe_load(f)
    opt['name'] = name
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


def decide():
    """Pick the platform and run length once, and remember the choice."""
    path = f'{OUT}/decision.json'
    if osp.exists(path):
        with open(path) as f:
            return json.load(f)
    for platform in ('hazeflow', 'corun'):
        if platform == 'hazeflow':
            if not fetch_hazeflow():
                say('no HazeFlow pre-Reflow checkpoint, moving to CORUN')
                continue
            raw = raw_pretrained()
            if raw is None or run([sys.executable, 'scripts/checks/check_hazeflow.py', '--raw', raw,
                                   '--converted', f'{WEIGHTS}/pretrained.pth'], 'check_hazeflow.log'):
                say('HazeFlow check failed, moving to CORUN:\n' + (tail('check_hazeflow.log') if raw else 'no raw file'))
                continue
            say('HazeFlow check:\n' + tail('check_hazeflow.log', 3))
        speed, good = preflight(platform)
        if speed is None:
            say(f'{platform}: the LUCID v1 short run failed')
            continue
        fits = [n for n in LENGTHS if n * speed / 3600 <= MAX_HOURS_PER_RUN]
        say(f'{platform}: {speed:.2f} s/iteration = {speed * 10000 / 3600:.1f} h per 10k')
        if not fits and platform == 'hazeflow':
            say('HazeFlow is too slow for the time available, moving to CORUN')
            continue
        choice = dict(platform=platform, iters=fits[0] if fits else LENGTHS[-1], speed=speed, runs=good)
        with open(path, 'w') as f:
            json.dump(choice, f, indent=2)
        return choice
    stop('neither generator passed its short run')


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
                           'Datasets/URHI', 'third_party/HazeFlow/models/hazeflow.py') if not osp.exists(p)]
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

    choice = decide()
    platform, iters = choice['platform'], choice['iters']
    hours = iters * choice['speed'] / 3600
    say(f'PLAN: {len(choice["runs"])} runs of {iters} iterations on {platform}, about {hours:.1f} h each')

    for name, flags in RUNS:
        if name not in choice['runs']:
            say(f'SKIPPED {name}: its short run failed')
            continue
        exp, log = f'v2_{platform}_{name}', f'train_{platform}_{name}.log'
        final = f'experiments/{exp}/models/net_g_latest.pth'
        config = write_config(platform, exp, flags, iters)
        for attempt in range(1, 6):
            if osp.isfile(final):
                break
            say(f'training {exp} (attempt {attempt})')
            if train(config, log):
                say(f'{exp} stopped early:\n' + tail(log))
                time.sleep(30)
        if not osp.isfile(final):
            say(f'FAILED {exp} after 5 attempts')
            continue
        say(f'finished {exp}: {summary(log)}')
        prune(exp)
        evaluate(platform, final, exp)

    for name, _ in RUNS:  # anything postponed above
        exp = f'v2_{platform}_{name}'
        evaluate(platform, f'experiments/{exp}/models/net_g_latest.pth', exp)

    # Reference rows under the same evaluation. No training involved.
    evaluate('hazeflow', f'{WEIGHTS}/pretrained.pth', 'hazeflow_pretrained')
    evaluate('hazeflow', f'{WEIGHTS}/published.pth', 'hazeflow_published')
    evaluate('corun', 'CORUN+.pth', 'corun_plus')
    if not glob.glob(f'{OUT}/evaluated_*'):
        stop('training is finished but nothing was evaluated; copy the test sets and start again')
    say('=== all done. Results: results/ablation_v2.csv ===')


if __name__ == '__main__':
    main()
