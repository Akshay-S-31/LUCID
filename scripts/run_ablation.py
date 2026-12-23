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
FADE_OK = False
PLATFORMS = ('prism', 'corun')  # the first usable one is used
# Official checkpoints, from the README of each repository.
PRISM = 'pretrained_weights/prism'
PRISM_IDS = {'s1': '1YU09dIpD6AWsI6r8uRn8Tdi_HZeQm6ya', 's2': '1s_233VtaVAK6spduHL1uDDdapYlauWQd'}
HAZEFLOW = 'pretrained_weights/hazeflow'
HAZEFLOW_ID = '1m8OVRi-3m7-u0bGWFS5W2ZpZM06XyLJd'
MAX_HOURS_PER_RUN = 20.0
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
# The final set: the same recipe as the LUCID paper (start from the published,
# already real-haze-adapted model, here PRISM's S2), with every part ablated.
# Most important first, so a shortened session still has the main comparison.
V2 = {'use_airlight_est': True, 'memory_bank_mode': 'region', 'use_aleatoric': True}
S2_RUNS = [
    ('s2_v2', dict(V2, _start='s2')),                                          # LUCID v2
    ('s2_lucid', {'_start': 's2'}),                                            # LUCID, no additions
    ('s2_no_e5', {'_start': 's2', 'use_airlight_est': True, 'memory_bank_mode': 'region'}),  # v2 without aleatoric
    ('s2_no_e1', {'_start': 's2', 'memory_bank_mode': 'region', 'use_aleatoric': True}),     # v2 without airlight
    ('s2_no_e7', {'_start': 's2', 'use_airlight_est': True, 'use_aleatoric': True}),         # v2 without label pool
    ('s2_e1', {'_start': 's2', 'use_airlight_est': True}),                     # LUCID + airlight only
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
    if '_start' in flags:  # starting weights other than the config's S1
        opt['path']['pretrain_network_g'] = f'./{PRISM}/{flags.pop("_start")}.pth'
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
    """Install PyFADE (pip package fade-python) without touching the installed numpy."""
    check = [sys.executable, '-c', 'import numpy, pyfade; pyfade.fade(numpy.zeros((64, 64, 3), "uint8") + 128)']
    if run(check, 'setup.log') == 0:
        return True
    import numpy
    run([sys.executable, '-m', 'pip', 'install', 'fade-python', f'numpy=={numpy.__version__}'], 'setup.log', ONLINE)
    if run(check, 'setup.log'):
        say('FADE is not available, its scores will be missing:\n' + tail('setup.log', 8))
        return False
    return True


def score_fade(kind, weights, name):
    """FADE on RTTS. Never stops the runner."""
    done = f'{OUT}/fade_{name}'
    if osp.exists(done) or not osp.isfile(weights) or not FADE_OK:
        return
    code = run([sys.executable, 'scripts/eval/fade_v2.py', '--kind', kind, '--weights', weights, '--run', name],
               f'fade_{name}.log')
    say(f'FADE {name}: ' + (tail(f'fade_{name}.log', 1).strip() if code == 0 else 'FAILED\n' + tail(f'fade_{name}.log', 5)))
    if code == 0:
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


def ablation(platform, choice, runs, fade=False):
    """Train and evaluate `runs` on one generator."""
    iters = choice['iters']
    hours = iters * choice['speed'] / 3600
    tested = [name for name, _ in RUNS]
    runs = [(name, flags) for name, flags in runs if name not in tested or name in choice['runs']]
    say(f'PLAN: {len(runs)} runs of {iters} iterations on {platform}, about {hours:.1f} h each')
    for name, flags in runs:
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
        if not osp.exists(f'{OUT}/finished_{exp}'):
            say(f'finished {exp}: {summary(log)}')
            prune(exp)
            open(f'{OUT}/finished_{exp}', 'w').close()
        evaluate(platform, final, exp)
        if fade:
            score_fade(platform, final, exp)


def main():
    global DEADLINE, FADE_OK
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
            evaluate('prism', f'{PRISM}/s2.pth', 'prism_published')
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

    # Final set. FADE is checked first on two models whose FADE is published
    # (CORUN+ 0.824 in its paper / 0.809 in LUCID's own scoring, PRISM 0.470).
    if platform == 'prism':
        FADE_OK = prepare_fade()
        score_fade('corun', 'CORUN+.pth', 'corun_plus')
        score_fade('prism', f'{PRISM}/s2.pth', 'prism_published')
        say('FINAL SET: 6 runs from the published PRISM (S2), each trained, scored and FADE-scored')
        ablation(platform, choice, S2_RUNS, fade=True)
        say('final set complete, adding FADE for the earlier models')
        score_fade('prism', f'{PRISM}/s1.pth', 'prism_s1')
        score_fade('hazeflow', f'{HAZEFLOW}/published.pth', 'hazeflow_published')
        for name, _ in RUNS + EXTRA_RUNS + SEED_RUNS:
            score_fade('prism', f'experiments/v2_prism_{name}/models/net_g_latest.pth', f'v2_prism_{name}')
    if not glob.glob(f'{OUT}/evaluated_*'):
        stop('training is finished but nothing was evaluated; copy the test sets and start again')
    say('=== all done. Results: results/ablation_v2.csv ===')


if __name__ == '__main__':
    main()
