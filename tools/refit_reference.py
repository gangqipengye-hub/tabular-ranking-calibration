"""CPU reference checks for the joint test and calibration sensitivity analyses.

Compare selected zero-based draws with the archived scipy/sklearn implementation.
The output list has one record per draw, task, training seed and model. Each
values vector contains log loss then 15-bin equal-width ECE for the following
five outputs, in order: raw, fixed temperature, fixed isotonic, refit temperature,
refit isotonic. The final value is the fitted temperature in the refit draw.

From the revision root, after generating weights:
python -B tools/refit_reference.py [path_to_Binary_V1]
Pass --scoring FILE to specify the archived scoring.py. Original prediction files
are necessary. The script does not import the accelerated implementation.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
            'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
ARCHIVED_SCORING_HASH = '59be9ed86f5371475d7f7a7b2c627ba4cfa0bf4a3db7b8e2b9fff29508e8f7e8'
EDGES = np.linspace(0., 1., 16)[1:-1]


def load_scorer(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVED_SCORING_HASH:
        raise ValueError('Unexpected scoring.py. Use the original binary-v1 version.')
    spec = importlib.util.spec_from_file_location('archived_scoring', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score_test(y, p, counts):
    """Reweight outcome losses and signed bin errors using test multiplicities."""
    safe = np.clip(p, 1e-15, 1 - 1e-15)
    loss = -np.where(y == 1, np.log(safe), np.log1p(-safe))
    bins = np.searchsorted(EDGES, p, side='right')
    err = np.bincount(bins, weights=counts * (p - y), minlength=15)
    return [float(np.sum(counts * loss) / len(y)), float(np.sum(abs(err)) / len(y))]


def multiplicities(task, split, n, seed):
    path = ROOT / 'qa' / 'weights' / f'{task}_{split}.npy'
    w = np.load(path, mmap_mode='r', allow_pickle=False)
    assert w.shape == (1000, n) and w.dtype == np.uint8
    b0 = np.bincount(np.random.default_rng(seed).integers(0, n, n), minlength=n)
    np.testing.assert_array_equal(w[0], b0)
    result = {b: w[b].astype(np.int64) for b in (0, 499, 999)}
    assert all(int(x.sum()) == n for x in result.values())
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('raw', nargs='?', type=Path, default=ROOT.parents[1] /
                    'A100_20261219/session_041948/CPU_REPORT/BINARY_V1')
    ap.add_argument('--scoring', type=Path)
    args = ap.parse_args()
    scorer = load_scorer(args.scoring or (args.raw / 'source/scoring.py'))
    start = time.perf_counter()
    rows = []
    for task_index, task in enumerate(('airlines', 'higgs')):
        wcal = multiplicities(task, 'cal', 250000, 26021 + task_index)
        wtest = multiplicities(task, 'test', 500000, 26011 + task_index)
        with np.load(args.raw / task / 'rows.npz', allow_pickle=False) as z:
            yc = z['y_cal'].astype(np.float64)
            yt = z['y_test'].astype(np.float64)
        assert yc.shape == (250000,) and yt.shape == (500000,)
        for seed in (42, 102, 202):
            for model in scorer.PRIMARY:
                path = args.raw / task / str(seed) / (model + '.npz')
                with np.load(path, allow_pickle=False) as z:
                    zc = z['z_cal'].astype(np.float64)
                    zt = z['z_test'].astype(np.float64)
                    saved = [z['p_' + mode].astype(np.float64) for mode in scorer.MODES]
                np.testing.assert_allclose(expit(zt), saved[0], atol=1e-12, rtol=0)
                draws = [0, 499, 999] if seed == 102 and model == 'GPR-Net' else [0]
                for b in draws:
                    # Materialize repeated calibration rows. Test weights are
                    # applied only to the scores, never to map fitting.
                    pred, info = scorer.score(np.repeat(yc, wcal[b]), np.repeat(zc, wcal[b]), yt, zt)
                    probabilities = saved + [pred['temperature'], pred['isotonic']]
                    values = [v for p in probabilities for v in score_test(yt, p, wtest[b])]
                    values.append(float(info['temperature']))
                    assert len(values) == 11 and np.isfinite(values).all()
                    rows.append(dict(dataset=task, seed=seed, model=model, draw=b, values=values))
                    print(len(rows), task, seed, model, b, f'{time.perf_counter()-start:.2f} s', flush=True)
    assert len(rows) == 46
    target = ROOT / 'results' / 'refit_reference.json'
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print('Passed 46 reference evaluations.', flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
