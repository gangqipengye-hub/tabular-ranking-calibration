"""Build or verify the allow-listed row-output companion. No network calls."""
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo
import argparse
import hashlib
import json
import os
import tempfile

HERE = Path(__file__).resolve().parents[1]
DEFAULT_RAW = HERE / 'original_npz'
DEFAULT_LIST = HERE / 'evidence/drive_checksums.json'
PREFIX = 'original_npz/'
DOC = 'ROW_OUTPUTS.md'
INDEX = 'SHA256SUMS.txt'
TOTAL = 1_581_112_996
PIN = '20d3d433af40fe929b9c96a0bf57968ad1ce334d3bf9696bd385788a858e7391'
MODELS = ('XGBoost', 'LightGBM', 'CatBoost', 'TabularMLP', 'TabularResNet',
          'PLRResNet', 'GPR-Net', 'OOF-XGBoost-Ens')


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def allow_list():
    paths = set()
    for task in ('airlines', 'higgs'):
        paths.add(task + '/rows.npz')
        for seed in (42, 102, 202):
            base = f'{task}/{seed}/'
            paths.update(base + m + '.npz' for m in MODELS)
            paths.update(base + f'folds/fold{i}.npz' for i in range(5))
    return paths


def validate(records):
    require(set(records) == allow_list() and len(records) == 80, 'Unexpected paths')
    require(sum(n for n, h in records.values()) == TOTAL, 'Unexpected total size')
    canonical = ''.join(f'{n} {h} {name}\n' for name, (n, h) in sorted(records.items()))
    require(hashlib.sha256(canonical.encode('utf8')).hexdigest() == PIN,
            'Record names, sizes or SHA-256 digests differ from the audited inventory')


def load_inventory(path):
    seq = json.loads(path.read_bytes())
    require(len(seq) == 80, 'Original inventory must contain exactly 80 records')
    records = {name: (n, h) for name, n, h, flag in seq if flag is False}
    validate(records)
    return records


def documentation(records):
    prose = """# Row-level outputs for Airlines and HIGGS

[Replication release v1.2.0](https://github.com/gangqipengye-hub/tabular-ranking-calibration/releases/tag/v1.2.0) accompanies *When Log Loss and Calibration Error Disagree on Tabular Classifiers*. The 80 archived outputs come from six combinations of task and training seed. The row-level payloads are unchanged from v1.0.0 and v1.1.0. Use tools/cross_grid.py in the companion analysis release to replay the five binning grids, including the 20-bin example. This version updates the documentation and the manifest for the guide. Keep the release checksums outside the analysis directory. Extract only the original_npz/ subtree from this ZIP into the analysis directory if needed, so neither internal checksum manifest replaces the other.

## How the files fit together

The archive contains 80 original NumPy NPZ files with a combined payload of 1,581,112,996 bytes, this guide and `SHA256SUMS.txt`. The computational methods and summary results are maintained in the separate reproducibility package. This archive contains no training code, model checkpoints, original feature tables, regenerated bootstrap scores or resampling weights.

Use the same row order for all predictors and all seeds of a task. All array positions are zero-based. Read the arrays with `numpy.load(path, allow_pickle=False)`. Each task has three training seeds, 42, 102 and 202.

- Two `rows.npz` files hold `id_train`, `id_stop`, `id_cal`, `id_test` and the corresponding binary labels `y_train`, `y_stop`, `y_cal`, `y_test`. The four partitions contain 9,000,000 or 10,000,000 training rows, 250,000 stopping rows, 250,000 calibration rows and 500,000 test rows per task.
- Forty-eight predictor files contain `z_stop`, `z_cal` and `z_test` logits and test probabilities `p_raw`, `p_temperature` and `p_isotonic`. Each task and seed has seven ranked classifiers plus `OOF-XGBoost-Ens`, the five-fold prior used as a separate control.
- Thirty fold files contain the held-out training margins `hold` and their offsets `hold_idx` into the corresponding training partition, with `stop`, `cal` and `test` margins for the three outer partitions. To map a held-out case back to its source position, use `id_train[hold_idx]`. The prior uses out-of-fold margins for training cases and the mean of the five margins for each outer case.

## Sources, transformations and terms

**Airlines.** [OpenML 42728, Airlines_DepDelay_10M, version 1](https://www.openml.org/d/42728) cites the US Bureau of Transportation Statistics as the original source. Its [OpenML record](https://www.openml.org/api/v1/json/data/42728) lists CC0. The study used the [Parquet release](https://data.openml.org/datasets/0004/42728/dataset_42728.pq), with SHA-256 `cecbd882816be5936646a75b59416b57240e3be0addc3cc8255449632390d6d2`. We thresholded the recorded DepDelay field at 15 without converting its units. The [BTS field dictionary](https://transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ) describes minutes and the OpenML description mentions seconds. The executable rule is DepDelay >= 15. The experiment kept original Parquet row positions, made stratified partitions, encoded flight attributes and produced model outputs.

**HIGGS.** D. Whiteson deposited [HIGGS at the UCI Machine Learning Repository in 2014](https://doi.org/10.24432/C5V312). The original study was by P. Baldi, P. Sadowski and D. Whiteson. The [UCI dataset record](https://archive.ics.uci.edu/dataset/280/higgs) identifies [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) as the source license. Preserve attribution, the license link and a description of changes when sharing covered material. This study used [the jxie/higgs Parquet release](https://huggingface.co/datasets/jxie/higgs/tree/d53733cf80e5059f189f38c1b542d581377629a0). It kept the binary labels and the supplied test partition, divided the ordered training rows into training, stopping and calibration subsets, and recorded row positions, logits, fold margins and probabilities. Row positions follow the ordered training shards followed by the dedicated test shard. The companion analysis records the resolved filenames and hashes in `higgs_resolution.json`.

The source terms above apply to their respective materials. They do not assign a blanket license to the mirror, the study code or the derived outputs. Respect the applicable source terms and retain attribution when redistributing covered material.

## Verification, replay and training

1. Verify the archive with `python -B tools/package_rows.py --verify row_outputs.zip` using the companion packaging script. It checks the exact path list, byte counts and hashes against a pinned inventory and reads each member to the end. Alternatively, after extraction into an empty directory, run `sha256sum -c SHA256SUMS.txt` from its root. The text manifest covers the 80 payloads and this guide. It cannot cover itself.
2. For a replay of the saved fits, use `original_npz/` as the input root, with `airlines/` and `higgs/` directly below it. Follow the separate reproducibility guide and write derived files to a fresh workspace. For the joint sensitivity calculations, use the same test multiplicities across all three seeds of each task. Calibration refits use separately sampled calibration rows and the stored logits. The labels of the test cases are reserved for evaluation.
3. For fresh training, prepare a separate working copy with the command `python -B tools/prepare_training.py ../fresh-training`. This installs the corrected HIGGS filename mapping in that copy. Use the documented software versions and a fresh output directory. Record a new inventory. The original replay checks expect the exact files listed here. A new fit can produce different bytes even with the same seeds. Keep both inventories separate.

## Payload inventory

The SHA-256 values below cover the original NPZ bytes. Paths are relative to the archive root. The canonical inventory digest is `""" + PIN + """`.

| Relative path | Bytes | SHA-256 |
|---|---:|---|
"""
    rows = ''.join('| ' + chr(96) + PREFIX + name + chr(96) + ' | ' + str(n)
                   + ' | ' + chr(96) + h + chr(96) + ' |\n'
                   for name, (n, h) in sorted(records.items()))
    return (prose + rows).encode('utf8')


def manifest(records, doc):
    entries = {PREFIX + name: h for name, (n, h) in records.items()}
    entries[DOC] = hashlib.sha256(doc).hexdigest()
    return ''.join(f'{h}  {name}\n' for name, h in sorted(entries.items())).encode('utf8')


def transfer(reader, writer=None):
    digest, count = hashlib.sha256(), 0
    while True:
        b = reader.read(2 * 1024 * 1024)
        if not b:
            return (count, digest.hexdigest())
        count += len(b)
        digest.update(b)
        if writer is not None:
            writer.write(b)


def zip_entry(path):
    item = ZipInfo(path, date_time=(2026, 12, 20, 0, 0, 0))
    item.create_system = 3
    item.external_attr = 0o100600 << 16
    item.compress_type = ZIP_STORED
    return item


def verify(path, expected=None):
    records = {}
    with ZipFile(path, 'r') as archive:
        names = archive.namelist()
        payloads = {PREFIX + p for p in allow_list()}
        require(len(names) == 82 and set(names) == payloads | {DOC, INDEX},
                'Missing, duplicate or unexpected archive members')
        require(sum(archive.getinfo(n).file_size for n in payloads) == TOTAL, 'Unexpected payload size')
        for name in sorted(payloads):
            with archive.open(name, 'r') as member:
                records[name[len(PREFIX):]] = transfer(member)
        validate(records)
        if expected is not None:
            require(records == expected, 'Original inventory mismatch')
        doc = documentation(records)
        require(archive.read(DOC) == doc, 'Guide mismatch')
        require(archive.read(INDEX) == manifest(records, doc), 'Manifest mismatch')
    print('VERIFIED: 80 NPZ files, 1,581,112,996 original bytes, 80 hashes, guide and manifest.')
    return doc


def build(raw, inventory):
    target = HERE / 'row_outputs.zip'
    companion = HERE / DOC
    if target.exists() or companion.exists():
        raise FileExistsError('Preserving the existing package and guide. Use --verify.')
    records = load_inventory(inventory)
    doc = documentation(records)
    root = raw.resolve(strict=True)
    with tempfile.NamedTemporaryFile(dir=HERE, suffix='.partial', delete=False) as f:
        partial = Path(f.name)
    try:
        with ZipFile(partial, 'w', compression=ZIP_STORED) as archive:
            for i, (name, expected) in enumerate(sorted(records.items()), 1):
                src = root / name
                require(src.resolve(strict=True) == src and src.is_file(), name)
                require(src.stat().st_size == expected[0], name)
                with src.open('rb') as reader, archive.open(zip_entry(PREFIX + name), 'w') as writer:
                    require(transfer(reader, writer) == expected, name)
                if i % 20 == 0:
                    print(f'Copied and checked {i}/80 original payloads.', flush=True)
            archive.writestr(zip_entry(DOC), doc)
            archive.writestr(zip_entry(INDEX), manifest(records, doc))
        require(verify(partial, records) == doc, 'Verification failure')
        # Create the final name exclusively on the same filesystem, without a second copy.
        os.link(partial, target)
        with companion.open('xb') as f:
            f.write(doc)
        require(companion.read_bytes() == doc, 'Sidecar mismatch')
    finally:
        partial.unlink(missing_ok=True)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--build', action='store_true', help='Create, then verify the archive beside the script directory.')
    action.add_argument('--verify', type=Path, metavar='ZIP', help='Verify the original archive without the source files.')
    parser.add_argument('--raw', type=Path, default=DEFAULT_RAW)
    parser.add_argument('--inventory', type=Path, default=DEFAULT_LIST)
    args = parser.parse_args()
    if args.build:
        path = build(args.raw, args.inventory)
    else:
        path = args.verify
        verify(path)
    with path.open('rb') as f:
        n, digest = transfer(f)
    print(f'{path.name}  {n:,} bytes  SHA-256 {digest}')
