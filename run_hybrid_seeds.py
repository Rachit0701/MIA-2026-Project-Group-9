"""Run the hybrid DenseCRF comparison for several seeds and collect the results in one CSV.

Each seed is a full run of compare_hybrid_crf.py (about 15 minutes) and keeps its own folder:

    mia-result/hybrid-crf-seeds/seed-1/<timestamp>/   results.csv, results_summary.csv, hybrid_vs_cc25.csv
    mia-result/hybrid-crf-seeds/seed-2/<timestamp>/   ...

At the end, every seed folder found in the result directory (also seeds from earlier runs) is
combined, and two files are written:

    mia-result/hybrid-crf-seeds/hybrid_vs_cc25_all_seeds.csv   every seed, row by row
    mia-result/hybrid-crf-seeds/hybrid_seed_summary.csv        mean ± std over seeds, one row per
                                                               comparison / tissue / metric

So `--seeds 3` adds seed 3 to seeds 1 and 2 that already exist, and `--summary_only` rebuilds the
two files without running anything.

Use a new --result_dir whenever the arms of compare_hybrid_crf.py change, so that all seeds in one
folder contain the same comparisons. With --save_images, images are saved for the first seed only.

The seed changes which training voxels are sampled; the forest itself keeps random_state=42.
This script does not change any existing file; it only calls compare_hybrid_crf.main.
"""
import argparse
import csv
import glob
import os
import statistics

import compare_hybrid_crf as hybrid
from pipeline import _default_data_dir


DEFAULT_SEEDS = (1, 2)
COMBINED_FILE = 'hybrid_vs_cc25_all_seeds.csv'
SUMMARY_FILE = 'hybrid_seed_summary.csv'
TISSUE_ORDER = ('WhiteMatter', 'GreyMatter', 'Hippocampus', 'Amygdala', 'Thalamus')


def latest_run_dir(seed_dir: str) -> str:
    """Return the newest timestamped run folder inside a seed folder."""
    run_dirs = sorted(path for path in glob.glob(os.path.join(seed_dir, '*')) if os.path.isdir(path))
    if not run_dirs:
        raise FileNotFoundError('No run folder found in {}'.format(seed_dir))
    return run_dirs[-1]


def all_seed_run_dirs(result_dir: str) -> dict:
    """Find every seed-<n> folder in result_dir and return seed -> its newest run folder."""
    run_dirs = {}
    for seed_dir in glob.glob(os.path.join(result_dir, 'seed-*')):
        try:
            seed = int(os.path.basename(seed_dir).split('-', 1)[1])
            run_dir = latest_run_dir(seed_dir)
        except (ValueError, FileNotFoundError):
            continue
        if os.path.isfile(os.path.join(run_dir, 'hybrid_vs_cc25.csv')):
            run_dirs[seed] = run_dir
    return dict(sorted(run_dirs.items()))


def _improved(metric: str, change: float) -> bool:
    """Dice: higher is better; HD95: lower is better."""
    return change > 1e-12 if metric == 'DICE' else change < -1e-12


def _worsened(metric: str, change: float) -> bool:
    return change < -1e-12 if metric == 'DICE' else change > 1e-12


def _group_rows(rows):
    """Group combined rows by (candidate, reference, label, metric), keeping the row order."""
    grouped = {}
    for row in rows:
        key = (row['candidate'], row.get('reference', ''), row['label'], row['metric'])
        grouped.setdefault(key, []).append(row)
    return grouped


def write_summary(rows, output_path: str):
    """Average every comparison over the seeds, print it as a table and save it.

    One row per candidate / reference / tissue / metric, with the mean and the standard deviation
    (over seeds, ddof=1) of the change, and in how many seeds the candidate was better.
    """
    grouped = _group_rows(rows)

    def sort_key(key):
        candidate, reference, label, metric = key
        position = TISSUE_ORDER.index(label) if label in TISSUE_ORDER else len(TISSUE_ORDER)
        return reference, candidate, position, metric

    summary = []
    for candidate, reference, label, metric in sorted(grouped, key=sort_key):
        seed_rows = grouped[(candidate, reference, label, metric)]
        changes = [float(r['mean_difference']) for r in seed_rows]
        summary.append({
            'candidate': candidate,
            'reference': reference,
            'label': label,
            'metric': 'Dice' if metric == 'DICE' else 'HD95',
            'reference_mean': statistics.mean(float(r['reference_mean']) for r in seed_rows),
            'candidate_mean': statistics.mean(float(r['candidate_mean']) for r in seed_rows),
            'mean_change': statistics.mean(changes),
            'std_change': statistics.stdev(changes) if len(changes) > 1 else float('nan'),
            'seeds_improved': sum(_improved(metric, c) for c in changes),
            'seeds': len(seed_rows),
        })

    with open(output_path, 'w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(summary[0]), delimiter=';')
        writer.writeheader()
        writer.writerows(summary)

    current_pair = None
    for s in summary:
        pair = (s['candidate'], s['reference'])
        if pair != current_pair:
            current_pair = pair
            print('\nMean over seeds: {} vs {}'.format(*pair))
            print('  {:12s} {:6s} {:>10s} {:>10s} {:>20s} {:>9s}'.format(
                'tissue', 'metric', 'reference', 'candidate', 'change (mean ± std)', 'improved'))
        std = 'n/a' if s['std_change'] != s['std_change'] else '{:.4f}'.format(s['std_change'])
        print('  {:12s} {:6s} {:10.4f} {:10.4f} {:>20s} {:>6d}/{:<2d}'.format(
            s['label'], s['metric'], s['reference_mean'], s['candidate_mean'],
            '{:+.4f} ± {}'.format(s['mean_change'], std), s['seeds_improved'], s['seeds']))
    return summary


def collect_runs(run_dirs: dict, output_path: str):
    """Combine each run's hybrid_vs_cc25.csv into one CSV with a seed column.

    run_dirs maps seed -> run folder. Returns the combined rows.
    """
    rows, columns = [], None
    for seed, run_dir in run_dirs.items():
        with open(os.path.join(run_dir, 'hybrid_vs_cc25.csv'), encoding='utf-8') as source:
            reader = csv.DictReader(source, delimiter=';')
            if columns is None:
                columns = ['seed'] + reader.fieldnames + ['run_dir']
            for row in reader:
                row['seed'] = seed
                row['run_dir'] = run_dir
                rows.append(row)

    with open(output_path, 'w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=columns, delimiter=';')
        writer.writeheader()
        writer.writerows(rows)
    return rows


def print_consistency(rows):
    """For each comparison, show the mean change per seed and whether it went the same way every time."""
    current_pair = None
    for (candidate, reference, label, metric), seed_rows in _group_rows(rows).items():
        if (candidate, reference) != current_pair:
            current_pair = (candidate, reference)
            print('\nConsistency across seeds: {} vs {}'.format(candidate, reference))
        changes = [float(row['mean_difference']) for row in seed_rows]
        verdict = ('better in every seed' if all(_improved(metric, c) for c in changes)
                   else 'worse in every seed' if all(_worsened(metric, c) for c in changes)
                   else 'mixed / no change')
        print('  {:12s} {:5s} {}  -> {}'.format(
            label, 'Dice' if metric == 'DICE' else 'HD95',
            '  '.join('seed {}: {:+.4f}'.format(row['seed'], change)
                      for row, change in zip(seed_rows, changes)),
            verdict))


def main(seeds, result_dir, data_atlas_dir, data_train_dir, data_test_dir, compat, save_images,
         summary_only=False):
    if not summary_only:
        for index, seed in enumerate(seeds):
            print('\n' + '=' * 25, 'Seed {}'.format(seed), '=' * 25)
            seed_dir = os.path.join(result_dir, 'seed-{}'.format(seed))
            # images are the same kind of output for every seed, so save them once (first seed only)
            hybrid.main(seed_dir, data_atlas_dir, data_train_dir, data_test_dir, compat, seed,
                        save_images and index == 0)

    run_dirs = all_seed_run_dirs(result_dir)  # every seed in the folder, not only the ones just run
    if not run_dirs:
        print('No seed results found in {}'.format(result_dir))
        return

    combined_path = os.path.join(result_dir, COMBINED_FILE)
    rows = collect_runs(run_dirs, combined_path)
    print_consistency(rows)
    summary_path = os.path.join(result_dir, SUMMARY_FILE)
    write_summary(rows, summary_path)
    print('\nAll seeds (row by row) saved to {}'.format(combined_path))
    print('Mean over seeds saved to {}'.format(summary_path))
    for seed, run_dir in run_dirs.items():
        print('Seed {} results: {}'.format(seed, run_dir))


if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = _default_data_dir(script_dir)
    parser = argparse.ArgumentParser(description='Run the hybrid DenseCRF comparison for several seeds')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(DEFAULT_SEEDS),
                        help='Seeds to run (default: 1 2).')
    parser.add_argument('--result_dir', type=str,
                        default=os.path.join(script_dir, 'mia-result', 'hybrid-crf-seeds'),
                        help='Base directory for the seed runs.')
    parser.add_argument('--data_atlas_dir', type=str, default=os.path.join(data_dir, 'atlas'))
    parser.add_argument('--data_train_dir', type=str, default=os.path.join(data_dir, 'train'))
    parser.add_argument('--data_test_dir', type=str, default=os.path.join(data_dir, 'test'))
    parser.add_argument('--compat', type=float, default=hybrid.DEFAULT_DENSE_CRF_COMPAT,
                        help='DenseCRF smoothing strength (default 10, same as before).')
    parser.add_argument('--save_images', action='store_true',
                        help='Also save the segmentations, T1w and ground truth as .mha (first seed only).')
    parser.add_argument('--summary_only', action='store_true',
                        help='Do not run anything; only combine the seed folders that already exist.')
    args = parser.parse_args()
    main(args.seeds, args.result_dir, args.data_atlas_dir, args.data_train_dir, args.data_test_dir,
         args.compat, args.save_images, args.summary_only)
