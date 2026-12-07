"""Rebuild results_summary.csv as a per-arm summary for existing result folders.

Older runs wrote results_summary.csv with pymia's CSVStatisticsWriter, which averages over every
row of results.csv, i.e. over all post-processing arms together. This script rewrites those files
with one row per arm and tissue (see mialab.utilities.pipeline_utilities.summarize_results_csv).

Only summaries in the old mixed format (header LABEL;METRIC;STATISTIC;VALUE) are rewritten;
summaries in another format, e.g. the per-model files of compare_forest_depths.py, are left alone.

Example:
    python summarize_results.py              # every results.csv below mia-result
    python summarize_results.py mia-result/2026-12-05-15-31-35
"""
import argparse
import glob
import os

import mialab.utilities.pipeline_utilities as putil

MIXED_HEADER = 'LABEL;METRIC;STATISTIC;VALUE'


def is_mixed_summary(path: str) -> bool:
    if not os.path.isfile(path):
        return True  # no summary yet: write one
    with open(path, encoding='utf-8') as source:
        return source.readline().strip() == MIXED_HEADER


def main(folders):
    rewritten, skipped = 0, 0
    for folder in folders:
        for results_csv in sorted(glob.glob(os.path.join(folder, '**', 'results.csv'), recursive=True)):
            summary_csv = os.path.join(os.path.dirname(results_csv), 'results_summary.csv')
            if not is_mixed_summary(summary_csv):
                skipped += 1
                continue
            putil.summarize_results_csv(results_csv, summary_csv)
            rewritten += 1
            print('rewritten:', summary_csv)
    print('{} summaries rewritten, {} left unchanged'.format(rewritten, skipped))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Rebuild results_summary.csv per arm')
    parser.add_argument('folders', nargs='*',
                        default=[os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mia-result')],
                        help='Folders to search for results.csv (default: mia-result).')
    main(parser.parse_args().folders)
