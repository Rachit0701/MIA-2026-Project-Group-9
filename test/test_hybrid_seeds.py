import csv
import os
import tempfile
import unittest

from run_hybrid_seeds import collect_runs, latest_run_dir, write_summary


def _write_run(folder, mean_difference):
    os.makedirs(folder)
    with open(os.path.join(folder, 'hybrid_vs_cc25.csv'), 'w', encoding='utf-8') as output:
        output.write('candidate;reference;label;metric;mean_difference\n')
        output.write('hybrid;cc25;Thalamus;HDRFDST;{}\n'.format(mean_difference))


class HybridSeedsTests(unittest.TestCase):
    def test_latest_run_dir_picks_newest_timestamp(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, '2026-12-04-15-00-00'))
            os.makedirs(os.path.join(root, '2026-12-04-16-00-00'))
            self.assertTrue(latest_run_dir(root).endswith('2026-12-04-16-00-00'))

    def test_collect_runs_adds_seed_column(self):
        with tempfile.TemporaryDirectory() as root:
            run_1 = os.path.join(root, 'seed-1', '2026-12-04-15-00-00')
            run_2 = os.path.join(root, 'seed-2', '2026-12-04-15-30-00')
            _write_run(run_1, -1.5)
            _write_run(run_2, -2.0)
            output = os.path.join(root, 'combined.csv')

            rows = collect_runs({1: run_1, 2: run_2}, output)

            self.assertEqual(len(rows), 2)
            with open(output, encoding='utf-8') as source:
                written = list(csv.DictReader(source, delimiter=';'))
            self.assertEqual([row['seed'] for row in written], ['1', '2'])
            self.assertEqual([row['mean_difference'] for row in written], ['-1.5', '-2.0'])


    def test_summary_has_mean_std_and_keeps_references_apart(self):
        def row(seed, reference, change):
            return {'seed': seed, 'candidate': 'hybrid', 'reference': reference, 'label': 'Thalamus',
                    'metric': 'HDRFDST', 'reference_mean': '10.0', 'candidate_mean': str(10.0 + change),
                    'mean_difference': str(change)}

        rows = [row(1, 'cc25', -1.0), row(2, 'cc25', -3.0), row(1, 'cc25-l2', 0.5)]
        with tempfile.TemporaryDirectory() as root:
            summary = write_summary(rows, os.path.join(root, 'summary.csv'))

        by_reference = {entry['reference']: entry for entry in summary}
        self.assertEqual(len(summary), 2)
        self.assertAlmostEqual(by_reference['cc25']['mean_change'], -2.0)
        self.assertAlmostEqual(by_reference['cc25']['std_change'], 2 ** 0.5)
        self.assertEqual(by_reference['cc25']['seeds_improved'], 2)
        self.assertEqual(by_reference['cc25-l2']['seeds'], 1)


if __name__ == '__main__':
    unittest.main()
