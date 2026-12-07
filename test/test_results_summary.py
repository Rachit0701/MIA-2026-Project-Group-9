import os
import tempfile
import unittest

import mialab.utilities.pipeline_utilities as putil
import summarize_results


def _write(path, text):
    with open(path, 'w', encoding='utf-8') as output:
        output.write(text)


class ResultsSummaryTests(unittest.TestCase):
    def test_summary_is_per_arm(self):
        with tempfile.TemporaryDirectory() as root:
            results = os.path.join(root, 'results.csv')
            _write(results, 'SUBJECT;LABEL;DICE;HDRFDST\n'
                            '100;Thalamus;0.70;10.0\n'
                            '200;Thalamus;0.80;12.0\n'
                            '100-PP-CC25;Thalamus;0.90;4.0\n'
                            '200-PP-CC25;Thalamus;0.90;6.0\n')
            summary = putil.summarize_results_csv(results, os.path.join(root, 'summary.csv'))

            by_arm = {row['ARM']: row for row in summary}
            self.assertEqual(set(by_arm), {'raw', '-PP-CC25'})
            self.assertAlmostEqual(by_arm['raw']['DICE_MEAN'], 0.75)
            self.assertAlmostEqual(by_arm['-PP-CC25']['HDRFDST_MEAN'], 5.0)
            self.assertAlmostEqual(by_arm['-PP-CC25']['HDRFDST_STD'], 1.0)
            self.assertEqual(by_arm['raw']['N'], 2)
            self.assertTrue(os.path.isfile(os.path.join(root, 'summary.csv')))

    def test_old_results_without_hd95_are_supported(self):
        with tempfile.TemporaryDirectory() as root:
            results = os.path.join(root, 'results.csv')
            _write(results, 'SUBJECT;LABEL;DICE\n100;Amygdala;0.5\n')
            summary = putil.summarize_results_csv(results)
            self.assertEqual(list(summary[0]), ['ARM', 'LABEL', 'N', 'DICE_MEAN', 'DICE_STD'])

    def test_only_mixed_summaries_are_rewritten(self):
        with tempfile.TemporaryDirectory() as root:
            for name, header in (('mixed', summarize_results.MIXED_HEADER), ('model', 'MODEL;LABEL;DICE_MEAN')):
                os.makedirs(os.path.join(root, name))
                _write(os.path.join(root, name, 'results.csv'), 'SUBJECT;LABEL;DICE\n100-PP;Amygdala;0.5\n')
                _write(os.path.join(root, name, 'results_summary.csv'), header + '\n')

            summarize_results.main([root])

            with open(os.path.join(root, 'mixed', 'results_summary.csv'), encoding='utf-8') as source:
                self.assertTrue(source.readline().startswith('ARM;LABEL;N'))
            with open(os.path.join(root, 'model', 'results_summary.csv'), encoding='utf-8') as source:
                self.assertTrue(source.readline().startswith('MODEL'))


if __name__ == '__main__':
    unittest.main()
