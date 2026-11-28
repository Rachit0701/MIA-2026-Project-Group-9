import unittest

from compare_forest_depths import _depth_gate


class ForestDepthComparisonTests(unittest.TestCase):
    def test_gate_requires_target_dice_improvement_and_all_tissue_guardrail(self):
        baseline = {
            'WhiteMatter': 0.82,
            'GreyMatter': 0.72,
            'Hippocampus': 0.55,
            'Amygdala': 0.52,
            'Thalamus': 0.76,
        }
        candidate = {
            'WhiteMatter': 0.819,
            'GreyMatter': 0.72,
            'Hippocampus': 0.552,
            'Amygdala': 0.521,
            'Thalamus': 0.76,
        }

        passed, target_delta = _depth_gate(baseline, candidate)

        self.assertTrue(passed)
        self.assertAlmostEqual(target_delta, 0.0015)

    def test_gate_fails_when_any_tissue_exceeds_dice_guardrail(self):
        baseline = {
            'WhiteMatter': 0.82,
            'GreyMatter': 0.72,
            'Hippocampus': 0.55,
            'Amygdala': 0.52,
            'Thalamus': 0.76,
        }
        candidate = {
            'WhiteMatter': 0.814,
            'GreyMatter': 0.72,
            'Hippocampus': 0.56,
            'Amygdala': 0.53,
            'Thalamus': 0.76,
        }

        passed, _ = _depth_gate(baseline, candidate)

        self.assertFalse(passed)


if __name__ == '__main__':
    unittest.main()
