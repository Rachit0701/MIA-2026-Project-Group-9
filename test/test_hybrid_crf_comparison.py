import unittest

import numpy as np
import SimpleITK as sitk

from compare_hybrid_crf import (ARM_SUFFIXES, COMPARISONS, fill_holes, keep_largest_components,
                                merge_small_structures, paired_summary)


def _image(array):
    image = sitk.GetImageFromArray(np.asarray(array, dtype=np.uint8))
    image.SetSpacing((1.0, 1.0, 1.0))
    return image


class HybridMergeTests(unittest.TestCase):
    def test_grey_and_white_matter_are_kept_from_baseline(self):
        # baseline: WM/GM only; DenseCRF relabels everything to GM or background
        baseline = _image([[[1, 2, 1, 2]]])
        dense = _image([[[2, 2, 0, 2]]])
        merged = sitk.GetArrayFromImage(merge_small_structures(baseline, dense))
        np.testing.assert_array_equal(merged, [[[1, 2, 1, 2]]])

    def test_dense_crf_can_remove_stray_small_structure_voxels(self):
        # baseline calls a stray thalamus voxel (5); DenseCRF says grey matter there
        baseline = _image([[[5, 5, 2, 5]]])
        dense = _image([[[5, 5, 2, 2]]])
        merged = sitk.GetArrayFromImage(merge_small_structures(baseline, dense))
        np.testing.assert_array_equal(merged, [[[5, 5, 2, 2]]])

    def test_dense_crf_can_add_small_structure_voxels(self):
        baseline = _image([[[3, 2, 1, 0]]])
        dense = _image([[[3, 3, 4, 0]]])
        merged = sitk.GetArrayFromImage(merge_small_structures(baseline, dense))
        np.testing.assert_array_equal(merged, [[[3, 3, 4, 0]]])

    def test_image_information_is_copied_from_baseline(self):
        baseline = _image([[[1, 2]]])
        baseline.SetOrigin((1.0, 2.0, 3.0))
        dense = _image([[[1, 2]]])
        merged = merge_small_structures(baseline, dense)
        self.assertEqual(merged.GetOrigin(), (1.0, 2.0, 3.0))

    def test_size_mismatch_raises(self):
        with self.assertRaises(ValueError):
            merge_small_structures(_image([[[1, 2]]]), _image([[[1, 2, 3]]]))


class LargestComponentTests(unittest.TestCase):
    def test_keeps_two_largest_blobs_of_small_structures(self):
        # three separate thalamus blobs (sizes 3, 2, 1) and one grey-matter voxel
        baseline = _image([[[5, 5, 5, 0, 5, 5, 0, 5, 0, 2]]])
        result = sitk.GetArrayFromImage(keep_largest_components(baseline))
        np.testing.assert_array_equal(result, [[[5, 5, 5, 0, 5, 5, 0, 0, 0, 2]]])

    def test_other_labels_are_not_changed(self):
        baseline = _image([[[2, 0, 2, 0, 2, 0, 1]]])
        result = sitk.GetArrayFromImage(keep_largest_components(baseline))
        np.testing.assert_array_equal(result, [[[2, 0, 2, 0, 2, 0, 1]]])


class FillHolesTests(unittest.TestCase):
    def test_fills_enclosed_voxel_of_small_structure(self):
        array = np.full((3, 3, 3), 4, dtype=np.uint8)
        array[1, 1, 1] = 0
        padded = np.pad(array, 1)  # background around the structure
        result = sitk.GetArrayFromImage(fill_holes(_image(padded)))
        self.assertEqual(result[2, 2, 2], 4)

    def test_does_not_fill_white_matter(self):
        array = np.full((3, 3, 3), 1, dtype=np.uint8)
        array[1, 1, 1] = 0
        result = sitk.GetArrayFromImage(fill_holes(_image(np.pad(array, 1))))
        self.assertEqual(result[2, 2, 2], 0)


class ComparisonSetupTests(unittest.TestCase):
    def test_every_compared_arm_exists(self):
        for candidate, reference in COMPARISONS:
            self.assertIn(candidate, ARM_SUFFIXES)
            self.assertIn(reference, ARM_SUFFIXES)

    def test_dense_crf_effect_is_isolated_by_the_control_arm(self):
        self.assertIn(('hybrid + CC25 + 2 largest', 'baseline + CC25 + 2 largest'), COMPARISONS)


class PairedSummaryTests(unittest.TestCase):
    def test_counts_and_mean_difference(self):
        summary = paired_summary([1.0, 2.0, 3.0, 4.0], [1.5, 2.0, 2.0, 5.0])
        self.assertAlmostEqual(summary['mean_difference'], 0.125)
        self.assertEqual((summary['higher'], summary['lower'], summary['equal']), (2, 1, 1))

    def test_identical_values_give_no_p_value(self):
        summary = paired_summary([1.0, 2.0], [1.0, 2.0])
        self.assertTrue(np.isnan(summary['wilcoxon_p']))
        self.assertEqual(summary['equal'], 2)


if __name__ == '__main__':
    unittest.main()
