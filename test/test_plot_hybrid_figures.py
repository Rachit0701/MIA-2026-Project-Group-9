import os
import tempfile
import unittest

import numpy as np
import SimpleITK as sitk

import plot_hybrid_figures as figures


def _write(array, path):
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((1.0, 1.0, 1.0))
    sitk.WriteImage(image, path)


class FigureTests(unittest.TestCase):
    def test_all_figures_are_written(self):
        with tempfile.TemporaryDirectory() as root:
            run_dir = os.path.join(root, 'seed-1', '2026-12-07-00-00-00')
            os.makedirs(run_dir)
            labels = np.zeros((8, 30, 30), dtype=np.uint8)
            labels[:, 5:25, 5:25] = 1
            labels[:, 5:7, 5:25] = 2
            labels[3:5, 10:14, 8:12] = 3
            labels[3:5, 16:19, 8:12] = 4
            labels[2:6, 12:18, 15:22] = 5
            _write(np.where(labels > 0, 100.0, 0.0).astype(np.float32), os.path.join(run_dir, 's1_T1w.mha'))
            _write(labels, os.path.join(run_dir, 's1_GT.mha'))
            for _, suffix in figures.SLICE_ARMS[1:] + figures.ERROR_ARMS:
                _write(labels, os.path.join(run_dir, 's1_SEG{}.mha'.format(suffix)))
            with open(os.path.join(run_dir, 'results.csv'), 'w', encoding='utf-8') as output:
                output.write('SUBJECT;LABEL;DICE;HDRFDST\n')
                for _, suffix, _ in figures.BOX_ARMS:
                    for tissue in figures.TISSUES.values():
                        output.write('s1{};{};0.8;2.0\n'.format(suffix, tissue))
            open(os.path.join(run_dir, 'hybrid_vs_cc25.csv'), 'w').close()

            out_dir = os.path.join(root, 'figures')
            figures.main(root, None, None, 'Amygdala', None, out_dir)

            for name in ('boxplots.png', 'slices_s1.png', 'errors_Amygdala_s1.png'):
                self.assertTrue(os.path.isfile(os.path.join(out_dir, name)), name)


if __name__ == '__main__':
    unittest.main()
