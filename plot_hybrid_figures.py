"""Draw presentation figures for the hybrid DenseCRF post-processing.

Three kinds of figure are written to <result_dir>/figures/:

    slices_<subject>.png         one slice through the thalamus: ground truth, baseline, plain DenseCRF and
                                 the final method (hybrid + CC25 + 2 largest), full slice and zoomed in
    errors_<tissue>_<subject>.png  zoomed error map for one tissue (default Amygdala): correct,
                                 false-positive and false-negative voxels for the baseline and the final method
    boxplots.png                 Dice and HD95 per tissue across the test subjects for the ablation arms
                                 (per-subject values averaged over all seeds in result_dir)

The slice figures need the .mha files written by compare_hybrid_crf.py / run_hybrid_seeds.py with
--save_images (segmentations plus <id>_T1w.mha and <id>_GT.mha). The box plots only need results.csv.

Example:
    python plot_hybrid_figures.py --result_dir mia-result/hybrid-final
"""
import argparse
import csv
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import SimpleITK as sitk  # noqa: E402

from run_hybrid_seeds import all_seed_run_dirs  # noqa: E402

TISSUES = {1: 'WhiteMatter', 2: 'GreyMatter', 3: 'Hippocampus', 4: 'Amygdala', 5: 'Thalamus'}
SMALL_LABELS = (3, 4, 5)

# Overlay colours per tissue (white matter is left uncoloured: it is the bright tissue on T1w).
OVERLAY_COLORS = {2: '#6a4ce2', 3: '#008a17', 4: '#ec4647', 5: '#f2a600'}
ERROR_COLORS = {'correct': '#008a17', 'false positive': '#ec4647', 'false negative': '#257de0'}

# Segmentations shown in the slice figure: (title, file suffix)
SLICE_ARMS = [
    ('Ground truth', None),
    ('Baseline (simplified CRF)', '-PP'),
    ('Plain DenseCRF', '-DenseCRF'),
    ('Final: hybrid + CC25 + 2 largest', '-Hybrid-CC25-L2'),
]
ERROR_ARMS = [('Baseline + CC25', '-PP-CC25'), ('Final: hybrid + CC25 + 2 largest', '-Hybrid-CC25-L2')]

# Ablation arms in the box plots, in order. Baseline in neutral grey, the others in fixed palette order.
BOX_ARMS = [
    ('baseline', '-PP', '#8c8c8c'),
    ('+ CC25', '-PP-CC25', '#257de0'),
    ('+ CC25 + 2 largest', '-PP-CC25-L2', '#f47230'),
    ('hybrid + CC25', '-Hybrid-CC25', '#00b894'),
    ('hybrid + CC25 + 2 largest', '-Hybrid-CC25-L2', '#f2a600'),
]
TEXT = '#333333'
GRID = '#e5e5e5'


# ----------------------------------------------------------------------------- loading
def find_image_dir(result_dir: str) -> str:
    """Newest run folder below result_dir that contains saved T1w images."""
    candidates = sorted({os.path.dirname(path) for path in
                         glob.glob(os.path.join(result_dir, '**', '*_T1w.mha'), recursive=True)})
    if not candidates:
        raise FileNotFoundError('No *_T1w.mha found below {}. Run with --save_images first.'.format(result_dir))
    return candidates[-1]


def load(image_dir: str, subject: str, name: str) -> np.ndarray:
    return sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(image_dir, '{}_{}.mha'.format(subject, name))))


def pixel_aspect(image_dir: str, subject: str) -> float:
    """Height/width of one pixel in an axial slice (array rows are y, columns are x)."""
    spacing = sitk.ReadImage(os.path.join(image_dir, subject + '_T1w.mha')).GetSpacing()
    return spacing[1] / spacing[0]


# ----------------------------------------------------------------------------- drawing helpers
def _t1_window(t1_slice):
    brain = t1_slice[t1_slice != 0]
    if brain.size == 0:
        return float(t1_slice.min()), float(t1_slice.max())
    return tuple(np.percentile(brain, [1, 99]))


def _overlay(axis, labels, aspect, alpha=0.55):
    for label, color in OVERLAY_COLORS.items():
        mask = np.ma.masked_where(labels != label, labels)
        axis.imshow(mask, cmap=ListedColormap([color]), alpha=alpha, interpolation='nearest',
                    origin='lower', aspect=aspect)


def _crop_box(mask, pad=8):
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return None
    return (max(rows.min() - pad, 0), min(rows.max() + pad + 1, mask.shape[0]),
            max(cols.min() - pad, 0), min(cols.max() + pad + 1, mask.shape[1]))


def _clean(axis):
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


# ----------------------------------------------------------------------------- figures
def slice_figure(image_dir: str, subject: str, output_path: str, slice_index=None):
    t1 = load(image_dir, subject, 'T1w')
    gt = load(image_dir, subject, 'GT')
    segmentations = [gt if suffix is None else load(image_dir, subject, 'SEG' + suffix)
                     for _, suffix in SLICE_ARMS]
    if slice_index is None:  # axial slice with the most thalamus voxels in the ground truth
        slice_index = int(np.argmax((gt == 5).sum(axis=(1, 2))))
    aspect = pixel_aspect(image_dir, subject)
    t1_slice = t1[slice_index]
    low, high = _t1_window(t1_slice)
    box = _crop_box(np.isin(gt[slice_index], SMALL_LABELS), pad=10)  # zoom on the true deep structures

    figure, axes = plt.subplots(2, len(SLICE_ARMS), figsize=(4 * len(SLICE_ARMS), 8.6))
    for column, ((title, _), labels) in enumerate(zip(SLICE_ARMS, segmentations)):
        for row in range(2):
            axis = axes[row, column]
            image, label_slice = t1_slice, labels[slice_index]
            if row == 1 and box is not None:
                r0, r1, c0, c1 = box
                image, label_slice = image[r0:r1, c0:c1], label_slice[r0:r1, c0:c1]
            axis.imshow(image, cmap='gray', vmin=low, vmax=high, origin='lower', aspect=aspect)
            _overlay(axis, label_slice, aspect)
            _clean(axis)
        axes[0, column].set_title(title, fontsize=11, color=TEXT)
    axes[1, 0].set_ylabel('zoom: deep structures', fontsize=10, color=TEXT)

    handles = [Patch(facecolor=color, label=TISSUES[label]) for label, color in OVERLAY_COLORS.items()]
    figure.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, fontsize=10)
    figure.suptitle('Subject {}, axial slice {}'.format(subject, slice_index), fontsize=13, color=TEXT)
    figure.tight_layout(rect=(0, 0.05, 1, 0.96))
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def error_figure(image_dir: str, subject: str, tissue: str, output_path: str, slice_index=None):
    label = {name: value for value, name in TISSUES.items()}[tissue]
    t1 = load(image_dir, subject, 'T1w')
    gt = load(image_dir, subject, 'GT') == label
    if slice_index is None:  # axial slice with the most voxels of this tissue in the ground truth
        slice_index = int(np.argmax(gt.sum(axis=(1, 2))))
    aspect = pixel_aspect(image_dir, subject)
    t1_slice = t1[slice_index]
    low, high = _t1_window(t1_slice)

    predictions = [load(image_dir, subject, 'SEG' + suffix) == label for _, suffix in ERROR_ARMS]
    # zoom on the true structure; errors far away from it are counted in the Dice but not drawn
    box = _crop_box(gt[slice_index], pad=12) or (0, t1_slice.shape[0], 0, t1_slice.shape[1])
    r0, r1, c0, c1 = box

    panel_width = 5.0
    panel_height = panel_width * (r1 - r0) * aspect / max(c1 - c0, 1)  # follow the crop's shape
    figure, axes = plt.subplots(1, len(ERROR_ARMS), figsize=(panel_width * len(ERROR_ARMS), panel_height + 1.9))
    for axis, (title, _), prediction in zip(np.atleast_1d(axes), ERROR_ARMS, predictions):
        truth, predicted = gt[slice_index][r0:r1, c0:c1], prediction[slice_index][r0:r1, c0:c1]
        error = np.zeros(truth.shape, dtype=np.uint8)
        error[truth & predicted] = 1
        error[~truth & predicted] = 2
        error[truth & ~predicted] = 3
        dice = 2 * np.sum(gt & prediction) / max(np.sum(gt) + np.sum(prediction), 1)
        axis.imshow(t1_slice[r0:r1, c0:c1], cmap='gray', vmin=low, vmax=high, origin='lower', aspect=aspect)
        for value, color in zip((1, 2, 3), ERROR_COLORS.values()):
            mask = np.ma.masked_where(error != value, error)
            axis.imshow(mask, cmap=ListedColormap([color]), alpha=0.7, interpolation='nearest',
                        origin='lower', aspect=aspect)
        axis.set_title('{}\n3D Dice {:.3f}'.format(title, dice), fontsize=11, color=TEXT)
        _clean(axis)

    handles = [Patch(facecolor=color, label=name) for name, color in ERROR_COLORS.items()]
    figure.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, fontsize=10)
    figure.suptitle('{} errors, subject {}, axial slice {}'.format(tissue, subject, slice_index),
                    fontsize=13, color=TEXT)
    figure.tight_layout(rect=(0, 0.45 / (panel_height + 1.9), 1, 1 - 0.45 / (panel_height + 1.9)))
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def read_results(result_dir: str):
    """Per-subject Dice/HD95 for each arm, averaged over all seed runs in result_dir.

    Returns {(suffix, tissue, metric): [values per subject]} and the number of seeds used.
    """
    run_dirs = all_seed_run_dirs(result_dir)
    if not run_dirs:  # a single compare_hybrid_crf.py run folder (or folder of timestamped runs)
        files = sorted(glob.glob(os.path.join(result_dir, '**', 'results.csv'), recursive=True))
        run_dirs = {0: os.path.dirname(files[-1])} if files else {}
    if not run_dirs:
        raise FileNotFoundError('No results.csv found below {}'.format(result_dir))

    per_subject = {}  # (subject, suffix, tissue, metric) -> list over seeds
    suffixes = sorted((suffix for _, suffix, _ in BOX_ARMS), key=len, reverse=True)
    for run_dir in run_dirs.values():
        with open(os.path.join(run_dir, 'results.csv'), encoding='utf-8') as source:
            for row in csv.DictReader(source, delimiter=';'):
                result_id = row['SUBJECT']
                suffix = next((s for s in suffixes if result_id.endswith(s)), None)
                if suffix is None:
                    continue
                subject = result_id[:-len(suffix)]
                for metric in ('DICE', 'HDRFDST'):
                    per_subject.setdefault((subject, suffix, row['LABEL'], metric), []).append(float(row[metric]))

    values = {}
    for (subject, suffix, tissue, metric), seed_values in sorted(per_subject.items()):
        values.setdefault((suffix, tissue, metric), []).append(float(np.mean(seed_values)))
    return values, len(run_dirs)


def boxplot_figure(result_dir: str, output_path: str):
    values, seed_count = read_results(result_dir)
    arms = [arm for arm in BOX_ARMS if (arm[1], 'Thalamus', 'DICE') in values]
    tissues = list(TISSUES.values())
    figure, axes = plt.subplots(2, len(tissues), figsize=(3.4 * len(tissues), 7.6))
    for column, tissue in enumerate(tissues):
        for row, (metric, metric_name) in enumerate((('DICE', 'Dice (higher is better)'),
                                                     ('HDRFDST', 'HD95 in mm (lower is better)'))):
            axis = axes[row, column]
            data = [values[(suffix, tissue, metric)] for _, suffix, _ in arms]
            boxes = axis.boxplot(data, widths=0.6, patch_artist=True, showfliers=True,
                                 medianprops={'color': TEXT, 'linewidth': 1.5},
                                 whiskerprops={'color': '#777777', 'linewidth': 1},
                                 capprops={'color': '#777777', 'linewidth': 1},
                                 flierprops={'marker': 'o', 'markersize': 4, 'markerfacecolor': 'none',
                                             'markeredgecolor': '#777777'})
            for patch, (_, _, color) in zip(boxes['boxes'], arms):
                patch.set_facecolor(color)
                patch.set_alpha(0.85)
                patch.set_edgecolor('white')
            means = [np.mean(d) for d in data]
            axis.scatter(range(1, len(arms) + 1), means, marker='D', s=22, color='white',
                         edgecolors=TEXT, linewidths=1, zorder=3)
            axis.set_xticks([])
            axis.grid(axis='y', color=GRID, linewidth=0.8)
            axis.set_axisbelow(True)
            for side in ('top', 'right'):
                axis.spines[side].set_visible(False)
            axis.tick_params(colors=TEXT, labelsize=9)
            if row == 0:
                axis.set_title(tissue, fontsize=12, color=TEXT)
            if column == 0:
                axis.set_ylabel(metric_name, fontsize=10, color=TEXT)

    handles = [Patch(facecolor=color, label=name) for name, _, color in arms]
    handles.append(plt.Line2D([0], [0], marker='D', linestyle='none', markerfacecolor='white',
                              markeredgecolor=TEXT, label='mean'))
    figure.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, fontsize=10)
    figure.suptitle('Post-processing ablation, {} test subjects (per-subject mean over {} seed{})'.format(
        len(next(iter(values.values()))), seed_count, '' if seed_count == 1 else 's'),
        fontsize=13, color=TEXT)
    figure.tight_layout(rect=(0, 0.06, 1, 0.95))
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def main(result_dir, image_dir, subject, error_tissue, slice_index, output_dir):
    output_dir = output_dir or os.path.join(result_dir, 'figures')
    os.makedirs(output_dir, exist_ok=True)

    path = os.path.join(output_dir, 'boxplots.png')
    boxplot_figure(result_dir, path)
    print('Saved', path)

    try:
        image_dir = image_dir or find_image_dir(result_dir)
    except FileNotFoundError as error:
        print('Slice figures skipped:', error)
        return
    subjects = sorted(os.path.basename(p)[:-len('_T1w.mha')] for p in glob.glob(os.path.join(image_dir, '*_T1w.mha')))
    for subject_id in ([subject] if subject else subjects[:1]):
        path = os.path.join(output_dir, 'slices_{}.png'.format(subject_id))
        slice_figure(image_dir, subject_id, path, slice_index)
        print('Saved', path)
        path = os.path.join(output_dir, 'errors_{}_{}.png'.format(error_tissue, subject_id))
        error_figure(image_dir, subject_id, error_tissue, path)
        print('Saved', path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Figures for the hybrid DenseCRF post-processing')
    parser.add_argument('--result_dir', type=str, required=True,
                        help='Folder of run_hybrid_seeds.py (with seed-* folders) or of one compare run.')
    parser.add_argument('--image_dir', type=str, default=None,
                        help='Run folder with the saved .mha files (default: newest one found in result_dir).')
    parser.add_argument('--subject', type=str, default=None, help='Test subject id (default: the first one).')
    parser.add_argument('--error_tissue', type=str, default='Amygdala', choices=list(TISSUES.values()),
                        help='Tissue for the error map (default Amygdala).')
    parser.add_argument('--slice', type=int, default=None,
                        help='Axial slice for the slice figure (default: largest thalamus area).')
    parser.add_argument('--output_dir', type=str, default=None, help='Default: <result_dir>/figures')
    args = parser.parse_args()
    main(args.result_dir, args.image_dir, args.subject, args.error_tissue, args.slice, args.output_dir)
