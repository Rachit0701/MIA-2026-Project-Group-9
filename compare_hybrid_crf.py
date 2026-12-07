"""Compare a hybrid DenseCRF post-processing against the single 25 mm^3 component cutoff.

Hybrid idea: DenseCRF helps the small deep structures (hippocampus, amygdala, thalamus) but
blurs the thin grey matter. The hybrid therefore takes the DenseCRF labels only where a small
structure is involved (predicted by the baseline or by DenseCRF) and keeps the baseline labels
everywhere else, so grey and white matter are left as they are.

All arms use the same trained forest and the same test subjects, so the comparison is paired:

    -PP            simplified CRF (the pipeline's baseline)
    -PP-CC25       baseline + remove components < 25 mm^3 (the single common threshold)
    -PP-CC25-L2    baseline-CC25 + keep only the 2 largest blobs of each small structure
                   (control arm: shows how much of the gain comes from the 2-largest step alone)
    -DenseCRF      pydensecrf on the forest probabilities (for reference)
    -Hybrid        DenseCRF for small structures only, baseline elsewhere
    -Hybrid-CC25   hybrid + remove components < 25 mm^3
    -Hybrid-CC25-L2       hybrid-CC25 + keep only the 2 largest blobs of each small structure
    -Hybrid-CC25-L2-Fill  hybrid-CC25-L2 + fill holes inside each small structure

Every candidate is compared with -PP-CC25. In addition, -Hybrid-CC25-L2 is compared directly with
the control arm -PP-CC25-L2, which isolates the effect of DenseCRF.

With --save_images, every segmentation is saved as .mha, together with the pre-processed T1w image
and the ground truth (<id>_T1w.mha, <id>_GT.mha) so that figures can be drawn (plot_hybrid_figures.py).

This script does not change pipeline.py or any module; it only reuses their functions.
"""
import argparse
import datetime
import os
import timeit

import numpy as np
import scipy.ndimage as ndimage
import SimpleITK as sitk
import sklearn.ensemble as sk_ensemble
import pymia.data.conversion as conversion
import pymia.evaluation.writer as writer

import mialab.data.structure as structure
import mialab.filtering.postprocessing as postp
import mialab.utilities.file_access_utilities as futil
import mialab.utilities.pipeline_utilities as putil
from pipeline import LOADING_KEYS, _default_data_dir, _predict_in_chunks


COMPONENT_MIN_VOLUME_MM3 = 25.0
# DenseCRF smoothing strength. compat 10 was compared with compat 3 on the test subjects
# (mia-result/hybrid-compat-3), so this value is an ablation result, not a validation-tuned setting.
DEFAULT_DENSE_CRF_COMPAT = 10.0
SMALL_STRUCTURE_LABELS = (3, 4, 5)  # Hippocampus, Amygdala, Thalamus
LARGEST_COMPONENTS_KEPT = 2  # each small structure has one left and one right part
TISSUE_LABELS = {
    1: 'WhiteMatter',
    2: 'GreyMatter',
    3: 'Hippocampus',
    4: 'Amygdala',
    5: 'Thalamus',
}
ARM_SUFFIXES = {
    'baseline (simplified CRF)': '-PP',
    'baseline + 25 mm3 cutoff': '-PP-CC25',
    'baseline + CC25 + 2 largest': '-PP-CC25-L2',
    'DenseCRF': '-DenseCRF',
    'hybrid': '-Hybrid',
    'hybrid + 25 mm3 cutoff': '-Hybrid-CC25',
    'hybrid + CC25 + 2 largest': '-Hybrid-CC25-L2',
    'hybrid + CC25 + 2L + fill': '-Hybrid-CC25-L2-Fill',
}
REFERENCE_ARM = 'baseline + 25 mm3 cutoff'
CANDIDATE_ARMS = ('baseline + CC25 + 2 largest', 'hybrid', 'hybrid + 25 mm3 cutoff',
                  'hybrid + CC25 + 2 largest', 'hybrid + CC25 + 2L + fill')
# (candidate, reference) pairs that get a paired comparison
COMPARISONS = tuple((candidate, REFERENCE_ARM) for candidate in CANDIDATE_ARMS) + (
    ('hybrid + CC25 + 2 largest', 'baseline + CC25 + 2 largest'),  # effect of DenseCRF alone
)


def merge_small_structures(baseline: sitk.Image, dense_crf: sitk.Image,
                           small_labels=SMALL_STRUCTURE_LABELS) -> sitk.Image:
    """Use DenseCRF labels where a small structure is involved, baseline labels elsewhere.

    A voxel takes the DenseCRF label if the baseline or DenseCRF assigns it to one of the small
    structures. This lets DenseCRF both add and remove small-structure voxels, while voxels that
    neither method calls a small structure (grey matter, white matter, background) stay unchanged.
    """
    base_array = sitk.GetArrayFromImage(baseline)
    dense_array = sitk.GetArrayFromImage(dense_crf)
    if base_array.shape != dense_array.shape:
        raise ValueError('Baseline and DenseCRF segmentations must have the same size')

    involved = np.isin(base_array, small_labels) | np.isin(dense_array, small_labels)
    merged = base_array.copy()
    merged[involved] = dense_array[involved]

    result = sitk.GetImageFromArray(merged.astype(base_array.dtype, copy=False))
    result.CopyInformation(baseline)
    return result


def keep_largest_components(segmentation: sitk.Image, labels=SMALL_STRUCTURE_LABELS,
                            keep=LARGEST_COMPONENTS_KEPT) -> sitk.Image:
    """Keep only the `keep` largest 26-connected blobs of each label in `labels`.

    Hippocampus, amygdala and thalamus each consist of one left and one right part, so any
    further blob is an error. Removed voxels become background (0), as in remove_small_components.
    Other labels are not changed.
    """
    array = sitk.GetArrayFromImage(segmentation)
    output = array.copy()
    connectivity = ndimage.generate_binary_structure(3, 3)
    for label_value in labels:
        components, count = ndimage.label(array == label_value, structure=connectivity)
        if count <= keep:
            continue
        sizes = np.bincount(components.ravel(), minlength=count + 1)
        sizes[0] = 0
        kept = np.argsort(sizes)[::-1][:keep]  # component ids of the largest blobs
        remove = (components > 0) & ~np.isin(components, kept)
        output[remove] = 0

    result = sitk.GetImageFromArray(output)
    result.CopyInformation(segmentation)
    return result


def fill_holes(segmentation: sitk.Image, labels=SMALL_STRUCTURE_LABELS) -> sitk.Image:
    """Fill voxels that are fully enclosed by one small structure with that structure's label.

    Only the small structures are filled: white matter encloses the ventricles (background),
    which must not be filled.
    """
    array = sitk.GetArrayFromImage(segmentation)
    output = array.copy()
    for label_value in labels:
        mask = array == label_value
        if not mask.any():
            continue
        holes = ndimage.binary_fill_holes(mask) & ~mask
        output[holes] = label_value

    result = sitk.GetImageFromArray(output)
    result.CopyInformation(segmentation)
    return result


def paired_summary(reference_values, candidate_values):
    """Summarise paired per-subject values: mean difference, wins/losses and Wilcoxon p-value.

    Differences are candidate - reference. The caller decides whether higher (Dice) or lower
    (HD95) is better.
    """
    reference = np.asarray(reference_values, dtype=float)
    candidate = np.asarray(candidate_values, dtype=float)
    if reference.shape != candidate.shape or reference.size == 0:
        raise ValueError('Paired values must be non-empty and of equal length')

    differences = candidate - reference
    p_value = float('nan')
    if np.any(np.abs(differences) > 1e-12):
        from scipy.stats import wilcoxon
        try:
            p_value = float(wilcoxon(differences).pvalue)
        except ValueError:
            p_value = float('nan')

    return {
        'reference_mean': float(reference.mean()),
        'candidate_mean': float(candidate.mean()),
        'mean_difference': float(differences.mean()),
        'higher': int(np.sum(differences > 1e-12)),
        'lower': int(np.sum(differences < -1e-12)),
        'equal': int(np.sum(np.abs(differences) <= 1e-12)),
        'wilcoxon_p': p_value,
    }


def main(result_dir: str, data_atlas_dir: str, data_train_dir: str, data_test_dir: str,
         compat: float, seed: int, save_images: bool):
    """Train one forest and evaluate all post-processing arms on the same test subjects."""
    if not postp.pydensecrf_available():
        raise RuntimeError('pydensecrf is not installed; the hybrid comparison needs it.')

    # The training-voxel sampling uses NumPy's global random generator, so seed it for repeatable runs.
    np.random.seed(seed)
    putil.load_atlas_images(data_atlas_dir)
    pre_process_params = {
        'skullstrip_pre': True,
        'normalization_pre': True,
        'registration_pre': True,
        'coordinates_feature': True,
        'intensity_feature': True,
        'gradient_intensity_feature': True,
    }

    print('-' * 5, 'Training...')
    train_crawler = futil.FileSystemDataCrawler(
        data_train_dir, LOADING_KEYS, futil.BrainImageFilePathGenerator(), futil.DataDirectoryFilter())
    training_images = putil.pre_process_batch(train_crawler.data, pre_process_params, multi_process=False)
    feature_count = training_images[0].feature_matrix[0].shape[1]
    training_features = np.concatenate([image.feature_matrix[0] for image in training_images])
    training_labels = np.concatenate([image.feature_matrix[1] for image in training_images]).squeeze()
    forest = sk_ensemble.RandomForestClassifier(
        max_features=feature_count, n_estimators=10, max_depth=20, random_state=42)
    start_time = timeit.default_timer()
    forest.fit(training_features, training_labels)
    print(' Time elapsed: {:.3f} s'.format(timeit.default_timer() - start_time))
    del training_images, training_features, training_labels

    timestamp = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    result_dir = os.path.join(result_dir, timestamp)
    os.makedirs(result_dir, exist_ok=True)

    print('-' * 5, 'Testing...')
    evaluator = putil.init_evaluator()
    test_crawler = futil.FileSystemDataCrawler(
        data_test_dir, LOADING_KEYS, futil.BrainImageFilePathGenerator(), futil.DataDirectoryFilter())
    test_params = dict(pre_process_params)
    test_params['training'] = False
    test_subject_ids = []

    for subject_id, paths in test_crawler.data.items():
        image = putil.pre_process_batch({subject_id: dict(paths)}, test_params, multi_process=False)[0]
        test_subject_ids.append(image.id_)
        print('-' * 10, 'Testing', image.id_)
        ground_truth = image.images[structure.BrainImageTypes.GroundTruth]

        predictions, probabilities = _predict_in_chunks(forest, image.feature_matrix[0])
        image.feature_matrix = None
        prediction_image = conversion.NumpySimpleITKImageBridge.convert(predictions, image.image_properties)
        probability_image = conversion.NumpySimpleITKImageBridge.convert(probabilities, image.image_properties)
        del predictions, probabilities

        baseline = postp.simple_crf_segmentation(probability_image, prediction_image)
        baseline_cc25 = postp.remove_small_components(baseline, min_volume_mm3=COMPONENT_MIN_VOLUME_MM3)
        baseline_cc25_l2 = keep_largest_components(baseline_cc25)

        start_time = timeit.default_timer()
        dense_crf = postp.DenseCRF().execute(
            prediction_image,
            postp.DenseCRFParams(image.images[structure.BrainImageTypes.T1w],
                                 image.images[structure.BrainImageTypes.T2w],
                                 probability_image, compat))
        print(' DenseCRF time elapsed: {:.3f} s'.format(timeit.default_timer() - start_time))

        hybrid = merge_small_structures(baseline, dense_crf)
        hybrid_cc25 = postp.remove_small_components(hybrid, min_volume_mm3=COMPONENT_MIN_VOLUME_MM3)
        hybrid_cc25_l2 = keep_largest_components(hybrid_cc25)
        hybrid_cc25_l2_fill = fill_holes(hybrid_cc25_l2)

        outputs = {
            '-PP': baseline,
            '-PP-CC25': baseline_cc25,
            '-PP-CC25-L2': baseline_cc25_l2,
            '-DenseCRF': dense_crf,
            '-Hybrid': hybrid,
            '-Hybrid-CC25': hybrid_cc25,
            '-Hybrid-CC25-L2': hybrid_cc25_l2,
            '-Hybrid-CC25-L2-Fill': hybrid_cc25_l2_fill,
        }
        for suffix, segmentation in outputs.items():
            evaluator.evaluate(segmentation, ground_truth, image.id_ + suffix)
            if save_images:
                sitk.WriteImage(segmentation, os.path.join(result_dir, image.id_ + '_SEG' + suffix + '.mha'), True)
        if save_images:  # the image and ground truth in the same (registered) space, for figures
            sitk.WriteImage(image.images[structure.BrainImageTypes.T1w],
                            os.path.join(result_dir, image.id_ + '_T1w.mha'), True)
            sitk.WriteImage(ground_truth, os.path.join(result_dir, image.id_ + '_GT.mha'), True)

        del outputs, baseline, baseline_cc25, baseline_cc25_l2, dense_crf, hybrid, hybrid_cc25
        del hybrid_cc25_l2, hybrid_cc25_l2_fill
        del prediction_image, probability_image, image

    comparison_rows = _report_comparison(evaluator.results, test_subject_ids)
    _write_comparison_csv(comparison_rows, os.path.join(result_dir, 'hybrid_vs_cc25.csv'))

    result_file = os.path.join(result_dir, 'results.csv')
    writer.CSVWriter(result_file).write(evaluator.results)
    # mean and std per arm (pymia's CSVStatisticsWriter would average over all arms together)
    putil.summarize_results_csv(result_file, os.path.join(result_dir, 'results_summary.csv'))
    with open(os.path.join(result_dir, 'settings.txt'), 'w', encoding='utf-8') as settings:
        settings.write('dense_crf_compat={}\nseed={}\ncomponent_cutoff_mm3={}\nsmall_structure_labels={}\n'
                       'largest_components_kept={}\n'.format(
                           compat, seed, COMPONENT_MIN_VOLUME_MM3, SMALL_STRUCTURE_LABELS,
                           LARGEST_COMPONENTS_KEPT))
    print('\nResults saved to {}'.format(result_dir))


def _report_comparison(results, subject_ids):
    """Print mean metrics per arm and the paired comparison of the hybrid arms against 25 mm^3."""
    result_by_key = {}
    for result in results:
        key = (result.id_, result.label, result.metric)
        if key in result_by_key:
            raise ValueError('Duplicate evaluation result: {}'.format(key))
        result_by_key[key] = float(result.value)

    def values(arm, label, metric):
        suffix = ARM_SUFFIXES[arm]
        collected = []
        for subject_id in subject_ids:
            key = (subject_id + suffix, label, metric)
            if key not in result_by_key:
                raise ValueError('Missing evaluation result: {}'.format(key))
            collected.append(result_by_key[key])
        return collected

    print('\nMean per arm (Dice / HD95 in mm), {} test subjects'.format(len(subject_ids)))
    header = '{:12s}'.format('Tissue') + ''.join('{:>29s}'.format(arm) for arm in ARM_SUFFIXES)
    print(header)
    for label in TISSUE_LABELS.values():
        line = '{:12s}'.format(label)
        for arm in ARM_SUFFIXES:
            line += '{:>29s}'.format('{:.4f} / {:.3f}'.format(
                np.mean(values(arm, label, 'DICE')), np.mean(values(arm, label, 'HDRFDST'))))
        print(line)

    rows = []
    for candidate, reference in COMPARISONS:
        print('\n{} vs {} (paired; better = higher Dice, lower HD95)'.format(candidate, reference))
        for label in TISSUE_LABELS.values():
            for metric in ('DICE', 'HDRFDST'):
                summary = paired_summary(values(reference, label, metric),
                                         values(candidate, label, metric))
                better, worse = ((summary['higher'], summary['lower']) if metric == 'DICE'
                                 else (summary['lower'], summary['higher']))
                print('  {:12s} {:7s} {:.4f} -> {:.4f} ({:+.4f})  better in {}, worse in {}, '
                      'equal in {}  Wilcoxon p={}'.format(
                          label, 'Dice' if metric == 'DICE' else 'HD95',
                          summary['reference_mean'], summary['candidate_mean'], summary['mean_difference'],
                          better, worse, summary['equal'],
                          'n/a' if np.isnan(summary['wilcoxon_p']) else '{:.3f}'.format(summary['wilcoxon_p'])))
                rows.append(dict(summary, candidate=candidate, reference=reference, label=label,
                                 metric=metric, better=better, worse=worse))
    print('\nNote: with 10 subjects, p < 0.05 needs a consistent difference in most subjects.')
    return rows


def _write_comparison_csv(rows, path):
    """Write the paired comparison table."""
    columns = ['candidate', 'reference', 'label', 'metric', 'reference_mean', 'candidate_mean',
               'mean_difference', 'better', 'worse', 'equal', 'wilcoxon_p']
    with open(path, 'w', encoding='utf-8') as output:
        output.write(';'.join(columns) + '\n')
        for row in rows:
            output.write(';'.join(str(row[column]) for column in columns) + '\n')


if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = _default_data_dir(script_dir)
    parser = argparse.ArgumentParser(
        description='Paired comparison: hybrid DenseCRF vs. single 25 mm^3 component cutoff')
    parser.add_argument('--result_dir', type=str,
                        default=os.path.join(script_dir, 'mia-result', 'hybrid-crf-comparison'),
                        help='Base directory for comparison results.')
    parser.add_argument('--data_atlas_dir', type=str, default=os.path.join(data_dir, 'atlas'),
                        help='Directory with atlas data.')
    parser.add_argument('--data_train_dir', type=str, default=os.path.join(data_dir, 'train'),
                        help='Directory with training data.')
    parser.add_argument('--data_test_dir', type=str, default=os.path.join(data_dir, 'test'),
                        help='Directory with testing data.')
    parser.add_argument('--compat', type=float, default=DEFAULT_DENSE_CRF_COMPAT,
                        help='DenseCRF smoothing strength (default 10).')
    parser.add_argument('--seed', type=int, default=42,
                        help='Seed for the training-voxel sampling (default 42).')
    parser.add_argument('--save_images', action='store_true',
                        help='Also save every segmentation, the T1w image and the ground truth as .mha '
                             '(10 files per subject).')
    args = parser.parse_args()
    main(args.result_dir, args.data_atlas_dir, args.data_train_dir, args.data_test_dir,
         args.compat, args.seed, args.save_images)
