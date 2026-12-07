"""A medical image analysis pipeline.

The pipeline is used for brain tissue segmentation using a decision forest classifier.
"""
import argparse
import datetime
import json
import os
import sys
import timeit
import warnings

import SimpleITK as sitk
import sklearn.ensemble as sk_ensemble
import numpy as np
import pymia.data.conversion as conversion
import pymia.evaluation.metric as pymia_metric
import pymia.evaluation.writer as writer

try:
    import mialab.data.structure as structure
    import mialab.filtering.postprocessing as postp
    import mialab.utilities.file_access_utilities as futil
    import mialab.utilities.pipeline_utilities as putil
except ImportError:
    # Append the MIALab root directory to Python path
    sys.path.insert(0, os.path.join(os.path.dirname(sys.argv[0]), '..'))
    import mialab.data.structure as structure
    import mialab.filtering.postprocessing as postp
    import mialab.utilities.file_access_utilities as futil
    import mialab.utilities.pipeline_utilities as putil

LOADING_KEYS = [structure.BrainImageTypes.T1w,
                structure.BrainImageTypes.T2w,
                structure.BrainImageTypes.GroundTruth,
                structure.BrainImageTypes.BrainMask,
                structure.BrainImageTypes.RegistrationTransform]  # the list of data we will load

PREDICTION_CHUNK_SIZE = 250_000
TRAINING_SAMPLE_SEED = 42  # seed for the random training-voxel sampling
COMPONENT_MIN_VOLUME_MM3 = 25.0
COMPONENT_CANDIDATE_VOLUMES_MM3 = (0.0, 10.0, 25.0, 50.0)
DENSE_CRF_COMPAT_CANDIDATES = (3.0, 5.0, 10.0)  # DenseCRF smoothing strengths tried on the validation split
DENSE_CRF_DEFAULT_COMPAT = 10.0
TISSUE_LABELS = {
    1: 'WhiteMatter',
    2: 'GreyMatter',
    3: 'Hippocampus',
    4: 'Amygdala',
    5: 'Thalamus',
}


def main(result_dir: str, data_atlas_dir: str, data_train_dir: str, data_test_dir: str):
    """Brain tissue segmentation using decision forests.

    The main routine executes the medical image analysis pipeline:

        - Image loading
        - Registration
        - Pre-processing
        - Feature extraction
        - Decision forest classifier model building
        - Segmentation using the decision forest classifier model on unseen images
        - Post-processing of the segmentation
        - Evaluation of the segmentation
    """

    # The training-voxel sampling (np.random.shuffle in mialab/filtering/feature_extraction.py) uses
    # NumPy's global random generator. Seed it so that repeated runs give identical results.
    np.random.seed(TRAINING_SAMPLE_SEED)

    # load atlas images
    putil.load_atlas_images(data_atlas_dir)

    print('-' * 5, 'Training...')

    # crawl the training image directories
    crawler = futil.FileSystemDataCrawler(data_train_dir,
                                          LOADING_KEYS,
                                          futil.BrainImageFilePathGenerator(),
                                          futil.DataDirectoryFilter())
    pre_process_params = {'skullstrip_pre': True,
                          'normalization_pre': True,
                          'registration_pre': True,
                          'coordinates_feature': True,
                          'intensity_feature': True,
                          'gradient_intensity_feature': True}

    (tissue_cutoffs, validation_subject_ids, validation_baseline, validation_selected,
     dense_crf_compat, dense_crf_validation) = \
        _select_tissue_component_cutoffs(crawler.data, pre_process_params)

    # load images for training and pre-process
    images = putil.pre_process_batch(crawler.data, pre_process_params, multi_process=False)

    # generate feature matrix and label vector
    data_train = np.concatenate([img.feature_matrix[0] for img in images])
    labels_train = np.concatenate([img.feature_matrix[1] for img in images]).squeeze()

    warnings.warn('Random forest parameters not properly set.')
    forest = sk_ensemble.RandomForestClassifier(max_features=images[0].feature_matrix[0].shape[1],
                                                n_estimators=10,
                                                max_depth=20, random_state=42) #changed + rando state

    start_time = timeit.default_timer()
    forest.fit(data_train, labels_train)
    print(' Time elapsed:', timeit.default_timer() - start_time, 's')
    del images, data_train, labels_train

    # create a result directory with timestamp
    t = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    result_dir = os.path.join(result_dir, t)
    os.makedirs(result_dir, exist_ok=True)

    print('-' * 5, 'Testing...')

    # initialize evaluator
    evaluator = putil.init_evaluator()

    # crawl the training image directories
    crawler = futil.FileSystemDataCrawler(data_test_dir,
                                          LOADING_KEYS,
                                          futil.BrainImageFilePathGenerator(),
                                          futil.DataDirectoryFilter())

    # Pre-process and evaluate one subject at a time to limit peak memory.
    pre_process_params['training'] = False
    test_subject_ids = []
    dense_crf_available = putil.pydensecrf_available()
    if not dense_crf_available:
        print('DenseCRF comparison unavailable: pydensecrf is not installed.')

    for subject_id, paths in crawler.data.items():
        img = putil.pre_process_batch({subject_id: paths}, pre_process_params, multi_process=False)[0]
        test_subject_ids.append(img.id_)
        print('-' * 10, 'Testing', img.id_)

        start_time = timeit.default_timer()
        predictions, probabilities = _predict_in_chunks(forest, img.feature_matrix[0])
        print(' Time elapsed:', timeit.default_timer() - start_time, 's')
        img.feature_matrix = None

        # convert prediction and probabilities back to SimpleITK images
        image_prediction = conversion.NumpySimpleITKImageBridge.convert(predictions, img.image_properties)
        image_probabilities = conversion.NumpySimpleITKImageBridge.convert(probabilities, img.image_properties)
        del predictions, probabilities

        # evaluate segmentation without post-processing
        evaluator.evaluate(image_prediction, img.images[structure.BrainImageTypes.GroundTruth], img.id_)
        sitk.WriteImage(image_prediction, os.path.join(result_dir, img.id_ + '_SEG.mha'), True)

        baseline = putil.post_process_batch(
            [img], [image_prediction], [image_probabilities],
            {'simple_crf_post': True}, multi_process=False)[0]
        evaluator.evaluate(baseline, img.images[structure.BrainImageTypes.GroundTruth], img.id_ + '-PP')
        sitk.WriteImage(baseline, os.path.join(result_dir, img.id_ + '_SEG-PP.mha'), True)

        component_result = putil.post_process_batch(
            [img], [baseline], [image_probabilities],
            {'small_components_post': True,
             'component_min_volume_mm3': COMPONENT_MIN_VOLUME_MM3},
            multi_process=False)[0]
        component_id = img.id_ + '-PP-components-25mm3'
        evaluator.evaluate(component_result, img.images[structure.BrainImageTypes.GroundTruth], component_id)
        sitk.WriteImage(
            component_result,
            os.path.join(result_dir, img.id_ + '_SEG-PP-components-25mm3.mha'), True)

        tissue_component_result = postp.remove_small_components_by_label(baseline, tissue_cutoffs)
        tissue_component_id = img.id_ + '-PP-components-tissue-specific'
        evaluator.evaluate(
            tissue_component_result,
            img.images[structure.BrainImageTypes.GroundTruth],
            tissue_component_id)
        sitk.WriteImage(
            tissue_component_result,
            os.path.join(result_dir, img.id_ + '_SEG-PP-components-tissue-specific.mha'), True)

        if dense_crf_available:
            post_process_params = {'crf_post': True, 'crf_compat': dense_crf_compat}
            start_time = timeit.default_timer()
            dense_crf_result = putil.post_process_batch(
                [img], [image_prediction], [image_probabilities],
                post_process_params, multi_process=False)[0]
            print(' DenseCRF time elapsed: {:.3f} s'.format(
                timeit.default_timer() - start_time))
            dense_crf_id = img.id_ + '-PP-pydensecrf'
            evaluator.evaluate(dense_crf_result, img.images[structure.BrainImageTypes.GroundTruth], dense_crf_id)
            sitk.WriteImage(
                dense_crf_result,
                os.path.join(result_dir, img.id_ + '_SEG-PP-pydensecrf.mha'), True)
            del dense_crf_result

        del baseline, component_result, tissue_component_result
        del img, image_prediction, image_probabilities

    _report_postprocessing_comparison(evaluator.results, test_subject_ids, dense_crf_available)
    _report_tissue_specific_comparison(evaluator.results, test_subject_ids, tissue_cutoffs)
    cutoff_file = os.path.join(result_dir, 'tissue_component_cutoffs.json')
    with open(cutoff_file, 'w', encoding='utf-8') as output:
        json.dump({
            'validation_subjects': validation_subject_ids,
            'candidate_cutoffs_mm3': COMPONENT_CANDIDATE_VOLUMES_MM3,
            'cutoffs_mm3': {
                '{} ({})'.format(label_value, TISSUE_LABELS[label_value]): cutoff
                for label_value, cutoff in tissue_cutoffs.items()
            },
            'validation_baseline': validation_baseline,
            'validation_selected': validation_selected,
            'validation_gate_passed': _passes_postprocessing_gate(
                validation_baseline, validation_selected, tuple(TISSUE_LABELS.values())),
            'dense_crf_compat_candidates': DENSE_CRF_COMPAT_CANDIDATES,
            'dense_crf_selected_compat': dense_crf_compat,
            'dense_crf_validation': dense_crf_validation,
        }, output, indent=2)
    print('Selected tissue cutoffs saved to {}'.format(cutoff_file))

    # use two writers to report the results
    os.makedirs(result_dir, exist_ok=True)  # generate result directory, if it does not exists
    result_file = os.path.join(result_dir, 'results.csv')
    writer.CSVWriter(result_file).write(evaluator.results)
    plot_file = os.path.join(result_dir, 'postprocessing_per_subject.png')
    _plot_per_subject_results(evaluator.results, test_subject_ids, plot_file, dense_crf_available)
    print('Per-subject plot saved to {}'.format(plot_file))

    print('\nSubject-wise results...')
    writer.ConsoleWriter().write(evaluator.results)

    # report also mean and standard deviation among all subjects
    result_summary_file = os.path.join(result_dir, 'results_summary.csv')
    functions = {'MEAN': np.mean, 'STD': np.std}
    writer.CSVStatisticsWriter(result_summary_file, functions=functions).write(evaluator.results)
    print('\nAggregated statistic results...')
    writer.ConsoleStatisticsWriter(functions=functions).write(evaluator.results)

    # clear results such that the evaluator is ready for the next evaluation
    evaluator.clear()


def _predict_in_chunks(classifier, features, chunk_size: int = PREDICTION_CHUNK_SIZE):
    """Predict labels and probabilities in bounded batches to control peak memory."""
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')

    sample_count = features.shape[0]
    if sample_count == 0:
        raise ValueError('features must contain at least one sample')

    predictions = np.empty(sample_count, dtype=np.uint8)
    probabilities = None

    for start in range(0, sample_count, chunk_size):
        stop = min(start + chunk_size, sample_count)
        chunk_probabilities = classifier.predict_proba(features[start:stop])
        if chunk_probabilities.shape[0] != stop - start:
            raise ValueError('classifier returned an unexpected number of probability rows')

        if probabilities is None:
            probabilities = np.empty(
                (sample_count, chunk_probabilities.shape[1]), dtype=np.float32)
        elif chunk_probabilities.shape[1] != probabilities.shape[1]:
            raise ValueError('classifier returned inconsistent probability columns')

        class_indices = np.argmax(chunk_probabilities, axis=1)
        predictions[start:stop] = classifier.classes_[class_indices].astype(np.uint8, copy=False)
        probabilities[start:stop] = chunk_probabilities

    return predictions, probabilities


def _default_data_dir(script_dir: str) -> str:
    """Find a supported dataset layout, preferring the conventional data directory."""
    data_dirs = [
        os.path.normpath(os.path.join(script_dir, '../data')),
        os.path.normpath(os.path.join(script_dir, '../MIAlab_data/MIALab_2020_Dataset')),
    ]
    required_dirs = ('atlas', 'train', 'test')

    for data_dir in data_dirs:
        if all(os.path.isdir(os.path.join(data_dir, name)) for name in required_dirs):
            return data_dir

    return data_dirs[0]


def _passes_postprocessing_gate(baseline, candidate, labels):
    """Apply the declared mean-HD95 improvement and Dice non-inferiority gate."""
    hd95_improved = any(candidate[label]['HDRFDST'] < baseline[label]['HDRFDST'] for label in labels)
    dice_guardrail = all(
        candidate[label]['DICE'] >= baseline[label]['DICE'] - 0.005
        for label in labels)
    return hd95_improved and dice_guardrail


def _evaluate_tissue_cutoffs(validation_cases, cutoffs):
    """Return mean Dice and HD95 for a cutoff map on cached validation cases."""
    evaluator = putil.init_evaluator()
    for subject_id, baseline_segmentation, ground_truth in validation_cases:
        segmentation = postp.remove_small_components_by_label(baseline_segmentation, cutoffs)
        evaluator.evaluate(segmentation, ground_truth, subject_id)

    collected = {label: {'DICE': [], 'HDRFDST': []} for label in TISSUE_LABELS.values()}
    for result in evaluator.results:
        if result.label not in collected or result.metric not in collected[result.label]:
            raise ValueError('Unexpected validation metric: {}'.format(result))
        collected[result.label][result.metric].append(float(result.value))

    return {
        label: {
            metric: float(np.mean(values))
            for metric, values in label_metrics.items()
        }
        for label, label_metrics in collected.items()
    }


def _evaluate_tissue_cutoff_candidate(validation_cases, cutoffs, target_label):
    """Score one cutoff candidate with all-tissue Dice and target-tissue HD95."""
    dice_values = {label: [] for label in TISSUE_LABELS.values()}
    hd95_values = []
    distance_metric = pymia_metric.HausdorffDistance(percentile=95)

    for _, baseline_segmentation, ground_truth in validation_cases:
        segmentation = postp.remove_small_components_by_label(baseline_segmentation, cutoffs)
        prediction_array = sitk.GetArrayFromImage(segmentation)
        reference_array = sitk.GetArrayFromImage(ground_truth)
        for label_value, label_name in TISSUE_LABELS.items():
            prediction_mask = (prediction_array == label_value).astype(np.uint8)
            reference_mask = (reference_array == label_value).astype(np.uint8)
            confusion_matrix = pymia_metric.ConfusionMatrix(prediction_mask, reference_mask)
            dice_metric = pymia_metric.DiceCoefficient()
            dice_metric.confusion_matrix = confusion_matrix
            dice_values[label_name].append(float(dice_metric.calculate()))

            if label_value == target_label:
                distance_metric.distances = pymia_metric.Distances(
                    prediction_mask, reference_mask, segmentation.GetSpacing()[::-1])
                hd95_values.append(float(distance_metric.calculate()))

    mean_dice = {
        label: float(np.mean(values))
        for label, values in dice_values.items()
    }
    return mean_dice, float(np.mean(hd95_values))


def _select_tissue_component_cutoffs(training_data, pre_process_params):
    """Select per-tissue volume cutoffs on a deterministic training validation split."""
    subject_ids = sorted(training_data)
    validation_count = 5
    if len(subject_ids) <= validation_count:
        raise ValueError('At least {} training subjects plus one fit subject are required'.format(
            validation_count))

    permutation = np.random.RandomState(42).permutation(len(subject_ids))
    validation_subject_ids = sorted(subject_ids[index] for index in permutation[:validation_count])
    model_training_ids = [subject_id for subject_id in subject_ids
                          if subject_id not in validation_subject_ids]
    print('-' * 5, 'Selecting tissue-specific component cutoffs...')
    print('Validation subjects:', ', '.join(validation_subject_ids))

    model_training_data = {
        subject_id: dict(training_data[subject_id])
        for subject_id in model_training_ids
    }
    training_images = putil.pre_process_batch(
        model_training_data, pre_process_params, multi_process=False)
    feature_count = training_images[0].feature_matrix[0].shape[1]
    training_features = np.concatenate([image.feature_matrix[0] for image in training_images])
    training_labels = np.concatenate([image.feature_matrix[1] for image in training_images]).squeeze()
    validation_forest = sk_ensemble.RandomForestClassifier(
        max_features=feature_count, n_estimators=10, max_depth=20, random_state=42)
    validation_forest.fit(training_features, training_labels)
    del training_images, training_features, training_labels

    validation_params = dict(pre_process_params)
    validation_params['training'] = False
    validation_cases = []
    run_dense_crf = putil.pydensecrf_available()
    dense_crf_cases = {compat: [] for compat in DENSE_CRF_COMPAT_CANDIDATES}
    for subject_id in validation_subject_ids:
        paths = {subject_id: dict(training_data[subject_id])}
        image = putil.pre_process_batch(paths, validation_params, multi_process=False)[0]
        predictions, probabilities = _predict_in_chunks(
            validation_forest, image.feature_matrix[0])
        image.feature_matrix = None
        image_prediction = conversion.NumpySimpleITKImageBridge.convert(
            predictions, image.image_properties)
        image_probabilities = conversion.NumpySimpleITKImageBridge.convert(
            probabilities, image.image_properties)
        baseline_segmentation = postp.simple_crf_segmentation(
            image_probabilities, image_prediction)
        validation_cases.append((
            subject_id,
            baseline_segmentation,
            image.images[structure.BrainImageTypes.GroundTruth],
        ))
        if run_dense_crf:
            for compat in DENSE_CRF_COMPAT_CANDIDATES:
                print(' DenseCRF validation: subject {}, compat={}'.format(subject_id, compat))
                dense_segmentation = postp.DenseCRF().execute(
                    image_prediction,
                    postp.DenseCRFParams(image.images[structure.BrainImageTypes.T1w],
                                         image.images[structure.BrainImageTypes.T2w],
                                         image_probabilities, compat))
                dense_crf_cases[compat].append((
                    subject_id,
                    dense_segmentation,
                    image.images[structure.BrainImageTypes.GroundTruth],
                ))
        del predictions, probabilities, image_prediction, image_probabilities, image
    del validation_forest

    cutoffs = {label_value: 0.0 for label_value in TISSUE_LABELS}
    baseline_metrics = _evaluate_tissue_cutoffs(validation_cases, cutoffs)

    for label_value, label_name in TISSUE_LABELS.items():
        best_cutoff = 0.0
        best_hd95 = baseline_metrics[label_name]['HDRFDST']
        for candidate_cutoff in COMPONENT_CANDIDATE_VOLUMES_MM3:
            candidate_cutoffs = dict(cutoffs)
            candidate_cutoffs[label_value] = candidate_cutoff
            candidate_dice, candidate_hd95 = _evaluate_tissue_cutoff_candidate(
                validation_cases, candidate_cutoffs, label_value)
            dice_guardrail = all(
                candidate_dice[label] >= baseline_metrics[label]['DICE'] - 0.005
                for label in TISSUE_LABELS.values())
            if not dice_guardrail:
                continue
            improves = candidate_hd95 < best_hd95 - 1e-9
            conservative_tie = (
                abs(candidate_hd95 - best_hd95) <= 1e-9
                and candidate_cutoff < best_cutoff)
            if improves or conservative_tie:
                best_cutoff = candidate_cutoff
                best_hd95 = candidate_hd95
        cutoffs[label_value] = best_cutoff

    current_metrics = _evaluate_tissue_cutoffs(validation_cases, cutoffs)

    validation_passed = _passes_postprocessing_gate(
        baseline_metrics, current_metrics, tuple(TISSUE_LABELS.values()))
    print('Selected validation cutoffs (mm^3):')
    for label_value, label_name in TISSUE_LABELS.items():
        print('  {}: {}'.format(label_name, cutoffs[label_value]))
    print('Validation evaluation gate:', 'PASS' if validation_passed else 'FAIL')

    dense_crf_compat, dense_crf_validation = DENSE_CRF_DEFAULT_COMPAT, {}
    if run_dense_crf:
        dense_crf_compat, dense_crf_validation = _select_dense_crf_compat(
            dense_crf_cases, baseline_metrics)
    return (cutoffs, validation_subject_ids, baseline_metrics, current_metrics,
            dense_crf_compat, dense_crf_validation)


def _select_dense_crf_compat(dense_crf_cases, baseline_metrics):
    """Pick the DenseCRF compat on the validation split.

    Candidates must pass the same gate as the other arms (HD95 improves for at least one tissue and
    no tissue loses more than 0.005 Dice). Among those, the lowest mean HD95 wins. If no candidate
    passes, the weakest smoothing (smallest compat) is used.
    """
    labels = tuple(TISSUE_LABELS.values())
    no_removal = {label_value: 0.0 for label_value in TISSUE_LABELS}  # evaluate the CRF output as it is
    validation = {}
    best_compat, best_hd95 = None, float('inf')
    for compat, cases in dense_crf_cases.items():
        metrics = _evaluate_tissue_cutoffs(cases, no_removal)
        passed = _passes_postprocessing_gate(baseline_metrics, metrics, labels)
        mean_hd95 = float(np.mean([metrics[label]['HDRFDST'] for label in labels]))
        validation[str(compat)] = {'gate_passed': passed, 'mean_hd95': mean_hd95, 'metrics': metrics}
        print('DenseCRF compat={}: mean HD95 {:.4f}, GreyMatter Dice {:.4f} (baseline {:.4f}), gate {}'.format(
            compat, mean_hd95, metrics['GreyMatter']['DICE'], baseline_metrics['GreyMatter']['DICE'],
            'PASS' if passed else 'FAIL'))
        if passed and mean_hd95 < best_hd95:
            best_compat, best_hd95 = compat, mean_hd95

    if best_compat is None:
        best_compat = min(dense_crf_cases)
        print('No DenseCRF compat passed the validation gate; using the weakest smoothing.')
    print('Selected DenseCRF compat:', best_compat)
    return best_compat, validation


def _report_tissue_specific_comparison(results, subject_ids, cutoffs):
    """Report the frozen per-tissue cutoff arm against the simplified-CRF baseline."""
    result_by_key = {}
    for result in results:
        key = (result.id_, result.label, result.metric)
        if key in result_by_key:
            raise ValueError('Duplicate evaluation result: {}'.format(key))
        result_by_key[key] = float(result.value)

    baseline = {}
    candidate = {}
    for label_value, label in TISSUE_LABELS.items():
        baseline[label] = {}
        candidate[label] = {}
        for metric in ('DICE', 'HDRFDST'):
            baseline_values = []
            candidate_values = []
            for subject_id in subject_ids:
                baseline_key = (subject_id + '-PP', label, metric)
                candidate_key = (
                    subject_id + '-PP-components-tissue-specific', label, metric)
                if baseline_key not in result_by_key or candidate_key not in result_by_key:
                    raise ValueError('Missing comparison result for {}'.format(label))
                baseline_values.append(result_by_key[baseline_key])
                candidate_values.append(result_by_key[candidate_key])
            baseline[label][metric] = float(np.mean(baseline_values))
            candidate[label][metric] = float(np.mean(candidate_values))

        print('{} cutoff={} mm^3: Dice {:.4f} ({:+.4f}), HD95 {:.4f} ({:+.4f})'.format(
            label, cutoffs[label_value],
            candidate[label]['DICE'],
            candidate[label]['DICE'] - baseline[label]['DICE'],
            candidate[label]['HDRFDST'],
            candidate[label]['HDRFDST'] - baseline[label]['HDRFDST']))

    passed = _passes_postprocessing_gate(
        baseline, candidate, tuple(TISSUE_LABELS.values()))
    print('Tissue-specific component-removal evaluation gate:', 'PASS' if passed else 'FAIL')


def _report_postprocessing_comparison(results, subject_ids, dense_crf_available):
    """Report mean per-tissue metrics and the predeclared comparison gate."""
    labels = ('WhiteMatter', 'GreyMatter', 'Hippocampus', 'Amygdala', 'Thalamus')
    metrics = ('DICE', 'HDRFDST')
    arm_suffixes = {
        'component-removal': '-PP-components-25mm3',
    }
    if dense_crf_available:
        arm_suffixes['pydensecrf'] = '-PP-pydensecrf'
    result_by_key = {}

    for result in results:
        key = (result.id_, result.label, result.metric)
        if key in result_by_key:
            raise ValueError('Duplicate evaluation result: {}'.format(key))
        result_by_key[key] = float(result.value)

    means = {'baseline': {}, 'component-removal': {}}
    if dense_crf_available:
        means['pydensecrf'] = {}

    for arm, suffix in [('baseline', '-PP')] + list(arm_suffixes.items()):
        means[arm] = {}
        for label in labels:
            means[arm][label] = {}
            for metric in metrics:
                values = []
                for subject_id in subject_ids:
                    key = (subject_id + suffix, label, metric)
                    if key not in result_by_key:
                        raise ValueError('Missing evaluation result: {}'.format(key))
                    values.append(result_by_key[key])
                means[arm][label][metric] = float(np.mean(values))

    print('\nPost-processing comparison (mean across test subjects)')
    for label in labels:
        baseline = means['baseline'][label]
        component = means['component-removal'][label]
        print('{}: baseline Dice {:.4f}, HD95 {:.4f}; component removal '
              'Dice {:.4f} ({:+.4f}), HD95 {:.4f} ({:+.4f})'.format(
                  label, baseline['DICE'], baseline['HDRFDST'],
                  component['DICE'], component['DICE'] - baseline['DICE'],
                  component['HDRFDST'], component['HDRFDST'] - baseline['HDRFDST']))
        if dense_crf_available:
            dense = means['pydensecrf'][label]
            print('  pydensecrf Dice {:.4f} ({:+.4f}), HD95 {:.4f} ({:+.4f})'.format(
                dense['DICE'], dense['DICE'] - baseline['DICE'],
                dense['HDRFDST'], dense['HDRFDST'] - baseline['HDRFDST']))

    for arm in means:
        if arm == 'baseline':
            continue
        passed = _passes_postprocessing_gate(means['baseline'], means[arm], labels)
        print('{} evaluation gate: {}'.format(arm, 'PASS' if passed else 'FAIL'))


def _plot_per_subject_results(results, subject_ids, output_path, dense_crf_available):
    """Save paired per-subject Dice and HD95 plots for each tissue."""
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt

    labels = ('Amygdala', 'GreyMatter', 'Hippocampus', 'Thalamus', 'WhiteMatter')
    metrics = (('DICE', 'Dice (higher is better)'), ('HDRFDST', 'HD95 (lower is better)'))
    methods = [
        ('Raw forest', '', '#777777', 'o'),
        ('Simplified CRF (compat=2.0)', '-PP', '#2878b5', 's'),
        ('CRF + remove <25 mm^3', '-PP-components-25mm3', '#e07a1f', '^'),
    ]
    if dense_crf_available:
        methods.append(('DenseCRF (compat tuned on validation)', '-PP-pydensecrf', '#2a9d8f', 'D'))

    result_by_key = {}
    for result in results:
        key = (result.id_, result.label, result.metric)
        if key in result_by_key:
            raise ValueError('Duplicate evaluation result: {}'.format(key))
        result_by_key[key] = float(result.value)

    if not subject_ids:
        raise ValueError('At least one test subject is required to create the plot')

    figure, axes = plt.subplots(len(labels), len(metrics), figsize=(17, 15), sharex='col')
    offsets = np.linspace(-0.22, 0.22, len(methods))
    try:
        for row_index, label in enumerate(labels):
            for col_index, (metric, metric_title) in enumerate(metrics):
                axis = axes[row_index, col_index]
                panel_values = []
                for subject_index, subject_id in enumerate(subject_ids):
                    method_points = []
                    for method_index, (method_name, suffix, color, marker) in enumerate(methods):
                        result_id = subject_id + suffix
                        key = (result_id, label, metric)
                        if key not in result_by_key:
                            raise ValueError('Missing evaluation result: {}'.format(key))
                        value = result_by_key[key]
                        x_position = subject_index + offsets[method_index]
                        panel_values.append(value)
                        method_points.append((x_position, value))
                        axis.scatter(x_position, value, color=color, marker=marker, s=35, zorder=3)

                    axis.plot(
                        [method_points[1][0], method_points[2][0]],
                        [method_points[1][1], method_points[2][1]],
                        color='#aaaaaa', linewidth=0.8, zorder=1)

                axis.set_title(metric_title if row_index == 0 else '')
                axis.set_ylabel(label)
                axis.set_xticks(range(len(subject_ids)))
                axis.set_xticklabels(subject_ids, rotation=55, ha='right')
                axis.grid(axis='y', alpha=0.25)
                axis.margins(x=0.04)
                if metric == 'DICE':
                    axis.set_ylim(0, 1)
                else:
                    axis.set_ylim(0, max(panel_values) * 1.12)
                if row_index == len(labels) - 1:
                    axis.set_xlabel('Test subject')

        legend_handles = [
            plt.Line2D([0], [0], color=color, marker=marker, linestyle='None', label=method_name)
            for method_name, _, color, marker in methods
        ]
        figure.legend(handles=legend_handles, loc='upper center', ncol=len(methods), frameon=False,
                      bbox_to_anchor=(0.5, 0.985))
        figure.suptitle('Per-subject segmentation results', y=1.01, fontsize=16)
        figure.tight_layout(rect=(0, 0, 1, 0.97))
        figure.savefig(output_path, dpi=180, bbox_inches='tight')
    finally:
        plt.close(figure)


if __name__ == "__main__":
    """The program's entry point."""

    script_dir = os.path.dirname(sys.argv[0])
    data_dir = _default_data_dir(script_dir)

    parser = argparse.ArgumentParser(description='Medical image analysis pipeline for brain tissue segmentation')

    parser.add_argument(
        '--result_dir',
        type=str,
        default=os.path.normpath(os.path.join(script_dir, './mia-result')),
        help='Directory for results.'
    )

    parser.add_argument(
        '--data_atlas_dir',
        type=str,
        default=os.path.join(data_dir, 'atlas'),
        help='Directory with atlas data.'
    )

    parser.add_argument(
        '--data_train_dir',
        type=str,
        default=os.path.join(data_dir, 'train'),
        help='Directory with training data.'
    )

    parser.add_argument(
        '--data_test_dir',
        type=str,
        default=os.path.join(data_dir, 'test'),
        help='Directory with testing data.'
    )

    args = parser.parse_args()
    main(args.result_dir, args.data_atlas_dir, args.data_train_dir, args.data_test_dir)
