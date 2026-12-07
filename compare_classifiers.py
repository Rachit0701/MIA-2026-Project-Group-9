"""Compare Random Forest and ExtraTrees with identical data and post-processing."""
import argparse
import datetime
import os
import timeit

import numpy as np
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
TRAINING_SAMPLE_SEED = 42  # seed for the random training-voxel sampling
TISSUE_LABELS = {
    1: 'WhiteMatter',
    2: 'GreyMatter',
    3: 'Hippocampus',
    4: 'Amygdala',
    5: 'Thalamus',
}
CLASSIFIER_SUFFIXES = {
    'RandomForest': '-RF-CRF-CC25',
    'ExtraTrees': '-ET-CRF-CC25',
}


def main(result_dir: str, data_atlas_dir: str, data_train_dir: str, data_test_dir: str):
    """Train and evaluate both classifiers with the same data and post-processing."""
    # The training-voxel sampling (np.random.shuffle in mialab/filtering/feature_extraction.py) uses
    # NumPy's global random generator. Seed it so that repeated runs give identical results.
    np.random.seed(TRAINING_SAMPLE_SEED)
    putil.load_atlas_images(data_atlas_dir)
    pre_process_params = {
        'skullstrip_pre': True,
        'normalization_pre': True,
        'registration_pre': True,
        'coordinates_feature': True,
        'intensity_feature': True,
        'gradient_intensity_feature': True,
    }

    print('-' * 5, 'Preparing shared training data...')
    train_crawler = futil.FileSystemDataCrawler(
        data_train_dir,
        LOADING_KEYS,
        futil.BrainImageFilePathGenerator(),
        futil.DataDirectoryFilter())
    training_images = putil.pre_process_batch(
        train_crawler.data, pre_process_params, multi_process=False)
    feature_count = training_images[0].feature_matrix[0].shape[1]
    training_features = np.concatenate([image.feature_matrix[0] for image in training_images])
    training_labels = np.concatenate([image.feature_matrix[1] for image in training_images]).squeeze()

    forest_parameters = {
        'max_features': feature_count,
        'n_estimators': 10,
        'max_depth': 20,
        'random_state': 42,
    }
    classifiers = {
        'RandomForest': sk_ensemble.RandomForestClassifier(**forest_parameters),
        'ExtraTrees': sk_ensemble.ExtraTreesClassifier(**forest_parameters),
    }
    for name, classifier in classifiers.items():
        print('----- Fitting', name)
        start_time = timeit.default_timer()
        classifier.fit(training_features, training_labels)
        print(' Time elapsed: {:.3f} s'.format(timeit.default_timer() - start_time))

    del training_images, training_features, training_labels

    timestamp = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    result_dir = os.path.join(result_dir, timestamp)
    os.makedirs(result_dir, exist_ok=True)

    print('-' * 5, 'Testing...')
    evaluator = putil.init_evaluator()
    test_crawler = futil.FileSystemDataCrawler(
        data_test_dir,
        LOADING_KEYS,
        futil.BrainImageFilePathGenerator(),
        futil.DataDirectoryFilter())
    test_subject_ids = []
    test_params = dict(pre_process_params)
    test_params['training'] = False

    for subject_id, paths in test_crawler.data.items():
        image = putil.pre_process_batch(
            {subject_id: dict(paths)}, test_params, multi_process=False)[0]
        test_subject_ids.append(image.id_)
        print('-' * 10, 'Testing', image.id_)

        for name, classifier in classifiers.items():
            start_time = timeit.default_timer()
            predictions, probabilities = _predict_in_chunks(
                classifier, image.feature_matrix[0])
            print(' {} prediction time: {:.3f} s'.format(
                name, timeit.default_timer() - start_time))
            prediction_image = conversion.NumpySimpleITKImageBridge.convert(
                predictions, image.image_properties)
            probability_image = conversion.NumpySimpleITKImageBridge.convert(
                probabilities, image.image_properties)
            del predictions, probabilities

            crf_image = postp.simple_crf_segmentation(probability_image, prediction_image)
            cleaned_image = postp.remove_small_components(
                crf_image, min_volume_mm3=COMPONENT_MIN_VOLUME_MM3)
            result_id = image.id_ + CLASSIFIER_SUFFIXES[name]
            evaluator.evaluate(
                cleaned_image,
                image.images[structure.BrainImageTypes.GroundTruth],
                result_id)
            output_name = '{}_{}_CRF-CC25.mha'.format(
                image.id_, 'RF' if name == 'RandomForest' else 'ExtraTrees')
            sitk.WriteImage(cleaned_image, os.path.join(result_dir, output_name), True)
            del prediction_image, probability_image, crf_image, cleaned_image

        image.feature_matrix = None
        del image

    _report_comparison(evaluator.results, test_subject_ids)
    result_file = os.path.join(result_dir, 'results.csv')
    writer.CSVWriter(result_file).write(evaluator.results)
    print('\nSubject-wise results...')
    writer.ConsoleWriter().write(evaluator.results)

    # mean and std per arm (pymia's CSVStatisticsWriter would average over all arms together)
    result_summary_file = os.path.join(result_dir, 'results_summary.csv')
    summary = putil.summarize_results_csv(result_file, result_summary_file)
    print('\nAggregated results per arm (mean over test subjects)...')
    putil.print_results_summary(summary)


def _classifier_gate(random_forest_dice, extra_trees_dice):
    """Require target-class Dice improvement and the all-tissue Dice guardrail."""
    target_labels = ('Hippocampus', 'Amygdala')
    target_delta = np.mean([
        extra_trees_dice[label] - random_forest_dice[label]
        for label in target_labels
    ])
    dice_guardrail = all(
        extra_trees_dice[label] >= random_forest_dice[label] - 0.005
        for label in TISSUE_LABELS.values())
    return bool(target_delta > 0 and dice_guardrail), float(target_delta)


def _report_comparison(results, subject_ids):
    """Report paired per-tissue mean metrics and the predeclared Dice gate."""
    result_by_key = {}
    for result in results:
        key = (result.id_, result.label, result.metric)
        if key in result_by_key:
            raise ValueError('Duplicate evaluation result: {}'.format(key))
        result_by_key[key] = float(result.value)

    means = {
        name: {label: {} for label in TISSUE_LABELS.values()}
        for name in CLASSIFIER_SUFFIXES
    }
    paired_deltas = {
        name: {label: {} for label in TISSUE_LABELS.values()}
        for name in ('DICE', 'HDRFDST')
    }
    for name, suffix in CLASSIFIER_SUFFIXES.items():
        for label in TISSUE_LABELS.values():
            for metric in ('DICE', 'HDRFDST'):
                values = []
                for subject_id in subject_ids:
                    key = (subject_id + suffix, label, metric)
                    if key not in result_by_key:
                        raise ValueError('Missing evaluation result: {}'.format(key))
                    values.append(result_by_key[key])
                means[name][label][metric] = float(np.mean(values))

    for label in TISSUE_LABELS.values():
        for metric in ('DICE', 'HDRFDST'):
            deltas = []
            for subject_id in subject_ids:
                rf_key = (subject_id + CLASSIFIER_SUFFIXES['RandomForest'], label, metric)
                et_key = (subject_id + CLASSIFIER_SUFFIXES['ExtraTrees'], label, metric)
                deltas.append(result_by_key[et_key] - result_by_key[rf_key])
            paired_deltas[metric][label] = float(np.mean(deltas))
        print('{}: RF Dice {:.4f}, ExtraTrees {:.4f} ({:+.4f}); '
              'RF HD95 {:.4f}, ExtraTrees {:.4f} ({:+.4f})'.format(
                  label,
                  means['RandomForest'][label]['DICE'],
                  means['ExtraTrees'][label]['DICE'],
                  paired_deltas['DICE'][label],
                  means['RandomForest'][label]['HDRFDST'],
                  means['ExtraTrees'][label]['HDRFDST'],
                  paired_deltas['HDRFDST'][label]))

    passed, target_delta = _classifier_gate(
        {label: means['RandomForest'][label]['DICE'] for label in TISSUE_LABELS.values()},
        {label: means['ExtraTrees'][label]['DICE'] for label in TISSUE_LABELS.values()})
    print('Mean paired Dice change for Hippocampus + Amygdala: {:+.4f}'.format(target_delta))
    print('ExtraTrees classifier gate:', 'PASS' if passed else 'FAIL')


if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = _default_data_dir(script_dir)
    parser = argparse.ArgumentParser(
        description='Paired Random Forest vs. ExtraTrees classifier comparison')
    parser.add_argument(
        '--result_dir',
        type=str,
        default=os.path.join(script_dir, 'mia-result', 'classifier-comparison'),
        help='Base directory for comparison results.')
    parser.add_argument(
        '--data_atlas_dir',
        type=str,
        default=os.path.join(data_dir, 'atlas'),
        help='Directory with atlas data.')
    parser.add_argument(
        '--data_train_dir',
        type=str,
        default=os.path.join(data_dir, 'train'),
        help='Directory with training data.')
    parser.add_argument(
        '--data_test_dir',
        type=str,
        default=os.path.join(data_dir, 'test'),
        help='Directory with testing data.')
    args = parser.parse_args()
    main(args.result_dir, args.data_atlas_dir, args.data_train_dir, args.data_test_dir)
