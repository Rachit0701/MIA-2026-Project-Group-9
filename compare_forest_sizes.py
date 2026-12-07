"""Compare 10-tree and 50-tree Random Forests with identical data and post-processing."""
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
FOREST_SUFFIXES = {
    'RF10': '-RF10-CRF-CC25',
    'RF50': '-RF50-CRF-CC25',
}


def main(result_dir: str, data_atlas_dir: str, data_train_dir: str, data_test_dir: str):
    """Train and evaluate both forest sizes with the same data and post-processing."""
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

    train_crawler = futil.FileSystemDataCrawler(
        data_train_dir,
        LOADING_KEYS,
        futil.BrainImageFilePathGenerator(),
        futil.DataDirectoryFilter())
    print('Training subjects: {}'.format(len(train_crawler.data)))
    print('Preparing shared training data...')
    training_images = putil.pre_process_batch(
        train_crawler.data, pre_process_params, multi_process=False)
    feature_count = training_images[0].feature_matrix[0].shape[1]
    training_features = np.concatenate([image.feature_matrix[0] for image in training_images])
    training_labels = np.concatenate([image.feature_matrix[1] for image in training_images]).squeeze()

    classifiers = {
        name: sk_ensemble.RandomForestClassifier(
            max_features=feature_count,
            n_estimators=tree_count,
            max_depth=20,
            random_state=42)
        for name, tree_count in (('RF10', 10), ('RF50', 50))
    }
    for name, classifier in classifiers.items():
        print('Fitting {}...'.format(name))
        start_time = timeit.default_timer()
        classifier.fit(training_features, training_labels)
        print(' {} fit time: {:.3f} s'.format(
            name, timeit.default_timer() - start_time))

    del training_images, training_features, training_labels

    timestamp = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    result_dir = os.path.join(result_dir, timestamp)
    os.makedirs(result_dir, exist_ok=True)

    test_crawler = futil.FileSystemDataCrawler(
        data_test_dir,
        LOADING_KEYS,
        futil.BrainImageFilePathGenerator(),
        futil.DataDirectoryFilter())
    print('Test subjects: {}'.format(len(test_crawler.data)))
    evaluator = putil.init_evaluator()
    test_subject_ids = []
    test_params = dict(pre_process_params)
    test_params['training'] = False

    for subject_id, paths in test_crawler.data.items():
        image = putil.pre_process_batch(
            {subject_id: dict(paths)}, test_params, multi_process=False)[0]
        test_subject_ids.append(image.id_)
        print('Testing {}'.format(image.id_))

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
            evaluator.evaluate(
                cleaned_image,
                image.images[structure.BrainImageTypes.GroundTruth],
                image.id_ + FOREST_SUFFIXES[name])
            sitk.WriteImage(
                cleaned_image,
                os.path.join(result_dir, '{}_{}_CRF-CC25.mha'.format(image.id_, name)),
                True)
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
    print('Results written to {}'.format(result_dir))


def _forest_size_gate(rf10_dice, rf50_dice):
    """Require target-class Dice improvement and the all-tissue Dice guardrail."""
    target_labels = ('Hippocampus', 'Amygdala')
    target_delta = np.mean([
        rf50_dice[label] - rf10_dice[label]
        for label in target_labels
    ])
    dice_guardrail = all(
        rf50_dice[label] >= rf10_dice[label] - 0.005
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
        for name in FOREST_SUFFIXES
    }
    for name, suffix in FOREST_SUFFIXES.items():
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
        print('{}: RF-10 Dice {:.4f}, RF-50 Dice {:.4f} ({:+.4f}); '
              'RF-10 HD95 {:.4f}, RF-50 HD95 {:.4f} ({:+.4f})'.format(
                  label,
                  means['RF10'][label]['DICE'],
                  means['RF50'][label]['DICE'],
                  means['RF50'][label]['DICE'] - means['RF10'][label]['DICE'],
                  means['RF10'][label]['HDRFDST'],
                  means['RF50'][label]['HDRFDST'],
                  means['RF50'][label]['HDRFDST'] - means['RF10'][label]['HDRFDST']))

    passed, target_delta = _forest_size_gate(
        {label: means['RF10'][label]['DICE'] for label in TISSUE_LABELS.values()},
        {label: means['RF50'][label]['DICE'] for label in TISSUE_LABELS.values()})
    print('Mean paired Dice change for Hippocampus + Amygdala: {:+.4f}'.format(target_delta))
    print('RF-50 forest-size gate:', 'PASS' if passed else 'FAIL')


if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = _default_data_dir(script_dir)
    parser = argparse.ArgumentParser(
        description='Paired Random Forest 10-tree vs. 50-tree comparison')
    parser.add_argument(
        '--result_dir',
        type=str,
        default=os.path.join(script_dir, 'mia-result', 'forest-size-comparison'),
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
