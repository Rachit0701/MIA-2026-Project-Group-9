# Medical Image Analysis Laboratory

Welcome to the medical image analysis laboratory (MIALab).
This repository contains all code you will need to get started with classical medical image analysis.

During the MIALab you will work on the task of brain tissue segmentation from magnetic resonance (MR) images.
We have set up an entire pipeline to solve this task, specifically:

- Pre-processing
- Registration
- Feature extraction
- Voxel-wise tissue classification
- Post-processing
- Evaluation

After you complete the exercises, dive into the 
    
    pipeline.py 

script to learn how all of these steps work together. 

During the laboratory you will get to know the entire pipeline and investigate one of these pipeline elements in-depth.
You will get to know and to use various libraries and software tools needed in the daily life as biomedical engineer or researcher in the medical image analysis domain.

Enjoy!

## Install and run

Use Python 3.12 on Windows and create a virtual environment from the repository
root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

The lock file records the exact dependency versions tested for this environment.
In VS Code, select `.venv\Scripts\python.exe` as the Python interpreter. To
activate the environment in a PowerShell terminal, run
`.\.venv\Scripts\Activate.ps1`.

The pipeline also needs the MIALab dataset; it is not included in this
repository. By default, it uses `..\data\atlas`, `..\data\train`, and
`..\data\test`. If those directories are unavailable, it also checks
`..\MIAlab_data\MIALab_2020_Dataset`. For a dataset stored elsewhere, provide
its `atlas`, `train`, and `test` directories explicitly:

```powershell
.\.venv\Scripts\python.exe pipeline.py `
  --data_atlas_dir "C:\path\to\dataset\atlas" `
  --data_train_dir "C:\path\to\dataset\train" `
  --data_test_dir "C:\path\to\dataset\test"
```

The output is written to `mia-result` by default. Change it with
`--result_dir`. After intentionally changing dependencies in `requirements.txt`,
install them in `.venv` and regenerate `requirements-lock.txt` with
`.\.venv\Scripts\python.exe -m pip freeze | Out-File -Encoding ascii requirements-lock.txt`.

The pipeline compares the simplified CRF baseline (`compat=2.0`) with
per-label removal of 26-connected components smaller than 25 mm³. It reports
paired per-tissue Dice and HD95 results; an arm passes the comparison gate when at least one tissue's mean HD95 improves and no tissue's mean Dice drops by more than 0.005. Results include `*_SEG-PP.mha` and
`*_SEG-PP-components-25mm3.mha`, plus `postprocessing_per_subject.png` with
per-subject Dice and HD95 plots.

The pipeline also selects tissue-specific component cutoffs from a fixed
five-subject validation split of the training set, comparing 0, 10, 25, and
50 mm³ while applying the same Dice guardrail. It reports this separate arm in
`results.csv`, saves its selected cutoffs in `tissue_component_cutoffs.json`,
and writes `*_SEG-PP-components-tissue-specific.mha` outputs.

The separate DenseCRF comparison arm runs only when `pydensecrf` is installed;
otherwise the pipeline reports it as unavailable instead of substituting the
simplified CRF. Its smoothing strength (`compat` 3, 5 or 10) is selected on the
validation split with the same gate and saved in `tissue_component_cutoffs.json`.
On Windows, install pydensecrf with
`conda install -c conda-forge pydensecrf`. To limit peak memory, test subjects
are processed one at a time and forest predictions are computed in chunks. The
training-voxel sampling is seeded (42), so repeated runs give identical results.

To compare Random Forest with ExtraTrees using the same training data and
simplified-CRF plus 25 mm³ component-removal post-processing, run:

```powershell
.\.venv\Scripts\python.exe compare_classifiers.py
```

The comparison writes per-subject metrics and summary files under
`mia-result\classifier-comparison`.

To compare 10-tree and 50-tree Random Forests with the same training data and
simplified-CRF plus 25 mm³ component-removal post-processing, run:

```powershell
.\.venv\Scripts\python.exe compare_forest_sizes.py
```

The comparison writes per-subject metrics and summary files under
`mia-result\forest-size-comparison`.

To compare Random Forest depth limits of 20, 25, 30, and 35 with 10 trees
and identical preprocessing and post-processing, run:

```powershell
.\.venv\Scripts\python.exe compare_forest_depths.py
```

This comparison fixes the training-sample shuffle seed at 42 and writes
per-subject metrics and model-specific summary files under
`mia-result\forest-depth-comparison`.

### Hybrid DenseCRF post-processing

`compare_hybrid_crf.py` trains one forest and compares these post-processing
arms on the same test subjects (paired Wilcoxon tests against the baseline +
25 mm³ cutoff):

| Arm | Suffix |
|---|---|
| simplified CRF (baseline) | `-PP` |
| baseline + 25 mm³ cutoff (reference) | `-PP-CC25` |
| baseline + 25 mm³ cutoff + 2 largest blobs (control) | `-PP-CC25-L2` |
| plain DenseCRF | `-DenseCRF` |
| hybrid: DenseCRF only for hippocampus, amygdala and thalamus | `-Hybrid` |
| hybrid + 25 mm³ cutoff | `-Hybrid-CC25` |
| hybrid + 25 mm³ cutoff + 2 largest blobs (final method) | `-Hybrid-CC25-L2` |
| hybrid + 25 mm³ cutoff + 2 largest blobs + hole filling | `-Hybrid-CC25-L2-Fill` |

The final method is also compared directly with the control arm, which isolates
the effect of DenseCRF. To run several seeds, combine them, and save images for
the first seed:

```powershell
.\.venv\Scripts\python.exe run_hybrid_seeds.py --seeds 1 2 3 --save_images --result_dir mia-result\hybrid-final
```

Every run writes `results.csv` (one row per subject, arm and tissue) and
`results_summary.csv` (mean and std per arm and tissue). This writes `hybrid_vs_cc25_all_seeds.csv` (every seed) and
`hybrid_seed_summary.csv` (mean ± std over seeds) in the result directory.
`--summary_only` rebuilds both files from existing seed folders. Use a new
`--result_dir` whenever the arms change. Presentation figures (slice overlays,
an amygdala error map and per-tissue box plots) are written to
`<result_dir>\figures` by:

```powershell
.\.venv\Scripts\python.exe plot_hybrid_figures.py --result_dir mia-result\hybrid-final
```

Result folders written before 7 Dec 2026 contained a `results_summary.csv` that
averaged over all arms together. `summarize_results.py` rewrites such files as
per-arm summaries (it was run once on all folders in `mia-result`):

```powershell
.\.venv\Scripts\python.exe summarize_results.py
```

----
