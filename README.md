# Crop Pest Image Classification

**Live dashboard:** https://tangleddaunt.github.io/ML_PROJECT/

A reproducible classical machine-learning project for a 12-category crop-pest image dataset. Training exports measured results and artifacts; no example metrics or predictions are bundled.

## Dataset structure found here

The supplied images are nested at `data/archive/<category>/<image>`: 5,494 image files in 12 category folders. Folder names are used as labels as-is; the existing `catterpillar` folder spelling is intentionally preserved. Source images have varying dimensions (303 unique sizes); training resizes them for descriptors and the export reports observed dimensions. `data/` is excluded from Git, so the public repository contains code and documentation, not the image dataset.

## Train in Google Colab

1. Open [`colab/crop_pest_training.ipynb`](colab/crop_pest_training.ipynb) in Colab (for example, open the repository in GitHub and choose **Open in Colab**, or upload the notebook).
2. Upload this project folder as a ZIP to Google Drive at `MyDrive/CropPestProject`, or upload the project ZIP when the notebook asks. The archive must include `shared/train.py` and `shared/features.py`.
3. Put your extracted dataset under `MyDrive/CropPestProject/data/`, or let Colab prompt for a dataset ZIP. The notebook scans for image-containing category folders instead of relying on a fixed archive nesting or a hard-coded class list. You can set `DATA_DIR` directly in the notebook if needed.
4. Run all cells. The notebook reports the detected category counts, extracts descriptors, chooses parameters using validation macro F1, refits on train + validation, and evaluates on the held-out test split. Seed `42` is used by default.
5. Outputs are saved under `MyDrive/CropPestProject/output/`:
   - `dashboard_data.json`: actual metrics, split counts, confusion matrices, per-category metrics, tree feature importance, and dimensions. Embedded dataset thumbnails are intentionally excluded.
   - `models/{svm,random_forest,knn,decision_tree}.joblib`: fitted pipelines.
   - `label_mapping.json` and `features.py`: class mapping and reusable processing source.

For local prediction, copy the output `models/` folder and `label_mapping.json` into the repository's `artifacts/` directory. Generated output and model artifacts are ignored by Git.

## Optional image prediction API

The API is available only after training artifacts have been copied to `artifacts/models/` and `artifacts/label_mapping.json`.

```bash
python3 -m pip install -r shared/requirements.txt -r backend/requirements.txt
uvicorn backend.main:app --reload
```

The API applies the exact same `shared/features.py` processing used to construct training vectors. A model output is educational only, not a verified diagnosis or pesticide/treatment recommendation.

## Dataset preparation and descriptors

Images are decoded and resized to 128 × 128. Descriptors comprise normalized HSV histograms and RGB means/standard deviations (color); GLCM properties and a uniform LBP histogram (texture); and Otsu-threshold contour geometry plus Hu moments (shape). The shape features approximate a foreground from each image and are not based on manually annotated pest masks.

The default split is stratified 70/15/15 for train/validation/test. SVM and KNN use a `StandardScaler` fitted inside their training pipelines. Each model's listed candidates are selected on validation macro F1; final metrics are calculated on the untouched test split. The saved training time includes candidate validation fits and the final train + validation refit. Random Forest and Decision Tree expose native feature importances; SVM and KNN do not.

Local training is also available:

```bash
python3 -m pip install -r shared/requirements.txt
python3 shared/train.py --data data --output artifacts --seed 42
```

## Metrics export schema (version 1)

`artifacts/dashboard_data.json` is written by `shared/train.py` and contains:

- `dataset`: image/category counts, source-dimension summary, and split sizes/seed.
- `preparation`: preprocessing notes, descriptor counts/groups/names, and model-selection protocol.
- `models`: test accuracy, macro precision/recall/F1, training time, selected parameters, confusion matrix, per-category metrics, and feature importance (`null` for models without native importances).
- `prediction`: artifact/service requirements.

## Checks

```bash
python3 -m unittest discover -s tests
```
