"""Dataset discovery, reproducible training, evaluation, and dashboard export."""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import time
from collections import Counter
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    recall_score,
    precision_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

if __package__:
    from .features import extract_features_from_path, feature_names
else:
    from features import extract_features_from_path, feature_names

SEED = 42
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MODEL_SPECS = {
    "SVM": ("svm", [("rbf", 1.0), ("rbf", 10.0), ("linear", 1.0)]),
    "Random Forest": ("random_forest", [(200, None), (300, 20)]),
    "KNN": ("knn", [(5, "distance"), (9, "distance"), (13, "uniform")]),
    "Decision Tree": ("decision_tree", [("gini", None), ("entropy", 20)]),
}


def discover_images(data_dir: Path) -> dict[str, list[Path]]:
    """Find leaf-style class directories regardless of their enclosing folder names."""
    categories: dict[str, list[Path]] = {}
    for folder in sorted(path for path in data_dir.rglob("*") if path.is_dir()):
        images = sorted(
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if images:
            categories.setdefault(folder.name, []).extend(images)
    categories = {
        label: sorted(paths)
        for label, paths in categories.items()
        if not label.startswith(".")
    }
    if len(categories) < 2:
        raise ValueError(
            f"Found {len(categories)} image-containing label folders in {data_dir}. "
            "Expected one folder per category, with images directly inside each folder."
        )
    too_small = {label: len(paths) for label, paths in categories.items() if len(paths) < 8}
    if too_small:
        raise ValueError(f"Each category needs at least 8 images for stratified splits and KNN: {too_small}")
    return categories


def build_estimator(name: str, params: tuple, seed: int) -> Pipeline:
    if name == "SVM":
        kernel, c_value = params
        model = SVC(kernel=kernel, C=c_value, probability=True, random_state=seed)
        return Pipeline([("scale", StandardScaler()), ("model", model)])
    if name == "Random Forest":
        trees, max_depth = params
        model = RandomForestClassifier(
            n_estimators=trees,
            max_depth=max_depth,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
        return Pipeline([("model", model)])
    if name == "KNN":
        neighbors, weights = params
        model = KNeighborsClassifier(n_neighbors=neighbors, weights=weights, n_jobs=-1)
        return Pipeline([("scale", StandardScaler()), ("model", model)])
    criterion, max_depth = params
    model = DecisionTreeClassifier(
        criterion=criterion, max_depth=max_depth, class_weight="balanced", random_state=seed
    )
    return Pipeline([("model", model)])


def describe_params(name: str, params: tuple) -> dict:
    if name == "SVM":
        return {"kernel": params[0], "C": params[1]}
    if name == "Random Forest":
        return {"n_estimators": params[0], "max_depth": params[1]}
    if name == "KNN":
        return {"n_neighbors": params[0], "weights": params[1]}
    return {"criterion": params[0], "max_depth": params[1]}


def thumbnail_data_url(path: Path) -> str:
    with Image.open(path) as image:
        image.thumbnail((360, 240))
        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")
        from io import BytesIO

        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=78)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def run_training(data_dir: Path, output_dir: Path, seed: int = SEED) -> Path:
    data_dir, output_dir = data_dir.resolve(), output_dir.resolve()
    categories = discover_images(data_dir)
    labels = sorted(categories)
    paths = [path for label in labels for path in categories[label]]
    targets = [label for label in labels for _ in categories[label]]

    print(f"Discovered {len(paths)} images across {len(labels)} categories.")
    print("Extracting color, texture, and shape descriptors...")
    feature_rows = []
    valid_paths, valid_targets = [], []
    for index, (path, label) in enumerate(zip(paths, targets), start=1):
        try:
            feature_rows.append(extract_features_from_path(path))
            valid_paths.append(path)
            valid_targets.append(label)
        except (ValueError, cv2.error) as error:
            print(f"Skipping unreadable image {path}: {error}")
        if index % 500 == 0 or index == len(paths):
            print(f"  processed {index}/{len(paths)}")

    counts = Counter(valid_targets)
    if len(counts) != len(labels) or min(counts.values(), default=0) < 3:
        raise ValueError("Unreadable images left a category with fewer than 3 usable images.")
    x = np.vstack(feature_rows)
    y = np.asarray(valid_targets)
    indices = np.arange(len(y))
    train_val_idx, test_idx = train_test_split(
        indices, test_size=0.15, random_state=seed, stratify=y
    )
    train_idx, validation_idx = train_test_split(
        train_val_idx,
        test_size=(0.15 / 0.85),
        random_state=seed,
        stratify=y[train_val_idx],
    )
    fit_idx = np.concatenate([train_idx, validation_idx])
    class_names = sorted(set(y))
    feature_labels = feature_names()

    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_results = {}
    dashboard_models = {}

    for name, (artifact_name, candidates) in MODEL_SPECS.items():
        best_score, best_params = -1.0, None
        started = time.perf_counter()
        for params in candidates:
            candidate = build_estimator(name, params, seed)
            candidate.fit(x[train_idx], y[train_idx])
            validation_prediction = candidate.predict(x[validation_idx])
            score = f1_score(y[validation_idx], validation_prediction, average="macro", zero_division=0)
            if score > best_score:
                best_score, best_params = score, params

        final_model = build_estimator(name, best_params, seed)
        final_model.fit(x[fit_idx], y[fit_idx])
        training_seconds = time.perf_counter() - started
        prediction = final_model.predict(x[test_idx])
        precision, recall, f1, support = precision_recall_fscore_support(
            y[test_idx], prediction, labels=class_names, zero_division=0
        )
        matrix = confusion_matrix(y[test_idx], prediction, labels=class_names)
        importance = None
        fitted_estimator = final_model.named_steps["model"]
        if hasattr(fitted_estimator, "feature_importances_"):
            scores = fitted_estimator.feature_importances_
            top = np.argsort(scores)[::-1][:20]
            importance = [
                {"feature": feature_labels[index], "importance": float(scores[index])}
                for index in top
            ]

        model_results[name] = {
            "accuracy": float(accuracy_score(y[test_idx], prediction)),
            "precision": float(precision_score(y[test_idx], prediction, average="macro", zero_division=0)),
            "recall": float(recall_score(y[test_idx], prediction, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y[test_idx], prediction, average="macro", zero_division=0)),
            "training_time_seconds": float(training_seconds),
            "validation_macro_f1": float(best_score),
            "best_params": describe_params(name, best_params),
        }
        dashboard_models[name] = {
            **model_results[name],
            "confusion_matrix": matrix.tolist(),
            "per_category": {
                category: {
                    "precision": float(precision[index]),
                    "recall": float(recall[index]),
                    "f1": float(f1[index]),
                    "support": int(support[index]),
                }
                for index, category in enumerate(class_names)
            },
            "feature_importance": importance,
        }
        joblib.dump(final_model, model_dir / f"{artifact_name}.joblib")
        print(f"{name}: test macro F1={model_results[name]['macro_f1']:.4f}")

    dimensions = Counter()
    for path in valid_paths:
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if image is not None:
            dimensions[f"{image.shape[1]}x{image.shape[0]}"] += 1
    sample_images = []
    for category in class_names:
        sample_path = next(path for path, label in zip(valid_paths, valid_targets) if label == category)
        sample_images.append(
            {
                "category": category,
                "image": thumbnail_data_url(sample_path),
                "source": sample_path.name,
            }
        )

    groups = {
        "Color": [name for name in feature_labels if name.startswith(("hsv_", "rgb_"))],
        "Texture": [name for name in feature_labels if name.startswith(("glcm_", "lbp_"))],
        "Shape": [name for name in feature_labels if name.startswith("shape_")],
    }
    payload = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": {
            "image_count": len(valid_paths),
            "category_count": len(class_names),
            "category_counts": dict(sorted(Counter(valid_targets).items())),
            "dimensions": {
                "unique_count": len(dimensions),
                "most_common": [
                    {"size": size, "count": count} for size, count in dimensions.most_common(10)
                ],
            },
            "splits": {
                "train": int(len(train_idx)),
                "validation": int(len(validation_idx)),
                "test": int(len(test_idx)),
                "seed": seed,
                "strategy": "Stratified 70/15/15 split; validation selects hyperparameters, test is held out.",
            },
        },
        "preparation": {
            "resize": "128 × 128 pixels",
            "color": "RGB channel means and standard deviations; normalized 8-bin HSV histograms for hue, saturation, and value.",
            "texture": "Gray-level co-occurrence matrix (contrast, dissimilarity, homogeneity, energy, correlation at two distances and four angles); uniform local binary pattern histogram.",
            "shape": "Otsu threshold foreground approximation; area, perimeter, aspect ratio, circularity, solidity, and seven log-transformed Hu moments.",
            "feature_count": len(feature_labels),
            "feature_groups": {key: len(value) for key, value in groups.items()},
            "feature_names": feature_labels,
            "scaling": "StandardScaler is fitted within SVM and KNN pipelines on training data only.",
            "model_selection": "Candidate parameters are selected by validation macro F1. Final models are refit on train + validation and evaluated once on the held-out test split.",
            "seed": seed,
        },
        "models": dashboard_models,
        "samples": sample_images,
        "prediction": {
            "available": True,
            "service": "FastAPI backend; requires the exported model files and label_mapping.json.",
            "model_names": list(MODEL_SPECS),
        },
    }
    dashboard_path = output_dir / "dashboard_data.json"
    dashboard_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (output_dir / "label_mapping.json").write_text(
        json.dumps({"classes": class_names, "label_to_index": {label: i for i, label in enumerate(class_names)}}, indent=2),
        encoding="utf-8",
    )
    shutil.copy(Path(__file__).with_name("features.py"), output_dir / "features.py")
    print(f"Dashboard data and model artifacts saved in {output_dir}")
    return dashboard_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Root folder containing category folders")
    parser.add_argument("--output", type=Path, default=Path("artifacts"), help="Artifact output directory")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_training(args.data, args.output, args.seed)


if __name__ == "__main__":
    main()
