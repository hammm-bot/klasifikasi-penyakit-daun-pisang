import cv2
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tensorflow.io import gfile

from projects.early_fusion.early_fusion import FEATURE_NAMES, fuse_histograms
from projects.ekstraksi_fitur.ekstraksi_fitur import SAMPLES_PER_CLASS, extract_histograms
from projects.evaluasi.evaluasi import (
    FOLD_TEST_COUNTS,
    HOLDOUT_TEST_COUNT,
    METRIC_TITLES,
    OOF_TEST_COUNT,
    TEST_DIR,
)
from projects.preprocessing.clahe.clahe import improve_lighting
from projects.preprocessing.konversi_ruang_warna.konversi_ruang_warna import convert_colors
from projects.preprocessing.median_filter.median_filter import median_filter
from projects.preprocessing.utilitas import CLASSES, PROJECTS_DIR, SCENARIOS, list_images, read_image, write_outputs


TRAIN_DIR = gfile.join(PROJECTS_DIR, "early_fusion", "outputs")
ANN_EVALUATION_DIR = gfile.join(PROJECTS_DIR, "evaluasi", "outputs")


def train_svm(scenario):
    train_path = gfile.join(TRAIN_DIR, scenario, "train", "fused_features.npz")
    with np.load(train_path, allow_pickle=False) as data:
        features = data["features"]
        labels = data["label"]
        if not np.array_equal(data["feature_names"], FEATURE_NAMES):
            raise ValueError(f"{train_path}: nama atau urutan fitur early fusion tidak sesuai.")

    sample_count = len(CLASSES) * SAMPLES_PER_CLASS
    if features.shape != (sample_count, len(FEATURE_NAMES)) or labels.shape != (sample_count,):
        raise ValueError(f"{train_path}: ukuran matriks fitur atau label train tidak sesuai.")
    if features.dtype.kind not in "fiu" or not np.isfinite(features).all():
        raise ValueError(f"{train_path}: fitur train harus berisi nilai numerik yang terbatas.")
    classes, counts = np.unique(labels, return_counts=True)
    if set(classes) != set(CLASSES) or not np.all(counts == SAMPLES_PER_CLASS):
        raise ValueError(f"{train_path}: setiap kelas harus memiliki {SAMPLES_PER_CLASS} sampel train.")

    model = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=1.0, gamma="scale", decision_function_shape="ovr"),
    )
    model.fit(features.astype(np.float32), labels)
    print(f"{scenario}: SVM dilatih dari {sample_count} sampel early fusion")
    return model


def evaluate_svm(model, scenario, expected_count):
    test_root = gfile.join(TEST_DIR, scenario, "test")
    features = []
    sample_ids, sources, actual_labels = [], [], []
    for label in CLASSES:
        folder = gfile.join(test_root, label)
        for name in list_images(folder):
            image = read_image(gfile.join(folder, name), cv2.IMREAD_COLOR)
            rgb, hsv, cielab = convert_colors(improve_lighting(median_filter(image)))
            histograms = extract_histograms({"rgb": rgb, "hsv": hsv, "cielab": cielab})
            features.append(fuse_histograms(histograms))
            sample_ids.append(f"{label}/{name.rsplit('.', 1)[0]}")
            sources.append(name)
            actual_labels.append(label)

    if len(features) != expected_count or len(set(sample_ids)) != expected_count:
        raise ValueError(f"{scenario}: seharusnya ada {expected_count} ID unik pada set test.")
    predicted = model.predict(np.stack(features).astype(np.float32))
    print(f"{scenario}: {len(predicted)} citra test diprediksi")
    return pd.DataFrame({
        "sample_id": sample_ids,
        "source": sources,
        "y_true": actual_labels,
        "y_pred": predicted,
    })


def read_ann_metrics(scenario, suffix, predictions):
    folder = gfile.join(ANN_EVALUATION_DIR, scenario)
    predictions_path = gfile.join(folder, f"predictions{suffix}.csv")
    metrics_path = gfile.join(folder, f"metrics{suffix}.csv")
    if not gfile.exists(predictions_path) or not gfile.exists(metrics_path):
        print(f"{scenario}: CSV evaluasi ANN belum tersedia untuk perbandingan.")
        return None

    keys = ["sample_id", "y_true"]
    if suffix:
        keys.append("fold")
    ann_cases = pd.read_csv(predictions_path, usecols=keys)[keys].sort_values("sample_id", ignore_index=True)
    svm_cases = predictions[keys].sort_values("sample_id", ignore_index=True)
    if not ann_cases.equals(svm_cases):
        print(f"{scenario}: perbandingan ANN–SVM dilewati karena ID, label, atau fold test berbeda.")
        return None
    return pd.read_csv(metrics_path).iloc[0][list(METRIC_TITLES)].to_dict()


def save_preview(path, title, total, matrix, scores):
    figure = Figure(figsize=(11, 4.8), facecolor="white", layout="constrained")
    figure.suptitle(f"{title}\n{total} citra test original", fontsize=15, fontweight="bold")
    matrix_axes, table_axes = figure.subplots(1, 2, gridspec_kw={"width_ratios": (1.2, 1)})
    image = matrix_axes.imshow(matrix, cmap="Blues", vmin=0)
    figure.colorbar(image, ax=matrix_axes, fraction=0.046, pad=0.04)
    labels = [label.title() for label in CLASSES]
    matrix_axes.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    matrix_axes.set_yticks(range(len(labels)), labels)
    matrix_axes.set_xlabel("Kelas prediksi")
    matrix_axes.set_ylabel("Kelas aktual")
    matrix_axes.set_title("Confusion Matrix SVM RBF + StandardScaler", fontsize=11)
    threshold = matrix.max() / 2
    for (row, column), value in np.ndenumerate(matrix):
        color = "white" if value > threshold else "#18283b"
        matrix_axes.text(column, row, str(value), ha="center", va="center", color=color, fontweight="bold")

    table_axes.set_axis_off()
    table_rows = [
        [name, *(f"{100 * metrics[key]:.2f}%".replace(".", ",") for metrics in scores.values())]
        for key, name in METRIC_TITLES.items()
    ]
    table = table_axes.table(
        cellText=table_rows, colLabels=["Metrik", *scores],
        colWidths=[0.52] + [0.48 / len(scores)] * len(scores), cellLoc="center", loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#dae3ea")
        if row == 0:
            cell.set_facecolor("#23364d")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#f0f4f7" if row % 2 else "white")
    figure.savefig(path, dpi=300)


def save_evaluation(output, scenario, predictions, title, suffix=""):
    actual = predictions["y_true"]
    predicted = predictions["y_pred"]
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, labels=CLASSES, average="macro", zero_division=0,
    )
    svm_metrics = {
        "accuracy": accuracy_score(actual, predicted),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }
    ann_metrics = read_ann_metrics(scenario, suffix, predictions)
    scores = {"ANN": ann_metrics} if ann_metrics is not None else {}
    scores["SVM"] = svm_metrics

    folder = gfile.join(output, scenario)
    gfile.makedirs(folder)
    predictions.to_csv(gfile.join(folder, f"predictions{suffix}.csv"), index=False)
    pd.DataFrame([svm_metrics]).to_csv(gfile.join(folder, f"metrics{suffix}.csv"), index=False)

    preview_dir = gfile.join(output, "previews")
    gfile.makedirs(preview_dir)
    matrix = confusion_matrix(actual, predicted, labels=CLASSES)
    preview_path = gfile.join(preview_dir, f"confusion_matrix_{scenario}.png")
    save_preview(preview_path, title, len(predictions), matrix, scores)
    return [
        {"scenario": scenario + suffix, "method": method, "test_count": len(predictions), **metrics}
        for method, metrics in scores.items()
    ]


def build_outputs(output):
    models = {scenario: train_svm(scenario) for scenario in SCENARIOS}
    holdout = evaluate_svm(models["holdout"], "holdout", HOLDOUT_TEST_COUNT)
    rows = save_evaluation(output, "holdout", holdout, "Evaluasi Holdout")

    folds = []
    for fold, expected_count in enumerate(FOLD_TEST_COUNTS, start=1):
        scenario = f"5_fold/fold_{fold}"
        predictions = evaluate_svm(models[scenario], scenario, expected_count)
        predictions.insert(0, "fold", fold)
        folds.append(predictions)

    out_of_fold = pd.concat(folds, ignore_index=True)
    if len(out_of_fold) != OOF_TEST_COUNT or not out_of_fold["sample_id"].is_unique:
        raise ValueError(f"Hasil OOF harus berisi {OOF_TEST_COUNT} prediksi dengan ID citra unik.")
    rows.extend(save_evaluation(output, "5_fold", out_of_fold, "Evaluasi Stratified 5-Fold (OOF)", suffix="_oof"))
    comparison = pd.DataFrame(rows)
    comparison.to_csv(gfile.join(output, "perbandingan_metrik.csv"), index=False)
    print(comparison.to_string(index=False, float_format=lambda value: f"{100 * value:.2f}%"))


if __name__ == "__main__":
    write_outputs(__file__, build_outputs)
