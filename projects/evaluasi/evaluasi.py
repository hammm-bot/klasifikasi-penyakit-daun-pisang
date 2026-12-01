import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib.figure import Figure
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from tensorflow.io import gfile

from projects.early_fusion.early_fusion import FEATURE_NAMES, fuse_histograms
from projects.ekstraksi_fitur.ekstraksi_fitur import extract_histograms
from projects.preprocessing.clahe.clahe import improve_lighting
from projects.preprocessing.konversi_ruang_warna.konversi_ruang_warna import convert_colors
from projects.preprocessing.median_filter.median_filter import median_filter
from projects.preprocessing.utilitas import CLASSES, PROJECTS_DIR, list_images, read_image, write_outputs


TEST_DIR = gfile.join(PROJECTS_DIR, "pembagian_dataset", "outputs")
MODEL_DIR = gfile.join(PROJECTS_DIR, "klasifikasi", "outputs")
HOLDOUT_TEST_COUNT = 179
FOLD_TEST_COUNTS = (180, 180, 179, 179, 179)
OOF_TEST_COUNT = 897
METRIC_TITLES = {
    "accuracy": "Accuracy",
    "precision_macro": "Precision makro",
    "recall_macro": "Recall makro",
    "f1_macro": "F1-score makro",
}


def evaluate_split(scenario, expected_count):
    test_root = gfile.join(TEST_DIR, scenario, "test")
    samples = []
    for label in CLASSES:
        folder = gfile.join(test_root, label)
        samples.extend((label, name, gfile.join(folder, name)) for name in list_images(folder))

    sample_ids = [f"{label}/{name.rsplit('.', 1)[0]}" for label, name, _ in samples]
    if len(samples) != expected_count or len(set(sample_ids)) != expected_count:
        raise ValueError(f"{scenario}: seharusnya ada {expected_count} ID unik pada set test.")

    rows = []
    for _, _, path in samples:
        image = read_image(path, cv2.IMREAD_COLOR)
        rgb, hsv, cielab = convert_colors(improve_lighting(median_filter(image)))
        histograms = extract_histograms({"rgb": rgb, "hsv": hsv, "cielab": cielab})
        rows.append(fuse_histograms(histograms))
    features = np.stack(rows).astype(np.float32)

    model_path = gfile.join(MODEL_DIR, scenario, "model.keras")
    model = tf.keras.models.load_model(model_path, compile=False)
    if model.input_shape[-1] != len(FEATURE_NAMES) or model.output_shape[-1] != len(CLASSES):
        raise ValueError(f"{model_path}: model harus menerima 288 fitur dan menghasilkan empat kelas.")
    probabilities = model(features, training=False).numpy()
    if probabilities.shape != (expected_count, len(CLASSES)) or not np.isfinite(probabilities).all():
        raise ValueError(f"{model_path}: bentuk atau nilai probabilitas tidak valid.")
    if not np.allclose(probabilities.sum(axis=1), 1.0) or np.any(probabilities < 0):
        raise ValueError(f"{model_path}: output model bukan distribusi probabilitas yang valid.")

    predictions = pd.DataFrame({
        "sample_id": sample_ids,
        "source": [name for _, name, _ in samples],
        "y_true": [label for label, _, _ in samples],
        "y_pred": np.asarray(CLASSES)[np.argmax(probabilities, axis=1)],
    })
    for index, label in enumerate(CLASSES):
        predictions[f"probability_{label}"] = probabilities[:, index]
    print(f"{scenario}: {len(predictions)} citra test diprediksi")
    return predictions


def save_preview(path, title, total, matrix, metrics):
    figure = Figure(figsize=(10, 4.8), facecolor="white", layout="constrained")
    figure.suptitle(f"{title}\n{total} citra test original", fontsize=15, fontweight="bold")
    matrix_axes, table_axes = figure.subplots(1, 2, gridspec_kw={"width_ratios": (1.3, 1)})
    image = matrix_axes.imshow(matrix, cmap="Blues", vmin=0)
    figure.colorbar(image, ax=matrix_axes, fraction=0.046, pad=0.04)
    labels = [label.title() for label in CLASSES]
    matrix_axes.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    matrix_axes.set_yticks(range(len(labels)), labels)
    matrix_axes.set_xlabel("Kelas prediksi")
    matrix_axes.set_ylabel("Kelas aktual")
    threshold = matrix.max() / 2
    for (row, column), value in np.ndenumerate(matrix):
        color = "white" if value > threshold else "#18283b"
        matrix_axes.text(column, row, str(value), ha="center", va="center", color=color, fontweight="bold")

    table_axes.set_axis_off()
    table_rows = [
        (name, f"{100 * metrics[key]:.2f}%".replace(".", ","))
        for key, name in METRIC_TITLES.items()
    ]
    table = table_axes.table(
        cellText=table_rows, colLabels=("Metrik", "Nilai"),
        colWidths=(0.67, 0.33), cellLoc="center", loc="center",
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


def save_results(output, scenario, predictions, title, suffix=""):
    actual = predictions["y_true"]
    predicted = predictions["y_pred"]
    macro = {"labels": CLASSES, "average": "macro", "zero_division": 0}
    metrics = {
        "accuracy": accuracy_score(actual, predicted),
        "precision_macro": precision_score(actual, predicted, **macro),
        "recall_macro": recall_score(actual, predicted, **macro),
        "f1_macro": f1_score(actual, predicted, **macro),
    }
    matrix = confusion_matrix(actual, predicted, labels=CLASSES)

    folder = gfile.join(output, scenario)
    gfile.makedirs(folder)
    predictions.to_csv(gfile.join(folder, f"predictions{suffix}.csv"), index=False)
    pd.DataFrame([metrics]).to_csv(gfile.join(folder, f"metrics{suffix}.csv"), index=False)
    preview_dir = gfile.join(output, "previews")
    gfile.makedirs(preview_dir)
    save_preview(gfile.join(preview_dir, f"confusion_matrix_{scenario}.png"), title, len(predictions), matrix, metrics)


def build_outputs(output):
    holdout = evaluate_split("holdout", HOLDOUT_TEST_COUNT)
    save_results(output, "holdout", holdout, "Confusion Matrix Holdout 80:20")

    fold_predictions = []
    for fold, expected_count in enumerate(FOLD_TEST_COUNTS, start=1):
        predictions = evaluate_split(f"5_fold/fold_{fold}", expected_count)
        predictions.insert(0, "fold", fold)
        fold_predictions.append(predictions)

    out_of_fold = pd.concat(fold_predictions, ignore_index=True)
    if len(out_of_fold) != OOF_TEST_COUNT or not out_of_fold["sample_id"].is_unique:
        raise ValueError(f"Hasil OOF harus berisi {OOF_TEST_COUNT} prediksi dengan ID citra unik.")
    save_results(output, "5_fold", out_of_fold, "Confusion Matrix Stratified 5-Fold (OOF)", suffix="_oof")


if __name__ == "__main__":
    write_outputs(__file__, build_outputs)
