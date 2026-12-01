import sys
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4


PROJECTS_DIR = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PROJECTS_DIR.parent))

import numpy as np
import pandas as pd
import tensorflow as tf

from projects.nested_cv_ann import (
    CLASS_NAMES,
    CLASSES,
    FEATURE_NAMES,
    OOF_TEST_COUNT,
    RANDOM_STATE,
    make_features,
    predict,
    read_final_partition,
    read_outer_folds,
    score,
)
from projects.early_fusion.early_fusion import COLOR_ORDER


BASELINE = "+".join(COLOR_ORDER)
PREDICTION_KEYS = ["fold", "sample_id", "y_true"]


def feature_configurations():
    columns = {}
    for size in (len(COLOR_ORDER), 1, 2):
        for spaces in combinations(COLOR_ORDER, size):
            indices = [
                i for i, name in enumerate(FEATURE_NAMES)
                if name.split("_", 1)[0] in spaces
            ]
            columns["+".join(spaces)] = np.asarray(indices, dtype=np.intp)
    return columns


def read_baseline(folds):
    source = PROJECTS_DIR / "evaluasi" / "outputs" / "5_fold" / "predictions_oof.csv"
    predictions = pd.read_csv(source, usecols=[*PREDICTION_KEYS, "y_pred"])
    expected = pd.DataFrame([
        (fold, sample_id, path.parent.name)
        for fold, (_, _, _, test) in enumerate(folds, start=1)
        for sample_id, path in test.items()
    ], columns=PREDICTION_KEYS)
    expected = expected.sort_values(PREDICTION_KEYS, ignore_index=True)
    cases = predictions[PREDICTION_KEYS].sort_values(PREDICTION_KEYS, ignore_index=True)
    if not cases.equals(expected) or not set(predictions["y_pred"]) <= set(CLASSES):
        raise ValueError(f"{source}: citra uji, label, atau lipatan berbeda dari eksperimen.")
    return predictions.assign(configuration=BASELINE)


def train_variant(train, validation, columns):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(len(columns),)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(len(CLASSES), activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", mode="min", patience=5, restore_best_weights=True
    )
    history = pd.DataFrame(model.fit(
        train[0][:, columns], train[1],
        validation_data=(validation[0][:, columns], validation[1]),
        batch_size=32, epochs=50, shuffle=True,
        callbacks=[early_stopping], verbose=0,
    ).history)
    if not np.isfinite(history.to_numpy()).all():
        raise ValueError("Riwayat pelatihan memuat nilai tidak terbatas.")
    history.insert(0, "epoch", np.arange(1, len(history) + 1))
    return model, history


def summarize(predictions, columns_by_config):
    rows = []
    for configuration, columns in columns_by_config.items():
        group = predictions.loc[predictions["configuration"] == configuration]
        actual = pd.Categorical(group["y_true"], categories=CLASSES).codes
        predicted = pd.Categorical(group["y_pred"], categories=CLASSES).codes
        rows.append({
            "configuration": configuration,
            "feature_count": len(columns),
            "test_count": len(group),
            **score(actual, predicted),
        })
    summary = pd.DataFrame(rows)
    reference_f1 = summary.loc[summary["configuration"] == BASELINE, "f1_macro"].iat[0]
    summary["delta_f1_vs_full_pp"] = 100 * (summary["f1_macro"] - reference_f1)
    return summary


def run_ablation(output):
    folds = read_outer_folds()
    baseline = read_baseline(folds)
    columns_by_config = feature_configurations()
    tf.config.experimental.enable_op_determinism()
    fold_scores, predictions_by_fold = [], []
    for fold, (scenario, train_paths, val_paths, test_paths) in enumerate(folds, start=1):
        train = read_final_partition(scenario, "train", train_paths)
        validation = read_final_partition(scenario, "validation", val_paths)
        test_x, test_y = make_features(list(test_paths.values()))
        fold_predictions = [baseline.loc[baseline["fold"] == fold]]
        test_cases = pd.DataFrame({
            "fold": fold,
            "sample_id": list(test_paths),
            "y_true": CLASS_NAMES[test_y],
        })
        for configuration, columns in columns_by_config.items():
            if configuration == BASELINE:
                continue
            print(f"Fold {fold}/{len(folds)} | {configuration} | {len(columns)} fitur", flush=True)
            model, history = train_variant(train, validation, columns)
            predicted = predict(model, test_x[:, columns])
            fold_predictions.append(test_cases.assign(
                y_pred=CLASS_NAMES[predicted], configuration=configuration
            ))
            folder = output / configuration / f"fold_{fold}"
            folder.mkdir(parents=True)
            model.save(folder / "model.keras")
            history.to_csv(folder / "training_history.csv", index=False)

        predictions = pd.concat(fold_predictions, ignore_index=True)
        fold_scores.append(summarize(predictions, columns_by_config).assign(fold=fold))
        predictions_by_fold.append(predictions)

    oof = pd.concat(predictions_by_fold, ignore_index=True)
    if (
        not oof.groupby("configuration")["sample_id"].size().eq(OOF_TEST_COUNT).all()
        or oof.duplicated(["configuration", "sample_id"]).any()
    ):
        raise ValueError("Setiap konfigurasi harus memuat satu prediksi OOF per citra.")
    summary = summarize(oof, columns_by_config)
    summary.to_csv(output / "metrics_oof.csv", index=False)
    pd.concat(fold_scores, ignore_index=True).to_csv(output / "metrics_per_fold.csv", index=False)
    oof.to_csv(output / "predictions_oof.csv", index=False)
    print(summary.to_string(index=False), flush=True)


def main():
    output_root = PROJECTS_DIR / "outputs_ablasi_warna"
    output_root.mkdir(exist_ok=True)
    destination = output_root / f"run_{uuid4().hex[:12]}"
    with TemporaryDirectory(dir=output_root, prefix=".ablasi_") as directory:
        staged = Path(directory) / "results"
        staged.mkdir()
        run_ablation(staged)
        staged.rename(destination)
    print(f"Hasil ablasi warna: {destination}")


if __name__ == "__main__":
    main()
