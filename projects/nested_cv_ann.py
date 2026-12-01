import sys
from itertools import product
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4


PROJECTS_DIR = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PROJECTS_DIR.parent))

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

from projects.augmentasi.augmentasi import TARGET_PER_CLASS, augment_class
from projects.early_fusion.early_fusion import FEATURE_NAMES, fuse_histograms
from projects.ekstraksi_fitur.ekstraksi_fitur import extract_histograms
from projects.evaluasi.evaluasi import FOLD_TEST_COUNTS, OOF_TEST_COUNT, TEST_DIR
from projects.klasifikasi.klasifikasi import INPUT_DIR, RANDOM_STATE, read_partition
from projects.preprocessing.clahe.clahe import improve_lighting
from projects.preprocessing.konversi_ruang_warna.konversi_ruang_warna import convert_colors
from projects.preprocessing.median_filter.median_filter import median_filter
from projects.preprocessing.utilitas import CLASSES, list_images, read_image


INNER_FOLDS = 3
ARCHITECTURES = ((128, 64), (64, 32))
LEARNING_RATES = (0.001, 0.0005)
CANDIDATES = tuple(product(ARCHITECTURES, LEARNING_RATES))
CLASS_NAMES = np.asarray(CLASSES)


def partition_paths(folder):
    return {
        f"{label}/{Path(name).stem}": folder / label / name
        for label in CLASSES
        for name in list_images(str(folder / label))
    }


def read_outer_folds():
    folds = []
    all_test_ids = set()
    for outer_fold, expected in enumerate(FOLD_TEST_COUNTS, start=1):
        scenario = f"5_fold/fold_{outer_fold}"
        root = Path(TEST_DIR) / scenario
        train = partition_paths(root / "train")
        validation = partition_paths(root / "validation")
        test = partition_paths(root / "test")
        if len(test) != expected or len(train) + len(validation) + len(test) != OOF_TEST_COUNT:
            raise ValueError(f"{scenario}: jumlah citra tidak sesuai dengan pembagian acuan.")
        if train.keys() & validation.keys() or (train.keys() | validation.keys()) & test.keys():
            raise ValueError(f"{scenario}: ID citra tumpang tindih antarpartisi.")
        if all_test_ids & test.keys():
            raise ValueError(f"{scenario}: ID citra uji muncul pada lebih dari satu lipatan luar.")
        all_test_ids.update(test)
        folds.append((scenario, train, validation, test))

    if len(all_test_ids) != OOF_TEST_COUNT:
        raise ValueError("Gabungan lipatan uji luar tidak memuat seluruh citra acuan.")
    for scenario, train, validation, test in folds:
        if train.keys() | validation.keys() | test.keys() != all_test_ids:
            raise ValueError(f"{scenario}: kumpulan ID berbeda dari keseluruhan data acuan.")
    return folds


def make_features(paths):
    features = []
    for path in paths:
        image = read_image(str(path), cv2.IMREAD_COLOR)
        corrected = improve_lighting(median_filter(image))
        rgb, hsv, cielab = convert_colors(corrected)
        histograms = extract_histograms({"rgb": rgb, "hsv": hsv, "cielab": cielab})
        features.append(fuse_histograms(histograms))
    targets = np.array([CLASSES.index(path.parent.name) for path in paths], dtype=np.int32)
    return np.asarray(features, dtype=np.float32), targets


def inner_training_features(paths, work_root):
    rng = np.random.default_rng(RANDOM_STATE)
    with TemporaryDirectory(dir=work_root, prefix="inner_") as directory:
        work = Path(directory)
        for label in CLASSES:
            source = work / "originals" / label
            source.mkdir(parents=True)
            for path in paths:
                if path.parent.name == label:
                    copyfile(path, source / path.name)
            augment_class(str(source), str(work / "augmented" / label), rng)
        augmented = partition_paths(work / "augmented")
        features, targets = make_features(list(augmented.values()))
    if not np.all(np.bincount(targets, minlength=len(CLASSES)) == TARGET_PER_CLASS):
        raise ValueError("Jumlah citra latih hasil augmentasi per kelas tidak sesuai.")
    return features, targets


def fit_ann(train, validation, candidate):
    layers, learning_rate = candidate
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(len(FEATURE_NAMES),)),
        tf.keras.layers.Dense(layers[0], activation="relu"),
        tf.keras.layers.Dense(layers[1], activation="relu"),
        tf.keras.layers.Dense(len(CLASSES), activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", mode="min", patience=5, restore_best_weights=True
    )
    history = pd.DataFrame(model.fit(
        *train, validation_data=validation, batch_size=32, epochs=50, shuffle=True,
        callbacks=[early_stopping], verbose=0,
    ).history)
    if not np.isfinite(history.to_numpy()).all():
        raise ValueError("Riwayat pelatihan memuat nilai tidak terbatas.")
    history.insert(0, "epoch", np.arange(1, len(history) + 1))
    return model, history


def predict(model, features):
    probabilities = model(features, training=False).numpy()
    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilitas prediksi memuat nilai tidak terbatas.")
    return probabilities.argmax(axis=1)


def score(actual, predicted):
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, labels=np.arange(len(CLASSES)), average="macro", zero_division=0
    )
    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }


def select_candidate(paths, outer_fold, work_root):
    paths = np.asarray(paths, dtype=object)
    labels = [path.parent.name for path in paths]
    splitter = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for inner_fold, (train_indices, val_indices) in enumerate(splitter.split(paths, labels), start=1):
        train = inner_training_features(paths[train_indices], work_root)
        validation = make_features(paths[val_indices])
        for candidate_id, candidate in enumerate(CANDIDATES, start=1):
            print(
                f"Fold luar {outer_fold}/{len(FOLD_TEST_COUNTS)} | "
                f"fold dalam {inner_fold}/{INNER_FOLDS} | kandidat {candidate_id}/{len(CANDIDATES)}",
                flush=True,
            )
            model, history = fit_ann(train, validation, candidate)
            metrics = score(validation[1], predict(model, validation[0]))
            rows.append({
                "outer_fold": outer_fold,
                "inner_fold": inner_fold,
                "candidate": candidate_id,
                "best_epoch": int(history.loc[history["val_loss"].idxmin(), "epoch"]),
                **metrics,
            })
    scores = pd.DataFrame(rows)
    mean_scores = scores.groupby("candidate", sort=True)["f1_macro"].mean()
    return int(mean_scores.idxmax()), scores, mean_scores


def read_final_partition(scenario, partition, expected_ids):
    file = Path(INPUT_DIR) / scenario / partition / "fused_features.npz"
    features, targets, original_ids = read_partition(file, partition)
    if original_ids != set(expected_ids):
        raise ValueError(f"{file}: ID citra berbeda dari partisi acuan.")
    return features, targets


def run_experiment(output):
    folds = read_outer_folds()
    final_partitions = [
        (read_final_partition(scenario, "train", train), read_final_partition(scenario, "validation", validation))
        for scenario, train, validation, _ in folds
    ]
    tf.config.experimental.enable_op_determinism()
    candidates = pd.DataFrame([
        {"candidate": index, "hidden_1": layers[0], "hidden_2": layers[1], "learning_rate": rate}
        for index, (layers, rate) in enumerate(CANDIDATES, start=1)
    ])
    candidates.to_csv(output / "candidates.csv", index=False)
    inner_scores, rankings, outer_scores, predictions = [], [], [], []
    for outer_fold, ((_, train_paths, val_paths, test_paths), (train, validation)) in enumerate(
        zip(folds, final_partitions), start=1
    ):
        candidate_id, scores, means = select_candidate(
            list(train_paths.values()) + list(val_paths.values()), outer_fold, output
        )
        inner_scores.append(scores)
        ranking = means.rename("mean_inner_f1_macro").reset_index()
        ranking["outer_fold"] = outer_fold
        ranking["selected"] = ranking["candidate"] == candidate_id
        rankings.append(ranking)

        print(f"Fold luar {outer_fold} | pelatihan akhir dengan kandidat {candidate_id}", flush=True)
        model, history = fit_ann(train, validation, CANDIDATES[candidate_id - 1])
        test_x, test_y = make_features(list(test_paths.values()))
        predicted = predict(model, test_x)
        outer_scores.append({
            "outer_fold": outer_fold,
            "candidate": candidate_id,
            "test_count": len(test_y),
            **score(test_y, predicted),
        })
        predictions.append(pd.DataFrame({
            "fold": outer_fold,
            "sample_id": list(test_paths),
            "y_true": CLASS_NAMES[test_y],
            "y_pred": CLASS_NAMES[predicted],
        }))
        folder = output / f"fold_{outer_fold}"
        folder.mkdir()
        model.save(folder / "model.keras")
        history.to_csv(folder / "training_history.csv", index=False)

    oof = pd.concat(predictions, ignore_index=True)
    if len(oof) != OOF_TEST_COUNT or not oof["sample_id"].is_unique:
        raise ValueError("Prediksi OOF harus memuat satu prediksi per citra.")
    actual = pd.Categorical(oof["y_true"], categories=CLASSES).codes
    predicted = pd.Categorical(oof["y_pred"], categories=CLASSES).codes
    pd.concat(inner_scores, ignore_index=True).to_csv(output / "inner_metrics.csv", index=False)
    pd.concat(rankings, ignore_index=True).to_csv(output / "candidate_ranking.csv", index=False)
    pd.DataFrame(outer_scores).to_csv(output / "outer_metrics.csv", index=False)
    oof.to_csv(output / "predictions_oof.csv", index=False)
    summary = {"test_count": len(oof), **score(actual, predicted)}
    pd.DataFrame([summary]).to_csv(output / "metrics_oof.csv", index=False)
    print(summary, flush=True)


def main():
    output_root = PROJECTS_DIR / "outputs_nested_cv"
    output_root.mkdir(exist_ok=True)
    destination = output_root / f"run_{uuid4().hex[:12]}"
    with TemporaryDirectory(dir=output_root, prefix=".nested_") as directory:
        staged = Path(directory) / "results"
        staged.mkdir()
        run_experiment(staged)
        staged.rename(destination)
    print(f"Hasil nested cross-validation: {destination}")


if __name__ == "__main__":
    main()
