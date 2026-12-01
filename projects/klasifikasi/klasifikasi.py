import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib.figure import Figure
from tensorflow.io import gfile

from projects.early_fusion.early_fusion import FEATURE_NAMES
from projects.ekstraksi_fitur.ekstraksi_fitur import SAMPLES_PER_CLASS
from projects.preprocessing.utilitas import CLASSES, PROJECTS_DIR, SCENARIOS, VALIDATION_SAMPLES, write_outputs


INPUT_DIR = gfile.join(PROJECTS_DIR, "early_fusion", "outputs")
RANDOM_STATE = 42


def read_partition(path, partition):
    with np.load(path, allow_pickle=False) as data:
        features = data["features"]
        labels = data["label"]
        sample_ids = data["sample_id"]
        if not np.array_equal(data["feature_names"], FEATURE_NAMES):
            raise ValueError(f"{path}: nama atau urutan fitur berbeda dari early fusion.")

    sample_count = len(CLASSES) * SAMPLES_PER_CLASS if partition == "train" else VALIDATION_SAMPLES
    expected_shape = (sample_count, len(FEATURE_NAMES))
    if features.shape != expected_shape:
        raise ValueError(f"{path}: ukuran fitur {features.shape}, seharusnya {expected_shape}.")
    if features.dtype.kind not in "fiu" or not np.isfinite(features).all():
        raise ValueError(f"{path}: fitur harus berisi nilai numerik yang terbatas.")
    if np.any(features < 0) or np.any(features > 1):
        raise ValueError(f"{path}: fitur histogram harus berada dalam rentang 0–1.")
    if labels.shape != (sample_count,) or set(labels) != set(CLASSES):
        raise ValueError(f"{path}: label tidak sesuai dengan empat kelas penelitian.")
    if sample_ids.shape != (sample_count,) or sample_ids.dtype.kind != "U" or len(set(sample_ids)) != sample_count:
        raise ValueError(f"{path}: sample_id harus berupa teks yang unik untuk setiap sampel.")

    encoding = {label: index for index, label in enumerate(CLASSES)}
    targets = np.array([encoding[label] for label in labels], dtype=np.int32)
    if partition == "train" and not np.all(np.bincount(targets) == SAMPLES_PER_CLASS):
        raise ValueError(f"{path}: setiap kelas harus memiliki {SAMPLES_PER_CLASS} sampel train.")

    originals, augmented_sources = set(), set()
    for label, sample_id in zip(labels, sample_ids):
        class_name, _, stem = sample_id.partition("/")
        if class_name != label or not stem:
            raise ValueError(f"{path}: sample_id tidak sesuai dengan label: {sample_id}")
        if stem.startswith("aug_"):
            parts = stem.split("_", 2)
            if partition == "validation" or len(parts) != 3 or not parts[1].isdigit() or not parts[2]:
                raise ValueError(f"{path}: sample_id augmentasi tidak valid untuk {partition}: {sample_id}")
            augmented_sources.add(f"{label}/{parts[2]}")
        else:
            originals.add(sample_id)
    if not augmented_sources <= originals:
        raise ValueError(f"{path}: ada citra augmentasi tanpa citra sumber di train yang sama.")
    return features.astype(np.float32), targets, originals


def build_model():
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(len(FEATURE_NAMES),)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(len(CLASSES), activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_plot(folder, scenario, history, best_epoch):
    figure = Figure(figsize=(10, 4), facecolor="white", layout="constrained")
    title = "Holdout 80:20" if scenario == "holdout" else f"Fold {scenario.rsplit('_', 1)[1]}"
    figure.suptitle(f"Pelatihan ANN {title}", fontsize=15, fontweight="bold")
    loss_axes, accuracy_axes = figure.subplots(1, 2)
    for axes, metric, label in (
        (loss_axes, "loss", "Loss"),
        (accuracy_axes, "accuracy", "Accuracy"),
    ):
        axes.plot(history["epoch"], history[metric], label="Train")
        axes.plot(history["epoch"], history[f"val_{metric}"], label="Validasi")
        axes.axvline(best_epoch, color="#7c7c7c", linestyle="--", linewidth=1, label=f"Epoch terbaik ({best_epoch})")
        axes.set_xlabel("Epoch")
        axes.set_ylabel(label)
    loss_axes.legend()
    accuracy_axes.set_ylim(0, 1)
    figure.savefig(gfile.join(folder, "training_plot.png"), dpi=300)


def train_model(output, scenario, train, validation):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    model = build_model()
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", mode="min", patience=5, restore_best_weights=True, verbose=1,
    )

    features, targets = train
    print(f"Pelatihan {scenario}: {features.shape[0]} train, {validation[0].shape[0]} validasi")
    history = model.fit(
        features, targets,
        validation_data=validation,
        batch_size=32, epochs=50, shuffle=True,
        callbacks=[early_stopping], verbose=2,
    ).history
    frame = pd.DataFrame({
        "epoch": np.arange(1, len(history["loss"]) + 1),
        "loss": history["loss"],
        "accuracy": history["accuracy"],
        "val_loss": history["val_loss"],
        "val_accuracy": history["val_accuracy"],
    })
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"{scenario}: riwayat pelatihan memuat nilai yang tidak terbatas.")
    best_epoch = int(frame.loc[frame["val_loss"].idxmin(), "epoch"])

    folder = gfile.join(output, scenario)
    gfile.makedirs(folder)
    model.save(gfile.join(folder, "model.keras"))
    frame.to_csv(gfile.join(folder, "training_history.csv"), index=False)
    save_training_plot(folder, scenario, frame, best_epoch)
    print(f"{scenario}: {len(frame)} epoch dijalankan, epoch terbaik berdasarkan val_loss: {best_epoch}")


def build_outputs(output):
    splits = {}
    for scenario in SCENARIOS:
        train_path = gfile.join(INPUT_DIR, scenario, "train", "fused_features.npz")
        validation_path = gfile.join(INPUT_DIR, scenario, "validation", "fused_features.npz")
        train_features, train_targets, train_originals = read_partition(train_path, "train")
        val_features, val_targets, val_originals = read_partition(validation_path, "validation")
        if train_originals & val_originals:
            raise ValueError(f"{scenario}: sumber citra train dan validasi tumpang tindih.")
        splits[scenario] = ((train_features, train_targets), (val_features, val_targets))

    tf.config.experimental.enable_op_determinism()
    for scenario, (train, validation) in splits.items():
        train_model(output, scenario, train, validation)


if __name__ == "__main__":
    write_outputs(__file__, build_outputs)
