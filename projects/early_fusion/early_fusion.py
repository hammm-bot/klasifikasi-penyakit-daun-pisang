import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from tensorflow.io import gfile

from projects.ekstraksi_fitur.ekstraksi_fitur import BINS, SAMPLES_PER_CLASS, SPACES, SPACE_COLORS
from projects.preprocessing.utilitas import (
    CLASSES,
    PARTITION_TITLES,
    PROJECTS_DIR,
    SCENARIOS,
    VALIDATION_SAMPLES,
    preview_example,
    write_outputs,
)


INPUT_DIR = gfile.join(PROJECTS_DIR, "ekstraksi_fitur", "outputs")
COLOR_ORDER = ("rgb", "hsv", "cielab")
FEATURE_NAMES = tuple(
    f"{space}_{channel.removesuffix('*')}_bin_{bin_index:02d}"
    for space in COLOR_ORDER
    for channel, _ in SPACES[space]
    for bin_index in range(BINS)
)


def fuse_histograms(histograms):
    blocks = []
    for space in COLOR_ORDER:
        key = f"{space}_hist"
        values = histograms[key]
        channels = len(SPACES[space])
        expected_size = channels * BINS
        if values.shape != (expected_size,):
            raise ValueError(f"{key} harus memiliki {expected_size} fitur, ditemukan {values.shape}.")
        if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
            raise ValueError(f"{key} harus berisi nilai numerik yang terbatas.")
        if np.any(values < 0) or np.any(values > 1):
            raise ValueError(f"{key} harus berisi frekuensi relatif dalam rentang 0–1.")
        if not np.allclose(values.reshape(channels, BINS).sum(axis=1), 1.0):
            raise ValueError(f"Jumlah frekuensi setiap kanal pada {key} harus bernilai 1.")
        blocks.append(values)
    return np.concatenate(blocks)


def read_sample(input_path, label):
    try:
        with np.load(input_path, allow_pickle=False) as data:
            if data["label"].item() != label:
                raise ValueError("Label tidak sesuai dengan nama folder kelas.")
            source = data["source"].item()
            if not isinstance(source, str) or not source.strip():
                raise ValueError("Metadata sumber citra tidak valid.")
            return fuse_histograms(data), source
    except (KeyError, ValueError) as error:
        raise ValueError(f"{input_path}: {error}") from error


def save_preview(output, partition, examples):
    figure = Figure(figsize=(10, 6), facecolor="white", layout="constrained")
    title = f"Early Fusion pada Data {PARTITION_TITLES[partition]} Holdout"
    figure.suptitle(title, fontsize=15, fontweight="bold")
    figure.supxlabel("Posisi fitur (1–96 RGB, 97–192 HSV, 193–288 CIElab)")
    figure.supylabel("Frekuensi relatif")
    axes = figure.subplots(2, 2, sharex=True, sharey=True)
    for axis, (label, source, features) in zip(axes.flat, examples):
        start = 0
        for space in COLOR_ORDER:
            end = start + len(SPACES[space]) * BINS
            positions = np.arange(start + 1, end + 1)
            axis.bar(positions, features[start:end], color=SPACE_COLORS[space], width=1)
            if start:
                axis.axvline(start + 0.5, color="#333333", linestyle="--", linewidth=0.8)
            start = end
        axis.set_title(f"{label.title()} · {source}", fontsize=11)
    axes[0, 0].set_xlim(0.5, len(FEATURE_NAMES) + 0.5)
    axes[0, 0].set_xticks((1, 96, 192, 288))
    peak = max(features.max() for _, _, features in examples)
    axes[0, 0].set_ylim(0, min(1, peak * 1.08))

    folder = gfile.join(output, "previews")
    gfile.makedirs(folder)
    filename = "preview_early_fusion.png" if partition == "train" else "preview_early_fusion_validation.png"
    figure.savefig(gfile.join(folder, filename), dpi=300)


def write_partition(output, scenario, partition):
    examples = []
    rows = []
    metadata = {"sample_id": [], "label": [], "source": []}
    for label in CLASSES:
        folder = gfile.join(INPUT_DIR, scenario, partition, label)
        filenames = sorted(
            name for name in gfile.listdir(folder)
            if name.endswith(".npz") and not gfile.isdir(gfile.join(folder, name))
        )
        if not filenames:
            raise ValueError(f"Tidak ada NPZ di {folder}")
        if partition == "train" and len(filenames) != SAMPLES_PER_CLASS:
            raise ValueError(f"{folder}: ditemukan {len(filenames)} NPZ, seharusnya {SAMPLES_PER_CLASS}.")

        example = preview_example(filenames)
        for name in filenames:
            features, source = read_sample(gfile.join(folder, name), label)
            rows.append(features)
            metadata["sample_id"].append(f"{label}/{name.removesuffix('.npz')}")
            metadata["label"].append(label)
            metadata["source"].append(source)
            if scenario == "holdout" and name == example:
                examples.append((label, source, features))

    if partition == "validation" and len(rows) != VALIDATION_SAMPLES:
        raise ValueError(f"{scenario}: validasi harus berisi {VALIDATION_SAMPLES} citra original.")
    features = np.stack(rows)
    target_dir = gfile.join(output, scenario, partition)
    gfile.makedirs(target_dir)
    np.savez_compressed(
        gfile.join(target_dir, "fused_features.npz"),
        features=features, feature_names=FEATURE_NAMES, **metadata,
    )
    frame = pd.DataFrame(features, columns=FEATURE_NAMES)
    for index, (name, values) in enumerate(metadata.items()):
        frame.insert(index, name, values)
    frame.to_csv(gfile.join(target_dir, "fused_features.csv"), index=False)
    print(f"{scenario}/{partition}: {features.shape[0]} sampel × {features.shape[1]} fitur")
    return examples


def build_outputs(output):
    for scenario in SCENARIOS:
        for partition in PARTITION_TITLES:
            examples = write_partition(output, scenario, partition)
            if scenario == "holdout":
                save_preview(output, partition, examples)


if __name__ == "__main__":
    write_outputs(__file__, build_outputs)
