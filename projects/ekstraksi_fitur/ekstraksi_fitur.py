import numpy as np
from matplotlib.figure import Figure
from tensorflow.io import gfile

from projects.preprocessing.utilitas import (
    PARTITION_TITLES,
    PREPROCESSING_DIR,
    partition_folders,
    preview_example,
    write_outputs,
)


INPUT_DIR = gfile.join(PREPROCESSING_DIR, "konversi_ruang_warna", "outputs")
BINS = 32
SAMPLES_PER_CLASS = 380
SPACES = {
    "rgb": (("R", (0, 1)), ("G", (0, 1)), ("B", (0, 1))),
    "hsv": (("H", (0, 360)), ("S", (0, 1)), ("V", (0, 1))),
    "cielab": (("L*", (0, 100)), ("a*", (-128, 128)), ("b*", (-128, 128))),
}
SPACE_NAMES = {"rgb": "RGB", "hsv": "HSV", "cielab": "CIElab"}
SPACE_COLORS = {"rgb": "#277e78", "hsv": "#3a69a3", "cielab": "#8c547f"}


def extract_histograms(color_spaces):
    histograms = {}
    for space, channels in SPACES.items():
        values = color_spaces[space]
        if values.shape != (224, 224, 3):
            raise ValueError(f"Array {space} harus berukuran 224 × 224 × 3, ditemukan {values.shape}.")
        if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
            raise ValueError(f"Array {space} harus memuat nilai numerik yang terbatas.")

        channel_histograms = []
        for index, (name, bounds) in enumerate(channels):
            pixels = values[..., index]
            counts, _ = np.histogram(pixels, bins=BINS, range=bounds)
            if counts.sum() != pixels.size:
                raise ValueError(f"Ada piksel {space}/{name} di luar rentang histogram {bounds}.")
            channel_histograms.append(counts / pixels.size)
        histograms[f"{space}_hist"] = np.concatenate(channel_histograms)
    return histograms


def save_preview(output, partition, label, source, histograms):
    figure = Figure(figsize=(10, 7.5), facecolor="white", layout="constrained")
    title = f"Histogram Warna {label.title()} pada Data {PARTITION_TITLES[partition]} Holdout"
    figure.suptitle(f"{title}\n{source}", fontsize=14)
    axes = figure.subplots(3, 3, sharey=True)
    for row, (space, channels) in zip(axes, SPACES.items()):
        values = histograms[f"{space}_hist"].reshape(3, BINS)
        for axis, (name, bounds), frequencies in zip(row, channels, values):
            edges = np.linspace(bounds[0], bounds[1], BINS + 1)
            axis.bar(edges[:-1], frequencies, width=np.diff(edges), align="edge", color=SPACE_COLORS[space])
            axis.set_xlim(*bounds)
            axis.set_title(f"{SPACE_NAMES[space]} · {name}")
            axis.set_xlabel("Nilai kanal (°)" if name == "H" else "Nilai kanal")
        row[0].set_ylabel("Frekuensi relatif")
    peak = max(values.max() for values in histograms.values())
    axes[0, 0].set_ylim(0, min(1, peak * 1.08))

    folder = gfile.join(output, "previews")
    gfile.makedirs(folder)
    prefix = "preview" if partition == "train" else "preview_validation"
    figure.savefig(gfile.join(folder, f"{prefix}_{label}.png"), dpi=300)


def build_outputs(output):
    for partition in PARTITION_TITLES:
        for scenario, label, input_dir in partition_folders(INPUT_DIR, partition):
            filenames = sorted(
                name for name in gfile.listdir(input_dir)
                if name.endswith(".npz") and not gfile.isdir(gfile.join(input_dir, name))
            )
            if not filenames:
                raise ValueError(f"Tidak ada NPZ di {input_dir}")
            if partition == "train" and len(filenames) != SAMPLES_PER_CLASS:
                raise ValueError(f"{input_dir}: ditemukan {len(filenames)} NPZ, seharusnya {SAMPLES_PER_CLASS}.")

            example = preview_example(filenames)
            target_dir = gfile.join(output, scenario, partition, label)
            gfile.makedirs(target_dir)
            for name in filenames:
                input_path = gfile.join(input_dir, name)
                try:
                    with np.load(input_path, allow_pickle=False) as data:
                        if data["label"].item() != label:
                            raise ValueError("Label tidak sesuai dengan nama folder kelas.")
                        source = data["source"].item()
                        if not isinstance(source, str) or not source.strip():
                            raise ValueError("Metadata sumber citra tidak valid.")
                        histograms = extract_histograms(data)
                except (KeyError, ValueError) as error:
                    raise ValueError(f"{input_path}: {error}") from error

                target = gfile.join(target_dir, name)
                np.savez_compressed(target, label=label, source=source, **histograms)
                if scenario == "holdout" and name == example:
                    save_preview(output, partition, label, source, histograms)
            print(f"{scenario}/{partition}/{label}: {len(filenames)} histogram tersimpan")


if __name__ == "__main__":
    write_outputs(__file__, build_outputs)
