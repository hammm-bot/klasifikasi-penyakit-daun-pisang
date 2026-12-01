import cv2
import numpy as np
from matplotlib.figure import Figure
from tensorflow.io import gfile


STAGE_DIR = __file__.rsplit("/", 1)[0]
INPUT_DIR = gfile.join(STAGE_DIR, "..", "pembagian_dataset", "outputs")
OUTPUT_DIR = gfile.join(STAGE_DIR, "outputs")
WORK_DIR = gfile.join(STAGE_DIR, ".outputs_tmp")
STAGED_OUTPUT = gfile.join(WORK_DIR, "new")
PREVIOUS_OUTPUT = gfile.join(WORK_DIR, "previous")
CLASSES = ("cordana", "healthy", "pestalotiopsis", "sigatoka")
SCENARIOS = ["holdout"] + [f"5_fold/fold_{fold}" for fold in range(1, 6)]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
TARGET_PER_CLASS = 380
ORIGINAL_TRAIN_COUNTS = (573, 574)
RANDOM_STATE = 42
MIN_ROTATION = 5.0
MAX_ROTATION = 15.0


def augment_class(input_dir, output_dir, rng):
    filenames = sorted(
        name for name in gfile.listdir(input_dir)
        if name.lower().endswith(IMAGE_EXTENSIONS)
        and not gfile.isdir(gfile.join(input_dir, name))
    )
    original_count = len(filenames)
    if not 1 <= original_count <= TARGET_PER_CLASS:
        raise ValueError(f"{input_dir}: jumlah citra original di luar rentang 1–{TARGET_PER_CLASS}.")

    gfile.makedirs(output_dir)
    for name in filenames:
        gfile.copy(gfile.join(input_dir, name), gfile.join(output_dir, name))

    added_count = TARGET_PER_CLASS - original_count
    source_order = rng.permutation(original_count)
    example = None
    for index in range(added_count):
        name = filenames[source_order[index % original_count]]
        source = gfile.join(input_dir, name)
        image = cv2.imread(source, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Citra gagal dibaca: {source}")

        angle = rng.choice((-1, 1)) * rng.uniform(MIN_ROTATION, MAX_ROTATION)
        height, width = image.shape[:2]
        center = ((width - 1) / 2, (height - 1) / 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        augmented = cv2.warpAffine(
            image, matrix, (width, height),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
        )

        stem = name.rsplit(".", 1)[0]
        output_path = gfile.join(output_dir, f"aug_{index + 1:03d}_{stem}.png")
        if gfile.exists(output_path):
            raise FileExistsError(f"Nama output sudah digunakan: {output_path}")
        if not cv2.imwrite(output_path, augmented):
            raise OSError(f"Citra gagal disimpan: {output_path}")
        if index == 0:
            example = (image, augmented, angle)
    return original_count, added_count, example


def save_preview(output_dir, examples):
    figure = Figure(figsize=(10, 6.4), facecolor="white", layout="constrained")
    figure.suptitle(
        "Perbandingan Citra Asli dan Hasil Rotasi pada Data Train Holdout",
        fontsize=16, fontweight="bold",
    )
    panels = figure.subfigures(2, 2, wspace=0.05, hspace=0.06)

    for panel, class_name in zip(panels.flat, CLASSES):
        panel.suptitle(class_name.title(), fontsize=12, fontweight="bold")
        original_axes, rotated_axes = panel.subplots(1, 2)
        original_axes.set_axis_off()
        rotated_axes.set_axis_off()
        example = examples[class_name]
        if example is None:
            rotated_axes.text(0.5, 0.5, "Tidak ada citra tambahan", ha="center", va="center")
            continue
        original, rotated, angle = example
        original_axes.set_title("Citra asli", fontsize=10)
        original_axes.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        rotated_axes.set_title(f"Hasil rotasi {angle:+.1f}°", fontsize=10)
        rotated_axes.imshow(cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB))

    preview_dir = gfile.join(output_dir, "previews")
    gfile.makedirs(preview_dir)
    figure.savefig(gfile.join(preview_dir, "preview_augmentasi.png"), dpi=300)


def main():
    if gfile.exists(WORK_DIR):
        raise FileExistsError(f"Folder proses sementara masih ada: {WORK_DIR}")

    rng = np.random.default_rng(RANDOM_STATE)
    summaries = []
    examples = {}
    gfile.mkdir(WORK_DIR)
    try:
        for scenario in SCENARIOS:
            original_total = 0
            for class_name in CLASSES:
                input_dir = gfile.join(INPUT_DIR, scenario, "train", class_name)
                output_dir = gfile.join(STAGED_OUTPUT, scenario, "train", class_name)
                original, added, example = augment_class(input_dir, output_dir, rng)
                original_total += original
                summaries.append((scenario, class_name, original, added))
                if scenario == "holdout":
                    examples[class_name] = example
            if original_total not in ORIGINAL_TRAIN_COUNTS:
                raise ValueError(
                    f"{scenario}: ditemukan {original_total} citra train original. "
                    "Jalankan pembagian dataset dengan validasi terlebih dahulu."
                )
        save_preview(STAGED_OUTPUT, examples)
        if gfile.exists(OUTPUT_DIR):
            gfile.rename(OUTPUT_DIR, PREVIOUS_OUTPUT)
        gfile.rename(STAGED_OUTPUT, OUTPUT_DIR)
    except BaseException:
        if gfile.exists(PREVIOUS_OUTPUT) and not gfile.exists(OUTPUT_DIR):
            gfile.rename(PREVIOUS_OUTPUT, OUTPUT_DIR)
        gfile.rmtree(WORK_DIR)
        raise
    gfile.rmtree(WORK_DIR)

    for scenario, class_name, original, added in summaries:
        print(f"{scenario}/{class_name}: {original} original + {added} augmentasi = {original + added}")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
