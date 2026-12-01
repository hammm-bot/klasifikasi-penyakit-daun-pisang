from matplotlib.figure import Figure
from sklearn.model_selection import StratifiedKFold, train_test_split
from tensorflow.io import gfile


STAGE_DIR = __file__.rsplit("/", 1)[0]
DATASET_DIR = gfile.join(STAGE_DIR, "..", "dataset")
OUTPUT_DIR = gfile.join(STAGE_DIR, "outputs")
WORK_DIR = gfile.join(STAGE_DIR, ".outputs_tmp")
STAGED_OUTPUT = gfile.join(WORK_DIR, "new")
PREVIOUS_OUTPUT = gfile.join(WORK_DIR, "previous")
EXPECTED_CLASS_COUNTS = {"cordana": 162, "healthy": 90, "pestalotiopsis": 172, "sigatoka": 473}
CLASSES = tuple(EXPECTED_CLASS_COUNTS)
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
N_FOLDS = 5
RANDOM_STATE = 42
VALIDATION_FRACTION = 0.2


def make_splits():
    images = []
    holdout_train = []
    holdout_test = []
    for class_name, expected_count in EXPECTED_CLASS_COUNTS.items():
        class_dir = gfile.join(DATASET_DIR, class_name)
        class_images = sorted(
            (class_name, filename) for filename in gfile.listdir(class_dir)
            if filename.lower().endswith(IMAGE_EXTENSIONS)
            and not gfile.isdir(gfile.join(class_dir, filename))
        )
        if len(class_images) != expected_count:
            raise ValueError(f"{class_dir}: ditemukan {len(class_images)} citra, seharusnya {expected_count}.")
        test_count = round(len(class_images) * 0.2)
        train_images, test_images = train_test_split(
            class_images, test_size=test_count, random_state=RANDOM_STATE, shuffle=True
        )
        images.extend(class_images)
        holdout_train.extend(train_images)
        holdout_test.extend(test_images)

    splits = {"holdout": (holdout_train, holdout_test)}
    labels = [class_name for class_name, _ in images]
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_test_images = []
    for fold, (train_indices, test_indices) in enumerate(splitter.split(images, labels), start=1):
        train_images = [images[index] for index in train_indices]
        test_images = [images[index] for index in test_indices]
        splits[f"5_fold/fold_{fold}"] = (train_images, test_images)
        fold_test_images.extend(test_images)

    all_images = set(images)
    for name, (train_images, test_images) in splits.items():
        train_set, test_set = set(train_images), set(test_images)
        if train_set & test_set:
            raise ValueError(f"{name}: train dan test memuat sampel yang sama.")
        if len(train_images) + len(test_images) != len(images) or train_set | test_set != all_images:
            raise ValueError(f"{name}: setiap sampel harus dibagi tepat satu kali.")
    if len(fold_test_images) != len(images) or set(fold_test_images) != all_images:
        raise ValueError("5-fold: setiap sampel harus masuk test tepat satu kali.")
    return splits


def add_validation(outer_splits):
    splits = {}
    for scenario, (outer_train, test_images) in outer_splits.items():
        train_images, validation_images = train_test_split(
            outer_train, test_size=VALIDATION_FRACTION,
            stratify=[label for label, _ in outer_train],
            random_state=RANDOM_STATE, shuffle=True,
        )
        train_set, validation_set = set(train_images), set(validation_images)
        if train_set & validation_set or train_set | validation_set != set(outer_train):
            raise ValueError(f"{scenario}: pembagian train dan validasi tidak terpisah dengan benar.")
        splits[scenario] = {"train": train_images, "validation": validation_images, "test": test_images}
    return splits


def save_split(output_dir, partitions):
    for split_name, split_images in partitions.items():
        split_dir = gfile.join(output_dir, split_name)
        for class_name in CLASSES:
            gfile.makedirs(gfile.join(split_dir, class_name))
        for class_name, filename in split_images:
            source = gfile.join(DATASET_DIR, class_name, filename)
            target = gfile.join(split_dir, class_name, filename)
            gfile.copy(source, target)


def save_preview(output_dir, summaries):
    rows = []
    for scenario, counts in summaries.items():
        title = "Holdout" if scenario == "holdout" else f"Fold {scenario.rsplit('_', 1)[1]}"
        totals = tuple(sum(values) for values in zip(*counts))
        rows.append([title, *(" / ".join(map(str, values)) for values in (*counts, totals))])

    figure = Figure(figsize=(9, 3.5), facecolor="white")
    dataset_size = sum(EXPECTED_CLASS_COUNTS.values())
    figure.suptitle(f"Pembagian Dataset {dataset_size} Citra", fontsize=18, fontweight="bold", y=0.96)
    figure.text(0.5, 0.83, "Jumlah citra original train / validasi / test", ha="center", fontsize=11)
    axes = figure.add_axes([0.04, 0.08, 0.92, 0.68])
    axes.set_axis_off()
    table = axes.table(
        cellText=rows,
        colLabels=["Skenario", *(label.title() for label in CLASSES), "Total"],
        colWidths=[0.21, 0.151, 0.151, 0.17, 0.151, 0.167],
        cellLoc="center",
        bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#d6dce2")
        if row == 0:
            cell.set_facecolor("#23364d")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#f0f4f7" if row % 2 else "white")
            if column == len(CLASSES) + 1:
                cell.set_text_props(weight="bold")

    preview_dir = gfile.join(output_dir, "previews")
    gfile.makedirs(preview_dir)
    figure.savefig(gfile.join(preview_dir, "preview_pembagian_dataset.png"), dpi=300)


def main():
    if gfile.exists(WORK_DIR):
        raise FileExistsError(f"Folder proses sementara masih ada: {WORK_DIR}")

    splits = add_validation(make_splits())
    summaries = {}
    gfile.mkdir(WORK_DIR)
    try:
        for name, partitions in splits.items():
            save_split(gfile.join(STAGED_OUTPUT, name), partitions)
            summaries[name] = [
                tuple(
                    sum(label == class_name for label, _ in images)
                    for images in partitions.values()
                )
                for class_name in CLASSES
            ]
        save_preview(STAGED_OUTPUT, summaries)
        if gfile.exists(OUTPUT_DIR):
            gfile.rename(OUTPUT_DIR, PREVIOUS_OUTPUT)
        gfile.rename(STAGED_OUTPUT, OUTPUT_DIR)
    except BaseException:
        if gfile.exists(PREVIOUS_OUTPUT) and not gfile.exists(OUTPUT_DIR):
            gfile.rename(PREVIOUS_OUTPUT, OUTPUT_DIR)
        gfile.rmtree(WORK_DIR)
        raise
    gfile.rmtree(WORK_DIR)

    for name, partitions in splits.items():
        print(f"{name}: " + ", ".join(f"{len(images)} {part}" for part, images in partitions.items()))
        for class_name, (train_count, validation_count, test_count) in zip(CLASSES, summaries[name]):
            print(f"  {class_name}: {train_count} train, {validation_count} validasi, {test_count} test")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
