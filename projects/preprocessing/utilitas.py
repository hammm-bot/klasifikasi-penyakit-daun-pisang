import cv2
from matplotlib.figure import Figure
from tensorflow.io import gfile


PREPROCESSING_DIR = __file__.rsplit("/", 1)[0]
PROJECTS_DIR = PREPROCESSING_DIR.rsplit("/", 1)[0]
CLASSES = ("cordana", "healthy", "pestalotiopsis", "sigatoka")
SCENARIOS = ["holdout"] + [f"5_fold/fold_{fold}" for fold in range(1, 6)]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
PARTITION_TITLES = {"train": "Train", "validation": "Validasi"}
VALIDATION_SAMPLES = 144


def partition_folders(root, partition):
    for scenario in SCENARIOS:
        for label in CLASSES:
            yield scenario, label, gfile.join(root, scenario, partition, label)


def list_images(folder):
    names = sorted(
        name for name in gfile.listdir(folder)
        if name.lower().endswith(IMAGE_EXTENSIONS)
        and not gfile.isdir(gfile.join(folder, name))
    )
    if not names:
        raise ValueError(f"Tidak ada citra di {folder}")
    return names


def preview_example(names):
    return next((name for name in names if name.startswith("aug_")), names[0])


def read_image(path, mode):
    image = cv2.imread(path, mode)
    if image is None:
        raise ValueError(f"Citra gagal dibaca: {path}")
    if image.shape[:2] != (224, 224):
        raise ValueError(f"Citra harus berukuran 224 × 224: {path}")
    return image


def write_outputs(script, build_outputs):
    stage_dir = script.rsplit("/", 1)[0]
    output = gfile.join(stage_dir, "outputs")
    work = gfile.join(stage_dir, ".outputs_tmp")
    staged = gfile.join(work, "new")
    previous = gfile.join(work, "previous")
    if gfile.exists(work):
        raise FileExistsError(f"Folder proses sementara masih ada: {work}")

    gfile.mkdir(work)
    try:
        build_outputs(staged)
        if gfile.exists(output):
            gfile.rename(output, previous)
        gfile.rename(staged, output)
    except BaseException:
        if gfile.exists(previous) and not gfile.exists(output):
            gfile.rename(previous, output)
        gfile.rmtree(work)
        raise
    gfile.rmtree(work)
    print(f"Output: {output}")


def save_comparison(output, title, columns, examples, partition):
    figure = Figure(figsize=(9, 4.8), facecolor="white", layout="constrained")
    figure.suptitle(f"{title} pada Data {PARTITION_TITLES[partition]} Holdout", fontsize=16, fontweight="bold")
    panels = figure.subfigures(2, 2, wspace=0.06, hspace=0.04)
    for panel, label in zip(panels.flat, CLASSES):
        panel.suptitle(label.title(), fontsize=12, fontweight="bold")
        for axes, caption, image in zip(panel.subplots(1, len(columns)), columns, examples[label]):
            axes.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            axes.set_title(caption, fontsize=10)
            axes.set_axis_off()

    folder = gfile.join(output, "previews")
    gfile.makedirs(folder)
    filename = "preview.png" if partition == "train" else "preview_validation.png"
    figure.savefig(gfile.join(folder, filename), dpi=300)


def run_image_stage(script, input_roots, transform, title, columns):
    def build_outputs(output):
        for partition, input_root in input_roots.items():
            examples = {}
            for scenario, label, source_dir in partition_folders(input_root, partition):
                filenames = list_images(source_dir)
                example = preview_example(filenames)
                target_dir = gfile.join(output, scenario, partition, label)
                gfile.makedirs(target_dir)
                for name in filenames:
                    source = read_image(gfile.join(source_dir, name), cv2.IMREAD_COLOR)
                    result = transform(source)
                    target = gfile.join(target_dir, name.rsplit(".", 1)[0] + ".png")
                    if gfile.exists(target):
                        raise ValueError(f"Nama citra output bentrok: {target}")
                    if not cv2.imwrite(target, result):
                        raise OSError(f"Gagal menyimpan {target}")
                    if scenario == "holdout" and name == example:
                        examples[label] = (source, result)
                print(f"{scenario}/{partition}/{label}: {len(filenames)} citra")
            save_comparison(output, title, columns, examples, partition)

    write_outputs(script, build_outputs)
