import cv2
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from tensorflow.io import gfile

from projects.preprocessing.utilitas import (
    PARTITION_TITLES,
    PREPROCESSING_DIR,
    list_images,
    partition_folders,
    preview_example,
    read_image,
    write_outputs,
)


IMAGE_ROOT = gfile.join(PREPROCESSING_DIR, "clahe", "outputs")


def convert_colors(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    cielab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
    return rgb, hsv, cielab


def save_preview(output, partition, label, rgb, hsv, cielab):
    figure = Figure(figsize=(10, 7), facecolor="white", layout="constrained")
    title = f"Kanal Warna {label.title()} pada Data {PARTITION_TITLES[partition]} Holdout"
    figure.suptitle(title, fontsize=14, fontweight="bold")
    grid = figure.add_gridspec(3, 4, width_ratios=(1.4, 1, 1, 1))
    reference = figure.add_subplot(grid[:, 0])
    reference.imshow(rgb)
    reference.set_title("Citra RGB hasil CLAHE")
    reference.set_axis_off()

    for index, name in enumerate(("R", "G", "B")):
        channel = np.zeros_like(rgb)
        channel[..., index] = rgb[..., index]
        axis = figure.add_subplot(grid[0, index + 1])
        axis.imshow(channel)
        axis.set_title(name)
        axis.set_axis_off()

    blue_yellow = LinearSegmentedColormap.from_list("lab_b", ("#2054a6", "#f7f7f7", "#f6c717"))
    spaces = (
        (hsv, (("H", "hsv", 0, 360), ("S", "viridis", 0, 1), ("V", "magma", 0, 1))),
        (cielab, (("L*", "cividis", 0, 100), ("a*", "PiYG_r", -128, 128), ("b*", blue_yellow, -128, 128))),
    )
    for row, (values, channels) in enumerate(spaces, start=1):
        for index, (name, cmap, minimum, maximum) in enumerate(channels):
            axis = figure.add_subplot(grid[row, index + 1])
            axis.imshow(values[..., index], cmap=cmap, vmin=minimum, vmax=maximum)
            axis.set_title(f"{name} (warna semu)")
            axis.set_axis_off()

    folder = gfile.join(output, "previews")
    gfile.makedirs(folder)
    prefix = "preview" if partition == "train" else "preview_validation"
    figure.savefig(gfile.join(folder, f"{prefix}_{label}.png"), dpi=300)


def build_outputs(output):
    for partition in PARTITION_TITLES:
        for scenario, label, source_dir in partition_folders(IMAGE_ROOT, partition):
            filenames = list_images(source_dir)
            example = preview_example(filenames)
            target_dir = gfile.join(output, scenario, partition, label)
            gfile.makedirs(target_dir)
            for name in filenames:
                source_path = gfile.join(source_dir, name)
                image = read_image(source_path, cv2.IMREAD_UNCHANGED)
                if image.shape != (224, 224, 3):
                    raise ValueError(f"Citra hasil CLAHE harus berwarna: {source_path}")
                rgb, hsv, cielab = convert_colors(image)
                target = gfile.join(target_dir, name.rsplit(".", 1)[0] + ".npz")
                np.savez_compressed(target, rgb=rgb, hsv=hsv, cielab=cielab, label=label, source=name)
                if scenario == "holdout" and name == example:
                    save_preview(output, partition, label, rgb, hsv, cielab)
            print(f"{scenario}/{partition}/{label}: {len(filenames)} citra dikonversi")


if __name__ == "__main__":
    write_outputs(__file__, build_outputs)
