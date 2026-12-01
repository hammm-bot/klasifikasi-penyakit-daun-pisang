import cv2
from tensorflow.io import gfile

from projects.preprocessing.utilitas import PROJECTS_DIR, run_image_stage


def median_filter(image):
    return cv2.medianBlur(image, 5)


if __name__ == "__main__":
    run_image_stage(
        __file__, {
            "train": gfile.join(PROJECTS_DIR, "augmentasi", "outputs"),
            "validation": gfile.join(PROJECTS_DIR, "pembagian_dataset", "outputs"),
        },
        median_filter, "Median Filter 5 × 5", ("Sebelum", "Sesudah"),
    )
