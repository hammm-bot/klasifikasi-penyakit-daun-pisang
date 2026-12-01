import cv2
from tensorflow.io import gfile

from projects.preprocessing.utilitas import PARTITION_TITLES, PREPROCESSING_DIR, run_image_stage


CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def improve_lighting(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2Lab)
    lightness, a, b = cv2.split(lab)
    corrected = cv2.merge((CLAHE.apply(lightness), a, b))
    return cv2.cvtColor(corrected, cv2.COLOR_Lab2BGR)


if __name__ == "__main__":
    input_root = gfile.join(PREPROCESSING_DIR, "median_filter", "outputs")
    run_image_stage(
        __file__, dict.fromkeys(PARTITION_TITLES, input_root),
        improve_lighting, "Perbaikan Pencahayaan dengan CLAHE", ("Sebelum", "Sesudah"),
    )
