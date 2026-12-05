"""Evaluation of the segmentation.

Provides functions and classes to evaluate the quality of the
segmentation against ground truth images, in particular
to compute confusion matrix, accuracy, precision, recall,
and "diff" images that highlight the differences between
ground truth and segmentation results.
"""


from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

import cv2 as cv
import numpy as np

from mv3d import segmentation
from mv3d.fileio import InputError


# bounding box ([y_start, y_end], [x_start, x_end]) of the "important" pixels
# (the region around the object, excluding the turntable)
IMPORTANT_ZONE = [[200, 1080-200], [250, 1000]]


@dataclass(frozen=True)
class ConfusionMatrix:
    """Confusion matrix.

    Provides methods to sum ConfusionMatrixes, and compute
    some statistics (accuracy, precision, recall).
    """

    true_positive: int
    """Number of true positives."""

    true_negative: int
    """Number of true negatives."""

    false_positive: int
    """Number of false positives."""

    false_negative: int
    """Number of false negatives."""


    def accuracy(self) -> float:
        """Compute the accuracy."""

        correct_classifications = self.true_positive + self.true_negative
        all_classifications = (self.true_positive
                              + self.true_negative
                              + self.false_positive
                              + self.false_negative)
        return correct_classifications / all_classifications


    def precision(self) -> float:
        """Compute the precision."""

        return self.true_positive / (self.true_positive + self.false_positive)


    def recall(self) -> float:
        """Compute the recall."""

        return self.true_positive / (self.true_positive + self.false_negative)


    def __add__(self, other):
        """Addition between ConfusionMatrix."""

        return ConfusionMatrix(self.true_positive + other.true_positive,
                               self.true_negative + other.true_negative,
                               self.false_positive + other.false_positive,
                               self.false_negative + other.false_negative)


    def __radd__(self, other):
        """Reverse addition between ConfusionMatrix and 0."""

        if other == 0:
            return self
        else:
            return self.__add__(other)


    def __str__(self):
        """Formats the confusion matrix as a small table."""

        return (f"            predicted +   predicted -\n"
                f"actual +    {self.true_positive:>11}   "
                f"{self.false_negative:>11}\n"
                f"actual -    {self.false_positive:>11}   "
                f"{self.true_negative:>11}")


def confusion_matrix(image: np.ndarray,
                     expected_image: np.ndarray) -> ConfusionMatrix:
    """Builds the ConfusionMatrix for the given mask
    and relative ground truth mask.

    Args:
        image: The segmented image for which to compute the ConfusionMatrix for.
        expected_image: The ground truth mask.
    """

    assert image.shape == expected_image.shape

    # count true/false positives/negatives

    # image + expected_image = 2*255 implies true positive
    tp = np.sum(np.add(image, expected_image, dtype=np.int16) == 2*255)
    # image + expected_image = 0 implies true negative
    tn = np.sum(np.add(image, expected_image, dtype=np.int16) == 0)
    # image - expected_image = 255 implies false positive
    fp = np.sum(np.subtract(image, expected_image, dtype=np.int16) == 255)
    # image - expected_image = -255 implies false negative
    fn = np.sum(np.subtract(image, expected_image, dtype=np.int16) == -255)

    return ConfusionMatrix(int(tp), int(tn), int(fp), int(fn))


def load_ground_truth(ground_truth_path: str,
                      ground_truth_mask_path: str
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """Loads a ground truth image and the relative mask.

    Args:
        ground_truth_path: The path of ground truth image.
        ground_truth_mask_path: The path of the ground truth mask.

    Returns:
        The pair (image, mask).

    Raises:
        InputError: If one of the images cannot be read.
    """

    ground_truth = cv.imread(ground_truth_path)
    ground_truth_mask = cv.imread(ground_truth_mask_path, cv.IMREAD_GRAYSCALE)

    if ground_truth is None:
        raise InputError(f"image `{ground_truth_path}` not found")
    if ground_truth_mask is None:
        raise InputError(f"image `{ground_truth_mask_path}` not found")

    # fix ground truth mask (since some are not binary)
    _fix_ground_truth_mask(ground_truth_mask)

    return ground_truth, ground_truth_mask


def evaluate(algorithm: segmentation.SegmentationAlgorithm,
             ground_truth_path: str,
             ground_truth_mask_path: str,
             params: Any) -> Tuple[ConfusionMatrix, ConfusionMatrix]:
    """Evaluates the segmentation algorithm producing ConfusionMatrixes
    with respect to the provided ground_truth.

    Produces two ConfusionMatrix objects, one relative to all the
    pixels of the image, and another relative to the "important" pixels only.

    Args:
        algorithm: The segmentation algorithm to use.
        ground_truth_path: The path of ground truth image.
        ground_truth_mask_path: The path of the ground truth mask.
        params: Json object that contains user tunable parameters.

    Returns:
        A pair of ConfusionMatrix objects
        (conf_matrix_all, conf_matrix_important), where
        conf_matrix_all is the confusion matrix relative to the whole image, and
        conf_matrix_important is the one relative to the "important" zone.
    """

    # load the ground truth image and the relative mask
    ground_truth, ground_truth_mask = \
        load_ground_truth(ground_truth_path, ground_truth_mask_path)

    # perform segmentation
    segmented_img = segmentation.image_segmentation(algorithm,
                                                    ground_truth,
                                                    params)

    # build the confusion matrix relative to the whole image
    conf_matrix_all = confusion_matrix(segmented_img, ground_truth_mask)
    # build the confusion matrix relative to the important zone
    conf_matrix_important = \
        confusion_matrix(
            segmented_img[IMPORTANT_ZONE[0][0]:IMPORTANT_ZONE[0][1],
                          IMPORTANT_ZONE[1][0]:IMPORTANT_ZONE[1][1]],
            ground_truth_mask[IMPORTANT_ZONE[0][0]:IMPORTANT_ZONE[0][1],
                              IMPORTANT_ZONE[1][0]:IMPORTANT_ZONE[1][1]]
        )

    return conf_matrix_all, conf_matrix_important


def diff(input_img_mask: np.ndarray,
         ground_truth_mask: np.ndarray) -> np.ndarray:
    """Calculates the "diff" image of the segmentation result
    against the ground truth.

    The "diff" image is a color image, where:
        - black pixels are the true negatives,
        - white pixels are the true positives,
        - red pixels are the false positives,
        - green pixels are the false negatives.

    Args:
        input_img_mask: The resulting mask from the segmentation.
        ground_truth_mask: The ground truth mask.

    Returns:
        The "diff" image.
    """

    # initialize diff image to all black pixels (true negative)
    diff_img = np.zeros((*ground_truth_mask.shape[:2], 3), dtype=np.uint8)

    # short names for code cleaness
    iim = input_img_mask
    gtm = ground_truth_mask

    # iim - gtm = 255 implies false positive (red)
    diff_img[np.subtract(iim, gtm, dtype=np.int16) == 255] = [0, 0, 255]
    # iim - gtm = -255 implies false negative (green)
    diff_img[np.subtract(iim, gtm, dtype=np.int16) == -255] = [0, 255, 0]
    # iim + gtm = 2*255 implies true positive (white)
    diff_img[np.add(iim, gtm, dtype=np.int16) == 2*255] = [255, 255, 255]
    # iim + gtm = 0 implies true negative (black) (already black)
    # diff_img[np.add(iim, gtm, dtype=np.int16) == 0] = [0, 0, 0]

    return diff_img


def diff_save(algorithm: segmentation.SegmentationAlgorithm,
              input_img_path: str,
              ground_truth_mask_path: str,
              output_path: str,
              params: Any) -> None:
    """Segments an image and calculates the "diff" image of the
    segmentation result against the ground truth, and save it to output_path.

    The "diff" image is a color image, where:
        - black pixels are the true negatives,
        - white pixels are the true positives,
        - red pixels are the false positives,
        - green pixels are the false negatives.

    Args:
        algorithm: The segmentation algorithm to use.
        input_img_path: The path of the image to segment.
        ground_truth_mask_path: The path of the ground truth mask.
        output_path: The path in which to store the "diff" image.
        params: Json object that contains user tunable parameters.
    """

    # load the input image and the ground truth mask
    input_image, ground_truth_mask = \
        load_ground_truth(input_img_path, ground_truth_mask_path)

    # perform segmentation
    segmented_img = segmentation.image_segmentation(algorithm,
                                                    input_image,
                                                    params)

    # compute the diff image
    diff_img = diff(segmented_img, ground_truth_mask)

    # store the diff image
    cv.imwrite(output_path, diff_img)


def _fix_ground_truth_mask(ground_truth_mask: np.ndarray) -> None:
    """Fix ground truth image mask (since some are not binary)."""

    # put to 0 all values strictly lower than 255
    ground_truth_mask[ground_truth_mask < 255] = 0
