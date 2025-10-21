import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from typing import List
from .frame_extractor_types import KeyFrameResult
from .base_unique_frame_extractor import BaseUniqueFrameExtractor


class DifferenceFrameExtractor(BaseUniqueFrameExtractor):
    """
    Frame extractor that identifies key frames at moments of significant visual change.
    """

    def __init__(
        self,
        frames_dir: str,
        debug: bool = False,
        diff_threshold: float = 0.2,
        min_distance: int = 10,
    ):
        """
        Initialize the difference-based frame extractor.
        
        :param frames_dir (str): Directory of extracted frame images
        :param debug (bool): If True, selected key frames will be saved to unique_frames directory
        :param diff_threshold (float): Minimum difference threshold for peak detection (default = 0.2). (Typical range: 0.1-0.5)
        :param min_distance (int): Minimum frames between detected peaks to avoid clustering
        
        :return: None
        """
        super().__init__(frames_dir, debug = debug)
        self.diff_threshold = diff_threshold
        self.min_distance = min_distance

    def compute_frame_difference(
        self,
        img1: np.ndarray,
        img2: np.ndarray
    ) -> float:
        """
        Calculate the mean absolute difference between two consecutive frames.
        
        :param img1 (np.ndarray): First frame as BGR image (uint8 arrays)
        :param img2 (np.ndarray): Second frame as BGR image (uint8 arrays)
        
        :return float: Mean absolute difference value (higher = more different)
        """
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray1, gray2)
        score = np.mean(diff)

        return score

    def find_key_frames(self) -> KeyFrameResult:
        """
        Extract key frames by finding peaks in frame difference values.
              
        :return KeyFrameResult: Object containing key frame indices and Image objects
        """
        diffs: List[float] = []
        for i in range(1, len(self.frames)):
            diffs.append(
                self.compute_frame_difference(
                    self.frames[i - 1],
                    self.frames[i]
                )
            )

        diffs = np.array(diffs)
        # auto_thr = diffs.mean() + 2 * diffs.std()

        peaks, props = find_peaks(
            diffs,
            # height= auto_thr, #self.diff_threshold,
            distance=self.min_distance,
            prominence=0.1

        )

        # Convert peak indices to frame indices
        key_indices = [int(p + 1) for p in peaks]

        key_images = [cv2.imread(self.frame_paths[i]) for i in key_indices]

        result = KeyFrameResult(indices = key_indices, frames = key_images)

        if self.debug:
            self._debug_save(diffs, key_indices)

        return result

    def _debug_save(self, diffs: List[float], key_indices: List[int]) -> None:
        """
        Save key frame images and difference visualization for debugging.
        
        :param diffs (List[float]): Frame-to-frame difference values
        :param key_indices (List[int]): Indices of detected key frames
        
        :return: None
        """
        root, vid = os.path.split(self.frames_dir)
        parent = os.path.dirname(root)
        debug_dir = os.path.join(parent, "unique_frames", vid)
        frame_dir = os.path.join(debug_dir, self.method_name)
        plot_dir = os.path.join(debug_dir, "debug")

        self.save_key_frames(out_dir = frame_dir, key_indices = key_indices)
        self.visualize_frame_differences(
            diffs = diffs,
            key_indices = key_indices,
            out_dir = plot_dir
        )

    def visualize_frame_differences(
        self,
        diffs: List[float],
        key_indices: List[int],
        out_dir: str
    ) -> None:
        """
        Create visualization plot showing difference curve with detected peaks.
        
        :param diffs (List[float]): Frame-to-frame difference values
        :param key_indices (List[int]): Indices of detected key frames  
        :param out_dir (str): Directory to save the visualization plot
        
        :return: None
        """

        os.makedirs(out_dir, exist_ok = True)
        plt.figure(figsize = (12, 4))
        xs = np.arange(len(diffs))
        plt.plot(xs, diffs, label = "mean abs-diff")
        # mark peaks
        peak_positions = [
            p for p in (np.asarray(key_indices) - 1) if 0 <= p < len(diffs)
        ]
        plt.plot(
            peak_positions,
            np.asarray(diffs)[peak_positions],
            "rx",
            label = "peaks"
        )
        plt.axhline(
            self.diff_threshold,
            color = "r",
            linestyle = "--",
            label = f"thr={self.diff_threshold}"
        )
        # set x-ticks every 20
        tick_locs = np.arange(0, len(diffs), 20)
        plt.xticks(tick_locs)
        plt.xlabel("Frame‐pair index")
        plt.ylabel("Mean abs-diff")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "diff_peaks.png"))
        plt.close()