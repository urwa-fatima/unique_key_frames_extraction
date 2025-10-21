import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List
from .frame_extractor_types import KeyFrameResult
from .base_unique_frame_extractor import BaseUniqueFrameExtractor


class ActionCompletionFrameExtractor(BaseUniqueFrameExtractor):

    def __init__(
        self,
        frames_dir: str,
        debug: bool = False,
        diff_threshold: float = 0.17,
        required_frame_stability: int = 5
    ):
        """
        Initialize the frame extractor with the directory containing frames

        :param frames_dir (str): Directory of extracted frame images
        :param debug (bool): If True, selected key frames will be saved to unique_frames directory (default = False).
        :param diff_threshold (float): Threshold for detecting significant frame changes (default = 0.17).
                                       Values typically range from 0.1-0.3:
                                        - 0.1-0.16: Very sensitive (detects small UI changes)
                                        - 0.17-0.2: Balanced (good for typical UI interactions)  
                                        - 0.3-0.5: Less sensitive (only major scene changes)
        :param required_frame_stability (int): Number of consecutive frames below threshold required to confirm action completion.
                                               (default = 5)
                                               Typical values:
                                                - 3-5: Quick actions, fast transitions
                                                - 5-7: Standard UI interactions
                                                - 8-10: Slow animations, gradual changes

        :return None:
        """
        super().__init__(frames_dir, debug=debug)
        self.diff_threshold = diff_threshold
        self.required_frame_stability = required_frame_stability

    def compute_frame_difference(
        self,
        img1: np.ndarray,
        img2: np.ndarray
    ) -> float:
        """
        Compute the average pixel difference between two consecutive frames.
        
        :param img1 (np.ndarray): First frame as BGR image (shape: H×W×3, dtype: uint8)
        :param img2 (np.ndarray): Second frame as BGR image (shape: H×W×3, dtype: uint8)

        :return float: Average pixel difference
        """
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray1, gray2)

        return np.mean(diff)

    def find_key_frames(self) -> KeyFrameResult:
        """
        Extract key frames representing completed actions in the video sequence.
        
        :return KeyFrameResult: Frames and their indices showing completed actions
        """
        # Calculate differences - same as difference method
        diffs = []
        for i in range(1, len(self.frames)):
            diff = self.compute_frame_difference(
                self.frames[i - 1],
                self.frames[i]
            )
            diffs.append(diff)

        # Find stability after changes
        indices = []
        change_detected = False
        stable_count = 0

        for i, diff in enumerate(diffs):
            if diff > self.diff_threshold:
                # Big change detected - reset stability counter
                change_detected = True
                stable_count = 0

            elif change_detected:
                # Potential stability period after a change
                if diff <= self.diff_threshold:
                    stable_count += 1
                    if stable_count >= self.required_frame_stability:
                        # Stability confirmed - action completed
                        key_frame_idx = i + 1  # +1 because diffs is offset by 1
                        indices.append(key_frame_idx)
                        change_detected = False
                        stable_count = 0

                else:
                    # Not stable enough yet
                    stable_count = 0

        # Load images for key frames
        images = [cv2.imread(self.frame_paths[i]) for i in indices]
        result = KeyFrameResult(indices = indices, frames = images)

        if self.debug:
            self._debug_save(diffs, indices)

        return result

    def _debug_save(self, diffs: List[float], key_indices: List[int]) -> None:
        """
        Save debug outputs including key frame images and analysis visualizations.

        :param diffs (List[float]): List of frame-to-frame difference values computed
                                   by the algorithm. Length is (total_frames - 1).
        :param key_indices (List[int]): List of frame indices where action completions
                                       were detected by the algorithm.
        
        :return: None
        """
        root, video_name = os.path.split(self.frames_dir)
        parent = os.path.dirname(root)
        unique_root = os.path.join(parent, "unique_frames")
        debug_dir = os.path.join(unique_root, video_name)
        frame_dir = os.path.join(debug_dir, self.method_name)
        plot_dir = os.path.join(debug_dir, "debug")

        # Save key frames
        self.save_key_frames(out_dir = frame_dir, key_indices = key_indices)

        # Save plot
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
        Create a comprehensive visualization of the action completion detection process.
        

        :param diffs (List[float]): Frame-to-frame difference values. Each value
                                   represents the average pixel difference between
                                   consecutive frames.
        :param key_indices (List[int]): Frame indices where action completions were
                                       detected. These will be marked on the plot.
        :param out_dir (str): Directory path where the visualization plot will be saved.
                             Directory will be created if it doesn't exist.
        
        :return: None
        """
        os.makedirs(out_dir, exist_ok = True)

        plt.figure(figsize = (15, 6))
        xs = np.arange(len(diffs))

        # Plot differences
        plt.plot(xs, diffs, 'b-', label = "Frame differences", alpha = 0.7)

        # Mark threshold
        plt.axhline(
            self.diff_threshold,
            color = "r",
            linestyle = "--",
            label = f"Change threshold ({self.diff_threshold})"
        )

        # Mark action completion points
        if key_indices:
            # Adjust for diffs array offset
            completion_points = [
                idx - 1 for idx in key_indices
                if idx > 0 and idx - 1 < len(diffs)
            ]

            if completion_points:
                plt.plot(
                    completion_points,
                    [diffs[i] for i in completion_points],
                    "go",
                    markersize = 10,
                    label = f"Action completions ({len(key_indices)})"
                )

        # Add stability visualization
        self._add_stability_regions(diffs, plt.gca())

        plt.xlabel("Frame pair index")
        plt.ylabel("Mean frame difference")
        plt.title(
            f"Action Completion Detection (stability={self.required_frame_stability} frames)"
        )
        plt.legend()
        plt.grid(True, alpha = 0.3)
        plt.tight_layout()

        plt.savefig(
            os.path.join(
                out_dir,
                "action_completion.png"
            ),
            dpi = 150,
            bbox_inches = 'tight'
        )
        plt.close()

    def _add_stability_regions(self, diffs, ax):
        """
        Add visual indicators for stability regions to the difference plot.
        
        :param diffs (List[float]): Frame-to-frame difference values used to identify
                               stable regions below the threshold
        :param ax (matplotlib.axes.Axes): Matplotlib axes object to add the stability
                                        region highlighting to
        
        :return: None
        
        """
        stable_regions = []
        current_stable_start = None

        for i, diff in enumerate(diffs):
            if diff <= self.diff_threshold:
                if current_stable_start is None:
                    current_stable_start = i

            else:
                if current_stable_start is not None:
                    stable_regions.append((current_stable_start, i - 1))
                    current_stable_start = None

        # Handle case where stability continues to end
        if current_stable_start is not None:
            stable_regions.append((current_stable_start, len(diffs) - 1))

        # Highlight stability regions
        for start, end in stable_regions:
            if end - start + 1 >= self.required_frame_stability:
                ax.axvspan(
                    start,
                    end,
                    alpha = 0.2,
                    color = 'green',
                    label = 'Stability regions'
                    if start == stable_regions[0][0] else ""
                )