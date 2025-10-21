import os
import numpy as np
import subprocess
from logging import Logger
from typing import List, Dict
from .base_unique_frame_extractor import BaseUniqueFrameExtractor
from .action_unique_frame_extractor import ActionCompletionFrameExtractor
from .difference_unique_frame_extractor import DifferenceFrameExtractor
from .hdbscan_unique_frame_extractor import HDBSCANFrameExtractor
from .kmeans_unique_frame_extractor import KMeansFrameExtractor

def extract_frames(video_path: str, output_dir: str) -> str:
    """
    Extract frames of a video.

    :param video_path (str): Path to the video
    :param output_dir (str): Path to output folder for extracted frames

    :return str: Path to where the extracted frames are stored.
    """
    base_path = os.path.basename(video_path)
    video_name: str = os.path.splitext(base_path)[0]
    frame_output_dir: str = os.path.join(output_dir, video_name)
    os.makedirs(frame_output_dir, exist_ok = True)
    output_pattern = os.path.join(frame_output_dir, "frame_%04d.png")
    subprocess.run(['ffmpeg', '-i', video_path, output_pattern], check = True)

    return frame_output_dir

# def extract_frames(video_path, output_dir):
#     os.makedirs(output_dir, exist_ok=True)
#     vidcap = cv2.VideoCapture(video_path)
#     frame_num = 1

#     while True:
#         success, image = vidcap.read()
#         if not success:
#             break
#         video_name = os.path.splitext(os.path.basename(video_path))[0]
#         output_frame_dir = os.path.join(output_dir, video_name)
#         os.makedirs(output_frame_dir, exist_ok=True)
#         frame_path = os.path.join(output_frame_dir, f"frame_{frame_num:05d}.jpg")
#         cv2.imwrite(frame_path, image)
#         frame_num += 1

#     vidcap.release()
#     print(f"Extracted {frame_num} frames to {output_frame_dir}")

#     return output_frame_dir


class FrameExtractor:
    """
    Creating frame extractor with the available methods
    """

    _extractors = {
        'action': ActionCompletionFrameExtractor,
        'difference': DifferenceFrameExtractor,
        'kmeans': KMeansFrameExtractor,
        'hdbscan': HDBSCANFrameExtractor
    }

    # Parameter specifications for each method
    _valid_params = {
        'action': [
            'frames_dir',
            'debug',
            'diff_threshold',
            'required_frame_stability'
        ],
        'difference': [
            'frames_dir',
            'debug',
            'diff_threshold',
            'min_distance'
        ],
        'kmeans': [
            'frames_dir',
            'debug',
            'n_clusters',
            'k_min',
            'k_max'
        ],
        'hdbscan': [
            'frames_dir',
            'debug',
            'min_cluster_size',
            'min_samples'
        ]
    }

    @classmethod
    def create(
        cls,
        method: str,
        frames_dir: str,
        **kwargs
    ) -> BaseUniqueFrameExtractor:
        """
        Create a frame extractor instance.

        :param method: The extraction method to use ('action', 'difference', 'kmeans', 'hdbscan')
        :param frames_dir: Directory containing extracted frames
        :param **kwargs: Method-specific parameters:
            Common parameters (all methods):
            - debug (bool, default=False): Enable debug mode to save frames and visualizations
                        
            'action' method parameters:
            - diff_threshold (float, default=0.17): Threshold for detecting frame changes
            - required_frame_stability (int, default=5): Consecutive stable frames needed
            
            'difference' method parameters:
            - diff_threshold (float, default=0.2): Threshold for detecting significant differences
            - min_distance (int, default=10): Minimum distance between consecutive key frames

            'hdbscan' method parameters:
            - min_cluster_size (int, default=10): Minimum size of clusters
            - min_samples (int|None, default=None): Minimum samples in a cluster
            
            'kmeans' method parameters:
            - n_clusters (int|None, default=None): Number of clusters (auto-determined if None)
            - k_min (int, default=2): Minimum clusters when auto-selecting
            - k_max (int, default=15): Maximum clusters when auto-selecting

        :return BaseUniqueFrameExtractor: instance of the base frame extractor class
        :raises ValueError: If method is not available
        """
        if method not in cls._extractors:
            available = ', '.join(cls._extractors.keys())

            raise ValueError(
                f"Unknown method: {method}. Available: {available}"
            )

        if method in cls._valid_params:
            user_param = set(kwargs.keys())
            method_param = set(cls._valid_params[method])
            invalid_params = user_param - method_param
            if invalid_params:
                Logger.warning(
                    f"Warning: Unknown parameters for '{method}': {invalid_params}"
                )
                # Removing invalid params so they don't cause errors
                for param in invalid_params:
                    kwargs.pop(param, None)

        extractor = cls._extractors[method](frames_dir, **kwargs)

        return extractor

    @classmethod
    def available_methods(cls) -> Dict[str, List[str]]:
        """
        Get List of available extraction methods.

        :return: Dictionary with method names as keys and parameter Lists as values
        """
        # method_List = List(cls._extractors.keys())
        method_list = cls._valid_params

        return method_list