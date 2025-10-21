import os
import cv2
import numpy as np
from logging import Logger
from typing import Optional, List
from .frame_extractor_types import KeyFrameResult
from .iunique_frame_extractor import IUniqueFrameExtractor


class BaseUniqueFrameExtractor(IUniqueFrameExtractor):
    """
    Base class providing common functionality for video frame extraction methods.
    
    Note: Subclasses must implement the find_key_frames() method with their specific
    extraction algorithm (action completion, difference-based, etc.)
    """

    def __init__(
        self,
        frames_dir: str,
        debug: bool = False
    ) -> None:
        """
        Initialize the frame extractor with the directory containing frames

        :param frames_dir (str): Directory of extracted frame images
        :param debug (bool): if True, selected key frames will be saved to unique_frames directory

        :return None
        """
        self.frames_dir: str = frames_dir
        self.debug: bool = debug
        self.frame_paths: List[str] = []
        self.frames: List[np.ndarray] = []
        method_name: str = self.__class__.__name__
        self.method_name = method_name.replace("FrameExtractor", "").lower()
        self.load_frames()

    def load_frames(self) -> None:
        """
        Load all frames from the directory and sort them by frame number.
        
        :return: None
        """
        files = [
            f for f in os.listdir(self.frames_dir)
            if f.lower().endswith((".png", "jpg", "jpeg"))
        ]

        files.sort(key = lambda x: int(x.split("_")[1].split(".")[0]))
        self.frame_paths = [os.path.join(self.frames_dir, f) for f in files]
        self.frames = [cv2.imread(p) for p in self.frame_paths]

    def find_key_frames(self) -> KeyFrameResult:
        """
        Compute and return the unique key frames and their indicies.

        :return KeyFrameResult: An object with List of key frames and their indices
        :raise NotImplementedError: When the method is not implemented in the child classes.
        """

        raise NotImplementedError("Implement `find_key_frames`")

    def _save_key_frame_from_indices(
        self,
        out_dir: str,
        indices: List[int]
    ) -> None:
        """
        Save key frames by their indices as PNG files in out_dir.

        :param out_dir (str): Directory path to write key frames into
        :param indices (List[int]): List of frame indices to save

        :return None:
        """

        for idx in indices:
            new_name = f"keyframe_{idx:04d}.png"
            out_path = os.path.join(out_dir, new_name)
            cv2.imwrite(out_path, self.frames[idx])

    def _save_key_frame_from_images(
        self,
        out_dir: str,
        images: List[np.ndarray]
    ) -> None:
        """
        Save a List of images (arrays) as PNGs in `out_dir`.

        :param out_dir (str): Directory path to write images
        :param images (List[np.ndarray]): List of images to save

        :return None: 
        """
        for i, img in enumerate(images):
            out_path = os.path.join(out_dir, f"keyframe_{i:04d}.png")
            if isinstance(img, np.ndarray):
                cv2.imwrite(out_path, img)
            else:
                raise TypeError(f"Cannot save object of type {type(img)}")

    def save_key_frames(
        self,
        out_dir: str,
        key_indices: Optional[List[int]] = None,
        images: Optional[List[np.ndarray]] = None,
    ) -> None:
        """
        Save either selected frames by index or given image List.

        :param out_dir (str): the folder path for saving images
        :param key_indices (Optional[List[int]]): If provided, save the images at the indices to the output folder
        :param images (Optional[List[Union[np.ndarray, Image]]]): If provided, save the images to the output folder

        :return None: 
        :raise ValueError: if neither argument is given
        """
        os.makedirs(out_dir, exist_ok = True)

        if key_indices is not None:
            self._save_key_frame_from_indices(out_dir, key_indices)

        elif images is not None:
            self._save_key_frame_from_images(out_dir, images)

        else:

            raise ValueError(
                "Must provide either `key_indices` or `images` to save."
            )

    def _calculate_content_complexity(self, frame: np.ndarray) -> float:
        """
        Calculate content complexity score combining histogram entropy and edge density.
        Higher scores indicate more content-rich frames.
        
        :param frame (np.ndarray): Input frame as numpy array

        :return float: Content complexity score (0-1, higher = more complex)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # histogram entropy (measures information content)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        hist_norm = hist / (hist.sum() + 1e-8)

        # entropy: -sum(p * log(p))
        entropy = -np.sum(hist_norm * np.log(hist_norm + 1e-8))
        entropy_normalized = entropy / 8.0  # Max entropy for 8-bit image is ~8

        # edge density (measures structural content)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size

        # Combine entropy and edge density
        # Entropy captures tonal variation, edge density captures structural content
        complexity_score = (entropy_normalized * 0.6 + edge_density * 0.4)

        # Clamp to [0, 1]
        complexity_score_min = min(complexity_score, 1.0)

        return complexity_score_min

    def _calculate_adaptive_threshold(
        self,
        complexity_scores: List[float]
    ) -> float:
        """
        Calculate adaptive threshold based on the distribution of complexity scores.
        Uses statistical analysis to find frames that are significantly less complex.
        
        :param complexity_scores (List[float]): List of complexity scores for all frames

        :return float: Threshold value for filtering
        """
        scores = np.array(complexity_scores)

        q1 = np.percentile(scores, 25)
        q2 = np.percentile(scores, 50)
        q3 = np.percentile(scores, 75)

        # Calculate IQR and use it to set threshold
        iqr = q3 - q1

        # If there is a good spread in the data, use Q1 - 0.5*IQR as threshold
        # If data is tightly clustered, use a percentage of the median

        if iqr > 0.1:  # Good spread in complexity scores
            threshold = q1 - 0.5 * iqr

        else:
            threshold = q2 * 0.6

        # Ensure threshold is reasonable (not too low or too high)
        min_threshold = np.min(scores) + 0.1 * (
            np.max(scores) - np.min(scores)
        )
        # Never set threshold above median
        max_threshold = q2

        threshold = np.clip(threshold, min_threshold, max_threshold)

        return threshold

    def remove_empty_frames(
        self,
        initial_keyframes: KeyFrameResult
    ) -> KeyFrameResult:
        """
        Remove empty/loading frames using content complexity analysis.
        
        :param initial_keyframes (KeyFrameResult): Initial List of key frames and their indices
        
        :return KeyFrameResult: Filtered List of key frames without empty or loading frames
        """
        indices = initial_keyframes.indices
        frames = initial_keyframes.frames

        complexity_scores = []

        for i, idx in enumerate(indices):
            arr = self.frames[idx]
            complexity = self._calculate_content_complexity(arr)
            complexity_scores.append(complexity)

            if self.debug:
                Logger.info(f"Frame {idx}: complexity = {complexity:.4f}")

        threshold = self._calculate_adaptive_threshold(complexity_scores)

        if self.debug:
            Logger.info(f"Adaptive threshold: {threshold:.4f}")

        kept_indices = []
        kept_frames = []

        for i, complexity in enumerate(complexity_scores):
            if complexity >= threshold:
                kept_indices.append(indices[i])
                kept_frames.append(frames[i])

        # Safety checks:
        # Case 1: if no frames pass the threshold, return all original frames
        if len(kept_frames) == 0:
            if self.debug:
                Logger.info(
                    "No frames passed threshold - returning all original frames"
                )

            return initial_keyframes

        # Case 2: If too many frames were filtered out (less than 30%), a false positive scenario so return initialy keyframes
        min_keep_ratio = 0.3
        if len(kept_frames) < len(frames) * min_keep_ratio:
            if self.debug:
                Logger.info(
                    f"Too many frames filtered ({len(kept_frames)}/{len(frames)}) - returning all original frames"
                )

            return initial_keyframes

        if self.debug:
            Logger.info(
                f"Filtered frames: {len(frames)} -> {len(kept_frames)}"
            )

        result = KeyFrameResult(indices = kept_indices, frames = kept_frames)

        return result

    def prune_unique_frames(
        self,
        initial_keyframes: KeyFrameResult
    ) -> KeyFrameResult:
        """
        Second pass filtering using LLM to remove redundant or low-quality frames.

        :param initial_keyframes (KeyFrameResult): Initial set of key frames and their indices from extraction method

        :return KeyFrameResult: Refined set of key frames with redundant frames removed
        """
        # TODO: Implement LLM-based frame pruning
        # KEY REQUIREMENTS:
        # 1. BATCH PROCESSING: Split into groups of ≤10 images (LLM limit)
        # 2. FRAME REFERENCING: Give each frame unique ID ("Frame_001", etc.)
        # 3. PROMPT ENGINEERING: Use prompts to identify frames TO KEEP
        # 4. RESPONSE PARSING: Extract frame IDs from LLM response
        # 5. ERROR HANDLING: Return original frames if LLM fails
        #
        # IMPLEMENTATION STEPS:
        # - Create system and user prompts in the prompts.json file.
        # - Split frames into batches of 8-10 images
        # - Call self._lmm_call() for each batch
        # - Parse responses to get frames to keep
        # - Combine results and return filtered KeyFrameResult

        # sys_prompt = self.prompts["sys_keyframes_pruner"]
        # user_prompt = self.prompts["user_keyframes_pruner"]

        images = List(zip(initial_keyframes.indices, initial_keyframes.frames))
        # lmm_response = self._lmm_call(sys_prompt, user_prompt, images)

        raise NotImplementedError(
            "LLM-based frame pruning not yet implemented - see detailed TODO above"
        )

    # def _lmm_call(
    #     self,
    #     system_prompt: str,
    #     user_prompt: str,
    #     images: List[Image]
    # ) -> str:
    #     """
    #     Generates a response from the model based on the provided system prompt, user prompt, and images.

    #     :param system_prompt (str): The system's initial prompt to set the context.
    #     :param user_prompt (str): The user's prompt or query.
    #     :param images (List[Image]): A List of images to be included in the user prompt.

    #     :return str: The model's response to the provided prompts and images.
    #     """
    #     system_prompt = MultimodalMessage(
    #         role = "system",
    #         content = [
    #             system_prompt
    #         ],
    #     )

    #     query_message = MultimodalMessage(
    #         role = "user",
    #         content = [user_prompt] + images
    #     )
    #     model_messages = [system_prompt, query_message]
    #     response = self.model.predict(model_messages)

    #     return response