import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, List
from .frame_extractor_types import KeyFrameResult


class IUniqueFrameExtractor(ABC):
    """
    Interface for unique key frame extractor.
    """

    @abstractmethod
    def load_frames(self) -> None:
        """
        Load extracted frames of the video.
        
        :return None
        """
        pass

    @abstractmethod
    def find_key_frames(self) -> KeyFrameResult:
        """
        Compute and return the unique key frames and their indicies.

        :return KeyFrameResult: An object with List of key frames and their indices
        """
        pass

    @abstractmethod
    def save_key_frames(
        self,
        out_dir: str,
        key_indices: Optional[List[int]] = None,
        images: Optional[List[np.ndarray]] = None
    ) -> None:
        """
        Save the unique key frames to output_dir folder.
        
        :param out_dir (str): The folder path to save the images
        :param key_indices (Optional[List[int]]): Either provide the key frame indicies to save.
        :param images: (Optional[List[np.ndarray]]): Provide the List of Images of the type np.array

        :retun None:
        """
        pass