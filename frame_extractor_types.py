import numpy as np
from typing import List
from pydantic import BaseModel
from pydantic import ConfigDict

class KeyFrameResult(BaseModel):
    indices: List[int]
    frames: List[np.ndarray]

    model_config = ConfigDict(arbitrary_types_allowed=True)

class FrameExtractionEvaluationMetrics(BaseModel):
    """
    Container for evaluation metrics
    """
    precision: float
    recall: float
    f1_score: float
    true_positives: int
    false_positives: int
    false_negatives: int
    total_extracted: int
    total_ranges: int
    range_analysis: List[dict]
    false_positive_frames: List[int]