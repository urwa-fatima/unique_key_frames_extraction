import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Union, List
from .frame_extractor_types import KeyFrameResult
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from .base_unique_frame_extractor import BaseUniqueFrameExtractor


class KMeansFrameExtractor(BaseUniqueFrameExtractor):
    """
    Extract key frames by clustering frame features with KMeans and choosing
    the frame closest to each centroid.
    """

    def __init__(
        self,
        frames_dir: str,
        debug: bool = False,
        n_clusters: Union [int, None ]= None,
        k_min: int = 2,
        k_max: int = 15,
    ) -> None:
        """
        Initialize the K-means based frame extractor.
        
        :param frames_dir (str): Directory of extracted frame images
        :param debug (bool): If True, selected key frames will be saved to unique_frames directory
        :param n_clusters (int | None): Fixed number of clusters (None for automatic selection)
        :param k_min (int): Minimum number of clusters for automatic selection
        :param k_max (int): Maximum number of clusters for automatic selection
        
        :return: None
        """
        super().__init__(frames_dir, debug = debug)
        self.n_clusters: int = n_clusters
        self.k_min: int = k_min
        self.k_max: int = k_max
        self.random_state: int = 0

    def extract_features(self, frame: np.ndarray) -> np.ndarray:
        """
        Extract DCT-based features from a frame for clustering analysis.
        
        :param frame (np.ndarray): Input frame (H×W×3 BGR image as uint8 arrays)
        
        :return np.ndarray: 256-dimensional feature vector representing the frame
        """
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (256, 256))
        imf = np.float64(img) / 255.0
        dst = cv2.dct(imf)
        dst = dst[:16, :16]
        features = dst.reshape(256)

        return features

    def _choose_k(
        self,
        features: np.ndarray,
        k_min: int = 2,
        k_max: int = 15
    ) -> int:
        """
        Automatically select optimal number of clusters using silhouette score.
        
        :param features (np.ndarray): 2D array of shape (n_frames, n_features) containing
                                 extracted features for all frames
        :param k_min (int): Minimum number of clusters to try (automatically adjusted to be ≥2)
        :param k_max (int): Maximum number of clusters to try (automatically capped by frame count)
        
        :return int: Optimal k value with highest silhouette score, or fallback value if
                    clustering fails
        
        :raises ValueError: If features array is empty or has invalid shape
        """

        # Ensure valid range
        max_possible_k = features.shape[0] - 1
        k_min = max(2, min(k_min, max_possible_k))
        k_max = min(k_max, max_possible_k)

        if k_min > k_max:  # Not enough frames for clustering

            return min(2, features.shape[0])

        best_k, best_score = k_min, -1.0

        for k in range(k_min, k_max + 1):
            try:
                kmeans = KMeans(
                    n_clusters = k,
                    random_state = self.random_state,
                    n_init = 10
                )
                labels = kmeans.fit_predict(features)

                unique_labels = len(set(labels))
                if unique_labels >= 2:
                    score = silhouette_score(features, labels)
                    if score > best_score:
                        best_k, best_score = k, score

            except (ValueError, RuntimeError):
                continue  # Skip problematic k values

        return best_k

    def find_key_frames(self) -> KeyFrameResult:
        """
        Cluster all frames using K-means and return one representative per cluster.

        :return KeyFrameResult: Object containing key frame indices and Image objects
        """
        features = np.stack([self.extract_features(f) for f in self.frames])

        if self.n_clusters is None:
            k = self._choose_k(
                features,
                k_min = self.k_min,
                k_max = self.k_max
            )

        else:
            k = self.n_clusters

        km = KMeans(n_clusters = k, random_state = self.random_state)
        labels = km.fit_predict(features)
        centers = km.cluster_centers_

        key_indices: List[int] = []
        for cid in range(k):
            idxs = np.flatnonzero(labels == cid)
            if len(idxs) > 0:
                dists = np.linalg.norm(features[idxs] - centers[cid], axis = 1)
                rep = int(idxs[np.argmin(dists)])
                key_indices.append(rep)

        key_indices.sort()

        key_images = [cv2.imread(self.frame_paths[i]) for i in key_indices]
        result = KeyFrameResult(indices = key_indices, frames = key_images)

        if self.debug:
            self._debug_save(
                labels = labels,
                key_indices = key_indices,
                k_cluster = k
            )

        return result

    def _debug_save(
        self,
        labels: np.ndarray,
        key_indices: List[int],
        k_cluster: int
    ) -> None:
        """
        Save debug output including key frames and cluster visualization.
        
        :param labels (np.ndarray): Cluster labels assigned by K-means
        :param key_indices (List[int]): Indices of selected key frames
        :param k_cluster (int): Number of clusters used
        
        :return: None
        """
        root, video_name = os.path.split(self.frames_dir)
        parent = os.path.dirname(root)
        unique_root = os.path.join(parent, "unique_frames")
        debug_dir = os.path.join(unique_root, video_name)
        frame_dir = os.path.join(debug_dir, self.method_name)
        plot_dir = os.path.join(debug_dir, "debug")

        self.save_key_frames(out_dir = frame_dir, key_indices = key_indices)
        self._plot_clusters(plot_dir, labels, k_cluster, key_indices)

    def _plot_clusters(
        self,
        out_dir: str,
        labels: np.ndarray,
        k: int,
        key_indices: List[int]
    ) -> None:
        """
        Create scatter plot showing cluster assignment with colors and key frames.
        
        :param out_dir (str): Directory to save the cluster plot
        :param labels (np.ndarray): Cluster labels for each frame
        :param k (int): Number of clusters used
        :param key_indices (List[int]): Indices of selected key frames (already closest to centroids)
        
        :return: None
        
        :raises OSError: If output directory cannot be created
        """
        os.makedirs(out_dir, exist_ok = True)
        plot_path = os.path.join(out_dir, "kmeans_clusters.png")

        fig, ax = plt.subplots(figsize = (15, 8))

        colors = plt.cm.Set3(np.linspace(0, 1, k))
        frame_indices = np.arange(len(labels))

        for cluster_id in range(k):
            mask = labels == cluster_id
            cluster_frames = frame_indices[mask]

            ax.scatter(
                cluster_frames,
                [cluster_id] * len(cluster_frames),
                c = [
                    colors[cluster_id]
                ],
                alpha = 0.7,
                s = 30,
                label = f'Cluster {cluster_id} ({len(cluster_frames)} frames)',
                edgecolors = 'black',
                linewidths = 0.5
            )

        key_labels = [labels[i] for i in key_indices]
        ax.scatter(
            key_indices,
            key_labels,
            c = 'red',
            s = 200,
            marker = '*',
            edgecolors = 'black',
            linewidths = 2,
            label = f'Key Frames/Centroids ({len(key_indices)})',
            zorder = 5
        )

        for idx in key_indices:
            ax.annotate(
                f'{idx}',
                (idx,
                    labels[idx]),
                xytext = (0,
                            15),
                textcoords = 'offset points',
                fontsize = 9,
                fontweight = 'bold',
                ha = 'center',
                va = 'bottom',
                bbox = dict(
                    boxstyle = 'round,pad=0.2',
                    facecolor = 'yellow',
                    alpha = 0.8
                )
            )

        ax.set_xlabel("Frame Index", fontsize = 12, fontweight = 'bold')
        ax.set_ylabel("Cluster ID", fontsize = 12, fontweight = 'bold')
        ax.set_title(
            f"K-Means Clustering (k={k})\nRed Stars = Selected Key Frames",
            fontsize = 14,
            fontweight = 'bold'
        )
        ax.legend(
            bbox_to_anchor = (1.05,
                                1),
            loc = 'upper left',
            fontsize = 10
        )
        ax.grid(True, alpha = 0.3)
        ax.set_ylim(-0.5, k - 0.5)

        plt.tight_layout()
        plt.savefig(plot_path, dpi = 150, bbox_inches = 'tight')
        plt.close(fig)