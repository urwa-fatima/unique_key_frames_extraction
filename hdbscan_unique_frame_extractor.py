import os
import cv2
import numpy as np
import hdbscan
import matplotlib.pyplot as plt
from typing import Union, List
from logging import Logger
from .frame_extractor_types import KeyFrameResult
from .base_unique_frame_extractor import BaseUniqueFrameExtractor


class HDBSCANFrameExtractor(BaseUniqueFrameExtractor):
    """
    Extract key frames by clustering frame features with HDBSCAN and choosing
    the most representative frame from each cluster.
    
    Uses density-based clustering to automatically discover natural groupings
    of similar frames, then selects the frame closest to each cluster's centroid.
    """

    def __init__(
        self,
        frames_dir: str,
        debug: bool = False,
        min_cluster_size: int = 10,
        min_samples: Union [int,None] = None,
    ) -> None:
        """
        Initialize the HDBSCAN-based frame extractor.
        
        :param frames_dir (str): Directory of extracted frame images
        :param debug (bool): If True, selected key frames will be saved to unique_frames directory
        :param min_cluster_size (int): Minimum number of frames required to form a cluster
        :param min_samples (int | None): Minimum samples in neighborhood for core point (None for auto)
        
        :return: None
        """
        super().__init__(frames_dir, debug = debug)
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples

    def extract_features(self, frame: np.ndarray) -> np.ndarray:
        """
        Extract DCT-based features from a frame for clustering analysis.
        
        :param frame (np.ndarray): Input frame (H×W×3 BGR image)
        
        :return np.ndarray: 256-dimensional feature vector representing the frame
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (256, 256))
        img_float = np.float64(resized) / 255.0
        dct_coeffs = cv2.dct(img_float)
        features = dct_coeffs[:16, :16].reshape(256)

        return features

    def find_key_frames(self) -> KeyFrameResult:
        """
         Cluster frame features with HDBSCAN and select representative frames.

        :return KeyFrameResult: Object containing key frame indices and Image objects
        """

        features = np.stack([self.extract_features(f) for f in self.frames])

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size = self.min_cluster_size,
            min_samples = self.min_samples,
            gen_min_span_tree = True,
        ).fit(features)

        labels = clusterer.labels_

        key_indices = []
        unique_labels = sorted(set(labels))

        for cluster_id in unique_labels:
            if cluster_id == -1:  # Skip noise points
                continue

            cluster_mask = labels == cluster_id
            cluster_indices = np.where(cluster_mask)[0]
            cluster_features = features[cluster_mask]

            centroid = np.mean(cluster_features, axis = 0)

            distances = np.linalg.norm(cluster_features - centroid, axis = 1)
            closest_idx_in_cluster = np.argmin(distances)
            representative_frame_idx = cluster_indices[closest_idx_in_cluster]

            key_indices.append(int(representative_frame_idx))

        key_indices.sort()

        key_images = [cv2.imread(self.frame_paths[i]) for i in key_indices]
        result = KeyFrameResult(indices = key_indices, frames = key_images)

        if self.debug:
            self._debug_save(labels, key_indices, clusterer)

        return result

    def _debug_save(
        self,
        labels: np.ndarray,
        key_indices: List[int],
        clusterer: hdbscan.HDBSCAN
    ) -> None:
        """
        Save debug output including key frames and cluster visualizations.
        
        :param labels (np.ndarray): Cluster labels assigned by HDBSCAN
        :param key_indices (List[int]): Indices of selected key frames
        :param clusterer (hdbscan.HDBSCAN): Fitted HDBSCAN clusterer object
        
        :return: None
        """
        root, video_name = os.path.split(self.frames_dir)
        parent = os.path.dirname(root)
        unique_root = os.path.join(parent, "unique_frames")
        debug_dir = os.path.join(unique_root, video_name)
        frame_dir = os.path.join(debug_dir, self.method_name)
        plot_dir = os.path.join(debug_dir, "debug")

        self.save_key_frames(out_dir = frame_dir, key_indices = key_indices)

        self._plot_cluster_timeline(labels, key_indices, plot_dir)
        # self._plot_cluster_dendogram(clusterer, plot_dir)
        # self._save_cluster_stats(labels, key_indices, plot_dir)

    def _plot_cluster_timeline(
        self,
        labels: np.ndarray,
        key_indices: List[int],
        out_dir: str
    ) -> None:
        """
        Create timeline plot showing cluster progression over time with key frame labeling.
        
        :param labels (np.ndarray): Cluster labels for each frame
        :param key_indices (List[int]): Indices of selected key frames
        :param out_dir (str): Directory to save the timeline plot
        
        :return: None
        """
        os.makedirs(out_dir, exist_ok = True)

        plt.figure(figsize = (16, 8))

        # Create color map for clusters
        unique_labels = sorted(set(labels))
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
        color_map = {
            label: colors[i]
            for i, label in enumerate(unique_labels)
        }

        frame_indices = np.arange(len(labels))

        for label in unique_labels:
            mask = labels == label

            if label == -1:  # Noise points
                plt.scatter(
                    frame_indices[mask],
                    labels[mask],
                    c = 'red',
                    alpha = 0.7,
                    s = 25,
                    label = 'Noise/Transitions',
                    marker = 'o',
                    edgecolors = 'darkred',
                    linewidths = 0.5
                )

            else:  # Cluster points
                plt.scatter(
                    frame_indices[mask],
                    labels[mask],
                    c = [
                        color_map[label]
                    ],
                    alpha = 0.8,
                    s = 25,
                    label = f'UI State {label}',
                    edgecolors = 'black',
                    linewidths = 0.3
                )

        if key_indices:
            key_labels = [labels[i] for i in key_indices]

            # Plot key frame markers
            plt.scatter(
                key_indices,
                key_labels,
                c = 'black',
                s = 150,
                marker = '*',
                edgecolors = 'white',
                linewidths = 2,
                label = f'Key Frames ({len(key_indices)})',
                zorder = 5
            )

            # Add frame number labels above each key frame
            for idx in key_indices:
                plt.annotate(
                    f'f: {idx}',
                    (idx,
                        labels[idx]),
                    xytext = (0,
                                20),
                    textcoords = 'offset points',
                    fontsize = 10,
                    fontweight = 'bold',
                    ha = 'center',
                    va = 'bottom',
                    bbox = dict(
                        boxstyle = 'round,pad=0.3',
                        facecolor = 'gray',
                        alpha = 0.8
                    ),
                    arrowprops = dict(
                        arrowstyle = '->',
                        connectionstyle = 'arc3,rad=0'
                    )
                )

        # Add vertical lines to separate major cluster regions
        cluster_changes = []
        for i in range(1, len(labels)):
            if labels[i] != labels[i - 1]:
                cluster_changes.append(i)

        for change_point in cluster_changes:
            plt.axvline(
                x = change_point,
                color = 'gray',
                linestyle = '--',
                alpha = 0.5,
                linewidth = 1,
                zorder = 1
            )

        plt.xlabel(
            "Frame Index (Video Timeline)",
            fontsize = 12,
            fontweight = 'bold'
        )
        plt.ylabel("UI State / Cluster ID", fontsize = 12, fontweight = 'bold')
        plt.title(
            f"Application Flow Timeline - HDBSCAN Clustering\n"
            f"({len(key_indices)} Key Frames from {len(labels)} Total Frames)",
            fontsize = 14,
            fontweight = 'bold'
        )

        plt.legend(
            bbox_to_anchor = (1.05,
                                1),
            loc = 'upper left',
            fontsize = 10
        )
        plt.grid(True, alpha = 0.3, linestyle = '-', linewidth = 0.5)

        # Add summary statistics as text
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = (labels == -1).sum()
        stats_text = f"Statistics:\n• {n_clusters} UI States\n• {n_noise} Transition Frames\n• {len(key_indices)} Key Frames"

        plt.text(
            0.02,
            0.98,
            stats_text,
            transform = plt.gca().transAxes,
            fontsize = 10,
            verticalalignment = 'top',
            bbox = dict(
                boxstyle = 'round',
                facecolor = 'lightblue',
                alpha = 0.8
            )
        )

        # Set y-axis to show all cluster IDs clearly
        if len(unique_labels) > 0:
            plt.ylim(min(unique_labels) - 0.5, max(unique_labels) + 0.5)

        plt.tight_layout()
        plt.savefig(
            os.path.join(
                out_dir,
                "hdbscan_timeline.png"
            ),
            dpi = 150,
            bbox_inches = 'tight'
        )
        plt.close()

    def _plot_cluster_dendogram(
        self,
        clusterer: hdbscan.HDBSCAN,
        out_dir: str
    ) -> None:
        """
        Plot the HDBSCAN cluster hierarchy dendogram.
        
        :param clusterer (hdbscan.HDBSCAN): Fitted HDBSCAN clusterer object
        :param out_dir (str): Directory to save the dendogram plot
        
        :return: None
        """
        try:
            plt.figure(figsize = (15, 8))
            clusterer.condensed_tree_.plot(
                select_clusters = True,
                selection_palette = 'tab10'
            )
            plt.title("HDBSCAN Condensed Tree")
            plt.tight_layout()
            plt.savefig(
                os.path.join(
                    out_dir,
                    "hdbscan_dendogram.png"
                ),
                dpi = 150,
                bbox_inches = 'tight'
            )
            plt.close()

        except Exception as e:
            Logger.warning(f"Could not create dendogram: {e}")

    def _save_cluster_stats(
        self,
        labels: np.ndarray,
        key_indices: List[int],
        out_dir: str
    ) -> None:
        """
        Save detailed clustering statistics to text file.
        
        :param labels (np.ndarray): Cluster labels for each frame
        :param key_indices (List[int]): Indices of selected key frames
        :param out_dir (str): Directory to save the statistics file
        
        :return: None
        """
        unique_labels, counts = np.unique(labels, return_counts = True)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = counts[unique_labels == -1][0] if -1 in unique_labels else 0

        stats = {
            'total_frames': len(labels),
            'n_clusters': n_clusters,
            'n_noise_points': n_noise,
            'min_cluster_size': self.min_cluster_size,
            'min_samples': self.min_samples,
            'key_frames_selected': len(key_indices),
            'key_frame_indices': key_indices,
            'cluster_sizes': {}
        }

        # Add cluster size information
        for label, count in zip(unique_labels, counts):
            if label != -1:
                stats['cluster_sizes'][f'cluster_{label}'] = int(count)

        # Save to file
        stats_file = os.path.join(out_dir, 'hdbscan_stats.txt')
        with open(stats_file, 'w') as f:
            f.write("HDBSCAN Clustering Statistics\n")
            f.write("=" * 30 + "\n\n")
            for key, value in stats.items():
                if key != 'cluster_sizes':
                    f.write(f"{key}: {value}\n")

            f.write("\nCluster Sizes:\n")
            for cluster, size in stats['cluster_sizes'].items():
                f.write(f"  {cluster}: {size} frames\n")

            Logger.info(
                f"Clustering complete: {n_clusters} clusters, {len(key_indices)} key frames"
            )