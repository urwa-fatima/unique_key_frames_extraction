import os
import re
import json
import numpy as np
from logging import Logger
from typing import List , Union
import matplotlib.pyplot as plt
from .frame_extractor_types import FrameExtractionEvaluationMetrics as EvaluationMetrics

class FrameExtractionEvaluator:
    """
    Evaluation system for frame extraction methods using range-based ground truth.
    """
    
    def __init__(
        self, 
        gt_root: str, 
        method_root: str
    )-> None:
        """
        Initialize frame extraction evaluator.
        
        :param gt_root (str): Path to folder containing video folders with ground truth ranges
        :param method_root (str): Path to folder with video/method/keyframe_XXXX.png structure
        
        :return None:
        """
        self.gt_root = gt_root
        self.method_root = method_root
        self.ground_truth = self._extract_ground_truth_ranges()
        self.method_outputs = self._extract_method_frames()
        
        Logger.info("Evaluation initialization complete")

    def _extract_ground_truth_ranges(
        self
    ) -> dict[str, List[tuple[int, int]]]:
        """
        Extract ground truth frame ranges from folder structure.
        
        :return dict[str, List[tuple[int, int]]]: Dictionary mapping video names to Lists of ground truth frame range tuples
        """
        ground_truth = {}
        for video_name in os.listdir(self.gt_root):
            video_path = os.path.join(self.gt_root, video_name)
            if os.path.isdir(video_path):
                ranges = []
                for filename in os.listdir(video_path):
                    if filename.endswith('.png'):
                        match = re.match(r"frame_(\d+)\s*-\s*frame_(\d+)\.png", filename)
                        if match:
                            start, end = int(match.group(1)), int(match.group(2))
                            ranges.append((start, end))
                if ranges:
                    ground_truth[video_name] = sorted(ranges)
        return ground_truth

    def _extract_method_frames(self) -> dict[str, List[int]]:
        """
        Extract frame indices of the method keyframe outputs, excluding debug folders.

        :return dict[str, List[int]]: Dictionary mapping 'video_name/method_name' keys to Lists of extracted frame numbers
        """
        method_frames = {}
        for video_name in os.listdir(self.method_root):
            video_path = os.path.join(self.method_root, video_name)
            if os.path.isdir(video_path):
                for method_name in os.listdir(video_path):
                    method_path = os.path.join(video_path, method_name)
                    if os.path.isdir(method_path) and method_name != 'debug':
                        key = f"{video_name}/{method_name}"
                        frames = []
                        for filename in os.listdir(method_path):
                            if filename.startswith('keyframe_') and filename.endswith('.png'):
                                match = re.search(r"keyframe_(\d+)\.png", filename)
                                if match:
                                    frames.append(int(match.group(1)))
                        if frames:
                            method_frames[key] = sorted(frames)
        return method_frames

    def _evaluate_method(
        self,
        gt_ranges: List[tuple[int, int]],
        extracted_frames: List[int]
    ) -> EvaluationMetrics:
        """
        Evaluate a single method against ground truth ranges.
        
        :param gt_ranges (List[tuple[int, int]]): List of ground truth frame ranges as (start, end) tuples
        :param extracted_frames (List[int]): List of frame indices extracted by the method
        
        :return: EvaluationMetrics object containing precision, recall, F1 score and analysis data
        """
        if not gt_ranges:
            result = EvaluationMetrics(
                precision=0.0, recall=0.0, f1_score=0.0,
                true_positives=0, false_positives=len(extracted_frames),
                false_negatives=0, total_extracted=len(extracted_frames),
                total_ranges=0, range_analysis=[],
                false_positive_frames=extracted_frames.copy() if extracted_frames else []
            )
            return result

        range_analysis = []
        matched_ranges = 0

        for i, (start, end) in enumerate(gt_ranges):
            hits = [f for f in extracted_frames if start <= f <= end]
            hit_count = len(hits)

            if hits:
                matched_ranges += 1
                status = "HIT"
            else:
                status = "MISSED"

            range_analysis.append({
                'range_id': i + 1,
                'start': start,
                'end': end,
                'frames_detected': hits,
                'count': hit_count,
                'status': status
            })

        false_positive_frames = []
        for frame in extracted_frames:
            is_inside_any_range = any(start <= frame <= end for start, end in gt_ranges)
            if not is_inside_any_range:
                false_positive_frames.append(frame)

        true_positives = matched_ranges
        false_negatives = len(gt_ranges) - matched_ranges
        false_positives = len(false_positive_frames)

        precision = true_positives / len(extracted_frames) if extracted_frames else 0.0
        recall = true_positives / len(gt_ranges) if gt_ranges else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        result =  EvaluationMetrics(
            precision=precision, recall=recall, f1_score=f1_score,
            true_positives=true_positives, false_positives=false_positives,
            false_negatives=false_negatives, total_extracted=len(extracted_frames),
            total_ranges=len(gt_ranges), range_analysis=range_analysis,
            false_positive_frames=false_positive_frames
        )
        return result

    def evaluate_all_methods(self) -> dict[str, dict[str, EvaluationMetrics]]:
        """
        Evaluate all methods across all videos.
        
        :return dict[str, dict[str, EvaluationMetrics]]: Nested dictionary with video names as keys, method names as subkeys, and EvaluationMetrics as values
        """
        results = {}
        Logger.info("Starting evaluation process")
        
        for method_key, extracted_frames in self.method_outputs.items():
            video_name, method_name = method_key.split('/')
            if video_name in self.ground_truth:
                gt_ranges = self.ground_truth[video_name]
                metrics = self._evaluate_method(gt_ranges, extracted_frames)
                
                if video_name not in results:
                    results[video_name] = {}
                results[video_name][method_name] = metrics
        
        Logger.info("Evaluation process complete")
        return results

    def find_best_methods(
        self,
        results: dict[str, dict[str, EvaluationMetrics]]
    ) -> dict:
        """
        Find the best performing method for each video and overall.
        
        :param results (dict[str, dict[str, EvaluationMetrics]]): Nested dictionary from evaluate_all_methods with video/method/metrics structure
        
        :return dict: Dictionary with 'per_video' winners, 'overall' best method, and 'averages' F1 scores
        """
        method_scores = {}
        video_winners = {}
        
        for video_name, video_results in results.items():
            if video_results:
                best_method = max(video_results.keys(),
                                key=lambda k: video_results[k].f1_score)
                video_winners[video_name] = best_method
                for method_name, metrics in video_results.items():
                    if method_name not in method_scores:
                        method_scores[method_name] = []
                    method_scores[method_name].append(metrics.f1_score)

        method_averages = {}
        for method_name, scores in method_scores.items():
            method_averages[method_name] = np.mean(scores)
        
        overall_best = max(method_averages.keys(), key=lambda k: method_averages[k]) if method_averages else None

        result =  {
            'per_video': video_winners,
            'overall': overall_best,
            'averages': method_averages
        }
        return result

    def _print_contextual_analysis(
        self, 
        gt_ranges: List[tuple[int, int]],
        range_analysis: List[dict],
        false_positive_frames: List[int]
    ) -> None:
        """
        Print range analysis with false positives in temporal context.
    
        :param gt_ranges (List[tuple[int, int]]): List of ground truth frame ranges as (start, end) tuples
        :param range_analysis (List[dict]): List of dictionaries containing per-range detection results
        :param false_positive_frames (List[int]): List of frame indices that are false positives
        
        :return: None
        """
        range_info_map = {info['range_id']: info for info in range_analysis}
        false_positive_frames.sort()

        for i, (gt_start, gt_end) in enumerate(gt_ranges):
            range_id = i + 1

            if i == 0:
                fps_before = [fp for fp in false_positive_frames if fp < gt_start]
                if fps_before:
                    print(f"    False Positive Range (1 - {gt_start-1}): {fps_before}")
            else:
                prev_end = gt_ranges[i-1][1]
                fps_between = [fp for fp in false_positive_frames if prev_end < fp < gt_start]
                if fps_between:
                    print(f"    False Positive Range ({prev_end+1} - {gt_start-1}): {fps_between}")

            if range_id in range_info_map:
                range_info = range_info_map[range_id]
                start, end = range_info['start'], range_info['end']
                count, status = range_info['count'], range_info['status']
                frames = range_info['frames_detected']

                if count == 0:
                    print(f"    GT Range {range_id} ({start}-{end}): MISSED")
                elif count == 1:
                    print(f"    GT Range {range_id} ({start}-{end}): PERFECT - frame {frames[0]}")
                else:
                    print(f"    GT Range {range_id} ({start}-{end}): MULTIPLE - {count} frames {frames}")

            if i == len(gt_ranges) - 1:
                fps_after = [fp for fp in false_positive_frames if fp > gt_end]
                if fps_after:
                    print(f"    False Positive Range ({gt_end+1} - end): {fps_after}")

    def print_detailed_results(self, results: dict[str, dict[str, EvaluationMetrics]]) -> None:
        """
        Print detailed results showing method performance in alphabetical order,
        with the best method clearly marked.

        :param results (dict[str, dict[str, EvaluationMetrics]]): Nested dictionary with video names as keys, method names as subkeys, and EvaluationMetrics as values

        :return: None
        """
        best_methods = self.find_best_methods(results)

        print(f"\n" + "=" * 70)
        print("DETAILED RESULTS BY VIDEO")
        print("=" * 70)

        for video_name, video_results in results.items():
            if not video_results:
                continue
            print(f"\n{video_name.upper()}:")
            print("-" * 40)

            best_method = best_methods['per_video'].get(video_name, None)

            for method in sorted(video_results.keys()):
                metrics = video_results[method]
                winner_mark = " <- BEST" if method == best_method else ""
                print(f"  {method:14s}: P={metrics.precision:.3f}, R={metrics.recall:.3f}, F1={metrics.f1_score:.3f}{winner_mark}")

            print(f"  Winner: {best_method}")

        print(f"\n" + "=" * 70)
        print("PER-RANGE ANALYSIS WITH CONTEXTUAL FALSE POSITIVES")
        print("=" * 70)

        for video_name, video_results in results.items():
            if not video_results:
                continue

            print(f"\n{video_name.upper()} - Range Detection Details:")
            print("-" * 50)

            gt_ranges = self.ground_truth[video_name]
            print(f"Ground Truth Ranges: {len(gt_ranges)} total")
            for i, (start, end) in enumerate(gt_ranges):
                print(f"  Range {i + 1}: frames {start}-{end}")

            print("\nMethod Performance by Range with Contextual False Positives:")

            for method in sorted(video_results.keys()):
                metrics = video_results[method]
                print(f"\n  {method.upper()}:")
                self._print_contextual_analysis(gt_ranges, metrics.range_analysis, metrics.false_positive_frames)

        print(f"\n" + "=" * 70)
        print("OVERALL METHOD RANKING")
        print("=" * 70)

        if 'averages' in best_methods:
            sorted_overall = sorted(best_methods['averages'].items(), key=lambda x: x[1], reverse=True)
            for i, (method, avg_f1) in enumerate(sorted_overall):
                rank = i + 1
                winner_mark = " <- RECOMMENDED" if i == 0 else ""
                print(f"  {rank}. {method:12s}: {avg_f1:.3f} average F1{winner_mark}")

        if 'per_video' in best_methods:
            winner_counts = {}
            for winner in best_methods['per_video'].values():
                winner_counts[winner] = winner_counts.get(winner, 0) + 1

            print(f"\nMethod Wins by Video Count:")
            total_videos = len(best_methods['per_video'])
            for method, count in sorted(winner_counts.items(), key=lambda x: x[1], reverse=True):
                percentage = (count / total_videos) * 100 if total_videos > 0 else 0
                print(f"  {method:12s}: {count}/{total_videos} videos ({percentage:.1f}%)")

        overall_recommendation = best_methods.get('overall', 'None')
        print(f"\nFINAL RECOMMENDATION: Use '{overall_recommendation}' as default method")

    def create_visualizations(
        self,
        results: dict[str, dict[str, EvaluationMetrics]], 
        output_dir: str = "frame_extractor_evaluation_results"
    ) -> None:
        """
        Create visualizations showing performance.
        
        :param results (dict[str, dict[str, EvaluationMetrics]]): Nested dictionary with video names as keys, method names as subkeys, and EvaluationMetrics as values
        :param output_dir (str): Directory path where visualization files will be saved
        
        :return: None
        """
        os.makedirs(output_dir, exist_ok=True)

        viz_data = []
        for video_name, video_results in results.items():
            for method_name, metrics in video_results.items():
                viz_data.append({
                    'Video': video_name,
                    'Method': method_name,
                    'F1_Score': metrics.f1_score,
                    'Precision': metrics.precision,
                    'Recall': metrics.recall
                })

        if not viz_data:
            Logger.warning("No results to visualize")
            return

        # Method comparison
        method_scores = {}
        for item in viz_data:
            method_name = item['Method']
            if method_name not in method_scores:
                method_scores[method_name] = []
            method_scores[method_name].append(item['F1_Score'])

        method_avg = {method: np.mean(scores) for method, scores in method_scores.items()}
        sorted_methods = sorted(method_avg.items(), key=lambda x: x[1], reverse=True)

        plt.figure(figsize=(10, 6))
        methods, scores = zip(*sorted_methods)
        bars = plt.bar(methods, scores, color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D'])
        plt.title('Overall Method Performance\n(Average F1 Score across all videos)',
                 fontsize=14, fontweight='bold')
        plt.ylabel('Average F1 Score')
        plt.ylim(0, max(scores) * 1.1 if max(scores) > 0 else 1)

        for bar, value in zip(bars, scores):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

        plt.tight_layout()
        plt.savefig(f"{output_dir}/overall_method_ranking.png", dpi=150, bbox_inches='tight')
        plt.close()

        videos = List(set(item['Video'] for item in viz_data))
        methods_List = List(set(item['Method'] for item in viz_data))
        videos.sort()  # Sort for consistent ordering
        methods_List.sort()  # Sort for consistent ordering
        
        matrix = []
        for video in videos:
            row = []
            for method in methods_List:
                # Find F1 score for this video/method combination
                score = None
                for item in viz_data:
                    if item['Video'] == video and item['Method'] == method:
                        score = item['F1_Score']
                        break
                row.append(score if score is not None else 0)
            matrix.append(row)

        matrix = np.array(matrix)
        
        plt.figure(figsize=(12, max(6, len(videos) * 0.5)))
        im = plt.imshow(matrix, cmap='plasma', aspect='auto', vmin=0, vmax=1)
        
        plt.colorbar(im, label='F1 Score')
        plt.xticks(range(len(methods_List)), methods_List, rotation=45)
        plt.yticks(range(len(videos)), videos)
        plt.xlabel('Method')
        plt.ylabel('Video')
        plt.title('Performance by Video and Method\n(Lighter Color = Better Performance)',
                fontsize=14, fontweight='bold')
        
        # Add text annotations showing which method wins per video
        best_methods = self.find_best_methods(results)
        for i, video in enumerate(videos):
            # Find best method for this video
            best_method_for_video = best_methods['per_video'].get(video, None)
            best_j = None
            if best_method_for_video and best_method_for_video in methods_List:
                best_j = methods_List.index(best_method_for_video)
            
            for j, method in enumerate(methods_List):
                value = matrix[i, j]
                if value > 0:
                    text = f'{value:.2f}'
                    if j == best_j and value > 0:
                        text += ' [BEST]'
                    
                    plt.text(j, i, text, ha='center', va='center',
                        color='white' if value < 0.5 else 'black',
                        fontweight='bold' if j == best_j else 'normal',
                        fontsize=8 if j == best_j else 9)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/per_video_performance.png", dpi=150, bbox_inches='tight')
        plt.close()


        Logger.info(f"Visualizations saved to: {output_dir}/")
    
    def save_results_as_json(
        self, 
        results: dict[str, dict[str, EvaluationMetrics]],
        output_dir: str
    ) -> None:
        """
        Save detailed evaluation results, including per-range analysis, as a JSON file.

        Enforces strict structure: raises error if required keys like 'averages', 'per_video', or 'overall' are missing
        to help with debugging during development.

        :param results (dict[str, dict[str, EvaluationMetrics]]): Evaluation results from `evaluate_all_methods()`. Nested dictionary with video names as keys, method names as subkeys, and EvaluationMetrics as values
        :param output_dir: Path to the folder to save the json file
        
        :return None:
        """
        os.makedirs(output_dir, exist_ok=True)
        best_methods = self.find_best_methods(results)

        for key in ["averages", "per_video", "overall"]:
            if key not in best_methods:
                raise KeyError(f"Missing key '{key}' in best_methods. Evaluation may have failed.")

        output = {
            "videos": {},
            "overall": {
                "average_f1_scores": best_methods["averages"],
                "per_video_winners": best_methods["per_video"],
                "win_counts": {},
                "recommended_method": best_methods["overall"]
            }
        }

        # Count wins per method explicitly
        for winner in best_methods["per_video"].values():
            if winner not in output["overall"]["win_counts"]:
                output["overall"]["win_counts"][winner] = 0
            output["overall"]["win_counts"][winner] += 1

        # Serialize per-video results
        for video_name, video_results in results.items():
            if not video_results:
                continue

            best_method = best_methods["per_video"][video_name]

            video_entry = {
                "methods": {},
                "best_method": best_method
            }

            for method_name, metrics in video_results.items():
                video_entry["methods"][method_name] = {
                    "precision": metrics.precision,
                    "recall": metrics.recall,
                    "f1_score": metrics.f1_score,
                    "true_positives": metrics.true_positives,
                    "false_positives": metrics.false_positives,
                    "false_negatives": metrics.false_negatives,
                    "total_extracted": metrics.total_extracted,
                    "total_ranges": metrics.total_ranges,
                    "range_analysis": metrics.range_analysis,
                    "false_positive_frames": metrics.false_positive_frames
                }

            output["videos"][video_name] = video_entry

        # Save to file
        output_file = os.path.join(output_dir, "eval_output.json")

        with open(output_file, "w") as f:
            json.dump(output, f, indent=2)

        Logger.info(f"Results written to {output_file}")

def run_evaluation(
    gt_root: str, 
    method_root: str, 
    output_dir: str = "frame_extractor_evaluation_results"
)-> Union[dict[str, dict[str, EvaluationMetrics]], None]:
    """
    Main entry point for evaluation.
    
    :param gt_root (str): Path to folder containing video folders with ground truth ranges
    :param method_root (str): Path to method outputs with video/method/keyframe_XXXX.png structure
    :param output_dir (str): Directory where results will be saved
    
    :return dict[str, dict[str, EvaluationMetrics]] | None: Evaluation results for further analysis, or None if no results found
    """
    Logger.info("Starting Frame Extraction Method Evaluation")
    
    evaluator = FrameExtractionEvaluator(gt_root, method_root)
    results = evaluator.evaluate_all_methods()

    if not results:
        Logger.error("No results found. Check your folder structure and ground truth data.")
        return None

    evaluator.print_detailed_results(results)
    evaluator.create_visualizations(results, output_dir)
    evaluator.save_results_as_json(results, output_dir=output_dir)

    Logger.info(f"Evaluation complete! Results saved to: {output_dir}")
    return results