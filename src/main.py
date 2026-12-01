"""
This module is the CLI entry point that coordinates loading, estimation, export,
and dashboard generation.
"""

import argparse
from pathlib import Path

from src.data_writing import write_csv
from src.dataset_loader import Loader
from src.demographic_estimator import SUPPORTED_ESTIMATORS, analyze_image, analyze_video
from src.logger import setup_logger
from src.visualization import Visualizer, dashboard_name_for


def main():
    logger = setup_logger()
    logger.info("DiversityLens Started...")

    parser = argparse.ArgumentParser(
        description="Audit demographic distributions in image and video face datasets."
    )
    parser.add_argument(
        "--path", default="tests/data", type=str, help="Path to the dataset directory."
    )
    parser.add_argument(
        "--output",
        default="Demographic_Results.csv",
        type=str,
        help="Path to the output CSV file.",
    )
    parser.add_argument(
        "--estimator",
        default="fairface",
        choices=SUPPORTED_ESTIMATORS,
        type=str,
        help="Demographic attribute estimator: 'fairface' (ONNX ResNet-34, default) or 'deepface'.",
    )
    parser.add_argument(
        "--fairface-model",
        default=None,
        type=str,
        help=(
            "Optional local path to a FairFace ONNX model file "
            "(auto-downloaded and SHA-256 verified if omitted)."
        ),
    )
    parser.add_argument(
        "--detector-backend",
        default="retinaface",
        type=str,
        help="DeepFace detector backend (e.g. retinaface, opencv, mtcnn, ssd).",
    )
    parser.add_argument(
        "--min-confidence",
        default=0.9,
        type=float,
        help="Minimum face confidence to keep a detection (0 disables filtering).",
    )
    parser.add_argument(
        "--video-frame-step",
        default=1,
        type=int,
        help="Analyze every n-th video frame (1 analyzes all frames).",
    )

    args = parser.parse_args()
    path = args.path
    output_file = args.output
    estimator = args.estimator
    fairface_model = args.fairface_model
    detector_backend = args.detector_backend
    min_confidence = args.min_confidence
    video_frame_step = args.video_frame_step

    logger.info("Analyzing the folder: %s", path)
    logger.info(
        "Estimator: %s | Detector backend: %s | Min confidence: %.2f | Video frame step: %d",
        estimator,
        detector_backend,
        min_confidence,
        video_frame_step,
    )

    loader = Loader(path)
    try:
        found_images = loader.find_images()
        found_videos = loader.find_videos()
    except FileNotFoundError as exc:
        logger.error("Dataset directory error: %s", exc)
        return

    logger.info("Total %d images found.", len(found_images))
    logger.info("Total %d videos found.", len(found_videos))

    all_results = []

    for image_path in found_images:
        try:
            result_list = analyze_image(
                image_path,
                detector_backend=detector_backend,
                min_confidence=min_confidence,
                estimator=estimator,
                fairface_model=fairface_model,
            )
            if result_list:
                all_results.extend(result_list)
                logger.info(
                    "[OK] %s -> %d faces detected.", image_path.name, len(result_list)
                )
            else:
                logger.warning("[SKIP] No face found in %s", image_path.name)
        except Exception as exc:
            logger.error("Error processing %s: %s", image_path.name, exc)

    if found_videos:
        logger.info("Found %d videos to analyze.", len(found_videos))
        for video_path in found_videos:
            try:
                result_list = analyze_video(
                    video_path,
                    skip_frames=video_frame_step,
                    detector_backend=detector_backend,
                    min_confidence=min_confidence,
                    estimator=estimator,
                    fairface_model=fairface_model,
                )
                if result_list:
                    all_results.extend(result_list)
                    logger.info(
                        "[OK] %s -> %d faces detected.", video_path.name, len(result_list)
                    )
                else:
                    logger.warning("[SKIP] No face found in %s", video_path.name)
            except Exception as exc:
                logger.error("Error processing %s: %s", video_path.name, exc)

    if all_results:
        logger.info("Saving %d results to %s...", len(all_results), output_file)
        try:
            write_csv(output_file, all_results)
            logger.info("Starting visualization...")
            output_dir = Path(output_file).parent
            viz = Visualizer(
                all_results,
                output_dir,
                dashboard_name=dashboard_name_for(output_file),
            )
            viz.plot_charts()
        except Exception as exc:
            logger.error("Output generation error: %s", exc)
    else:
        logger.warning("No data to save.")


if __name__ == "__main__":
    main()
