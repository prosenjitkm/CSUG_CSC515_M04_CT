"""Image filtering comparison for impulse noise removal.

This script loads the project image, applies mean, median, and Gaussian
filters using 3x3, 5x5, and 7x7 kernels, and saves a 3x4 comparison
subplot grid for visual inspection.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any


DEFAULT_SMALL_SIGMA = 0.8
DEFAULT_LARGE_SIGMA = 1.5
KERNEL_SIZES = (3, 5, 7)
DEFAULT_LOG_FILE = Path(__file__).with_name("filter_processing.log")

LOGGER = logging.getLogger(__name__)

# Third-party modules are loaded lazily after dependency checks at runtime.
cv2: Any = None
matplotlib: Any = None
plt: Any = None


def main() -> None:
    # Step 1: Parse command-line arguments.
    args = parse_args()

    # Step 2: Ensure required third-party dependencies exist on this machine.
    ensure_and_load_dependencies()

    # Step 3: Initialize logging first so all following steps are captured.
    configure_logging(args.log_file, args.log_level)
    LOGGER.info("Starting filter comparison pipeline")

    # Step 4: Resolve the image path (CLI path or GUI picker).
    selected_image_path = resolve_image_path(args.image)
    LOGGER.info(
        "Arguments | image=%s output=%s sigma_small=%s sigma_large=%s log_file=%s log_level=%s",
        selected_image_path,
        args.output,
        args.sigma_small,
        args.sigma_large,
        args.log_file,
        args.log_level,
    )

    # Step 5: Validate sigma settings.
    if args.sigma_small <= 0 or args.sigma_large <= 0:
        LOGGER.error(
            "Invalid sigma values: sigma_small=%s sigma_large=%s",
            args.sigma_small,
            args.sigma_large,
        )
        raise ValueError("Gaussian sigma values must be greater than 0.")

    # Step 6: Load image and build the comparison figure.
    image = load_image(selected_image_path)
    figure = build_figure(image, args.sigma_small, args.sigma_large)

    # Step 7: Ensure output folder exists and write image to disk.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=200, bbox_inches="tight")
    plt.close(figure)

    LOGGER.info("Saved comparison figure to: %s", args.output)
    LOGGER.info("Pipeline completed successfully")
    print(f"Saved comparison figure to: {args.output}")
    print(f"Saved run logs to: {args.log_file}")


# ------------------------------ Helper utilities ------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare mean, median, and Gaussian filters on the project image."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Path to the image. If omitted, a file picker opens.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("filter_comparison.png"),
        help="Where to save the subplot figure.",
    )
    parser.add_argument(
        "--sigma-small",
        type=float,
        default=DEFAULT_SMALL_SIGMA,
        help="First Gaussian sigma value used for all kernel sizes.",
    )
    parser.add_argument(
        "--sigma-large",
        type=float,
        default=DEFAULT_LARGE_SIGMA,
        help="Second Gaussian sigma value used for all kernel sizes.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=DEFAULT_LOG_FILE,
        help="Path to the log file.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging verbosity level.",
    )
    return parser.parse_args()


def ensure_and_load_dependencies() -> None:
    """Install missing third-party packages and import them."""
    package_by_module = {
        "cv2": "opencv-python",
        "matplotlib": "matplotlib",
        "numpy": "numpy",
    }

    missing_packages: list[str] = []
    for module_name, package_name in package_by_module.items():
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError:
            missing_packages.append(package_name)

    if missing_packages:
        unique_packages = sorted(set(missing_packages))
        print(f"Installing missing dependencies: {', '.join(unique_packages)}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", *unique_packages])

    global cv2, matplotlib, plt
    cv2 = importlib.import_module("cv2")
    matplotlib = importlib.import_module("matplotlib")
    matplotlib.use("Agg")
    plt = importlib.import_module("matplotlib.pyplot")


def resolve_image_path(cli_image_path: Path | None) -> Path:
    """Use CLI image path when provided, otherwise open a file picker."""
    if cli_image_path is not None:
        return cli_image_path

    selected_path = pick_image_path()
    if selected_path is None:
        raise RuntimeError("No image selected. Please select a file or pass --image.")
    return selected_path


def pick_image_path() -> Path | None:
    """Open a GUI file picker and return the selected image path."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception as error:
        raise RuntimeError(
            "Image picker is unavailable on this system. Please pass --image <path>."
        ) from error

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    file_path = filedialog.askopenfilename(
        title="Select an image",
        initialdir=str(Path(__file__).parent),
        filetypes=[
            ("Image files", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()

    if not file_path:
        return None
    return Path(file_path)


def configure_logging(log_file: Path, log_level: str) -> None:
    """Configure console and file log handlers for this run."""
    # Ensure parent folder exists before creating file handler.
    log_file.parent.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    root_logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Stream handler gives live feedback in terminal.
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # File handler persists the full run history for submission/debugging.
    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)


def load_image(image_path: Path):
    # Validate the image path early to fail fast with a clear message.
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Read image as-is so grayscale/color input is handled automatically.
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"OpenCV could not load the image: {image_path}")

    LOGGER.info("Loaded image: %s | shape=%s", image_path, image.shape)
    return image


def to_display_image(image):
    # Keep grayscale unchanged for plotting.
    if len(image.shape) == 2:
        return image, "gray"

    # Convert OpenCV's BGR/BGRA to RGB/RGBA for Matplotlib display.
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), None

    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA), None

    return image, None


def apply_filters(image, kernel_size: int, sigma: float):
    LOGGER.debug("Applying filters for kernel=%sx%s sigma=%s", kernel_size, kernel_size, sigma)

    # Mean filter performs simple local averaging.
    mean_filtered = cv2.blur(image, (kernel_size, kernel_size))
    # Median filter is generally strong for impulse (salt-and-pepper) noise.
    median_filtered = cv2.medianBlur(image, kernel_size)
    # Gaussian filter applies weighted smoothing controlled by sigma.
    gaussian_filtered = cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        sigmaX=sigma,
        sigmaY=sigma,
    )
    return mean_filtered, median_filtered, gaussian_filtered


def build_figure(image, sigma_small: float, sigma_large: float):
    LOGGER.info("Building comparison figure with kernel sizes: %s", KERNEL_SIZES)

    # Create a 3x4 grid: rows=kernel sizes, columns=filter variants.
    fig, axes = plt.subplots(len(KERNEL_SIZES), 4, figsize=(18, 12))
    if len(KERNEL_SIZES) == 1:
        axes = [axes]

    column_titles = [
        "Mean",
        "Median",
        f"Gaussian\nσ = {sigma_small:g}",
        f"Gaussian\nσ = {sigma_large:g}",
    ]

    # Determine the colormap behavior from input image type.
    _, cmap = to_display_image(image)
    for row_index, kernel_size in enumerate(KERNEL_SIZES):
        LOGGER.info("Processing kernel size %sx%s", kernel_size, kernel_size)

        # Run all required filters for this kernel size.
        mean_img, median_img, gauss_small = apply_filters(image, kernel_size, sigma_small)
        _, _, gauss_large = apply_filters(image, kernel_size, sigma_large)

        row_images = [mean_img, median_img, gauss_small, gauss_large]
        for col_index, (axis, filtered_image) in enumerate(zip(axes[row_index], row_images)):
            # Convert image before plotting to avoid color-channel mismatch.
            shown_image, shown_cmap = to_display_image(filtered_image)
            axis.imshow(shown_image, cmap=shown_cmap or cmap)
            axis.set_xticks([])
            axis.set_yticks([])

            if row_index == 0:
                axis.set_title(column_titles[col_index], fontsize=12, pad=10)

        # Add row labels to identify the kernel size used in that row.
        axes[row_index][0].set_ylabel(
            f"{kernel_size}x{kernel_size}",
            rotation=0,
            labelpad=45,
            va="center",
            fontsize=12,
        )

    fig.suptitle(
        "Mean, Median, and Gaussian Filters for Impulse Noise Removal",
        fontsize=16,
    )
    fig.text(0.03, 0.5, "Kernel size", va="center", rotation=90, fontsize=12)
    fig.tight_layout(rect=(0.05, 0.03, 1, 0.95))
    return fig



if __name__ == "__main__":
    main()
