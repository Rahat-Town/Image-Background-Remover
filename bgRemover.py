
from pathlib import Path
from rembg import remove, new_session
from PIL import Image, ImageOps
import onnxruntime as ort
import io
import time
import os
import sys

# ============================================================
# CONFIGURATION
# ============================================================

MODEL = "birefnet-general"

CPU_THREADS = 6

SUPPORTED_FORMATS = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".tiff", ".tif"
}

OUTPUT_FOLDER_NAME = "Background Removed"

# ============================================================


def format_time(seconds):
    """Convert seconds into readable time."""

    seconds = max(0, int(seconds))

    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    if hours:
        return f"{hours}h {minutes}m {seconds}s"

    if minutes:
        return f"{minutes}m {seconds}s"

    return f"{seconds}s"


def get_output_path(output_folder, image_path):
    """Generate a unique output filename."""

    output_path = output_folder / (image_path.stem + ".png")

    counter = 2

    while output_path.exists():
        output_path = output_folder / (
            f"{image_path.stem}_{counter}.png"
        )

        counter += 1

    return output_path


def main():

    print("=" * 60)
    print("          AI CLOTHING BACKGROUND REMOVER")
    print("             BiRefNet + CPU Edition")
    print("=" * 60)

    # --------------------------------------------------------
    # SELECT SOURCE FOLDER
    # --------------------------------------------------------

    folder_input = input(
        "\nEnter image folder path: "
    ).strip().strip('"')

    source_folder = Path(folder_input)

    if not source_folder.is_dir():

        print("\nERROR: Folder does not exist!")

        input("\nPress Enter to exit...")
        return

    output_folder = source_folder / OUTPUT_FOLDER_NAME
    output_folder.mkdir(parents=True, exist_ok=True)

    images = sorted([
        file for file in source_folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in SUPPORTED_FORMATS
    ])

    if not images:

        print("\nNo supported images found!")

        input("\nPress Enter to exit...")
        return

    total_images = len(images)

    print(f"\nFound {total_images} images.")

    # --------------------------------------------------------
    # CPU CONFIGURATION
    # --------------------------------------------------------

    print("\nChecking CPU configuration...")

    available = ort.get_available_providers()

    if "CPUExecutionProvider" not in available:

        print("\nERROR: CPUExecutionProvider unavailable!")
        print("Available providers:", available)

        input("\nPress Enter to exit...")
        return

    print("Execution provider: CPUExecutionProvider")
    print(f"CPU inference threads: {CPU_THREADS}")

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    print("\nLoading BiRefNet model...")
    print("First run may download the model.")

    try:

        session_options = ort.SessionOptions()

        session_options.intra_op_num_threads = CPU_THREADS
        session_options.inter_op_num_threads = 1

        session_options.execution_mode = (
            ort.ExecutionMode.ORT_SEQUENTIAL
        )

        session_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        session = new_session(
            MODEL,
            providers=["CPUExecutionProvider"],
            sess_options=session_options
        )

        active_providers = (
            session.inner_session.get_providers()
        )

        if "CPUExecutionProvider" not in active_providers:

            raise RuntimeError(
                f"CPU provider not activated: {active_providers}"
            )

        print("\nBiRefNet loaded successfully!")
        print("Active providers:", active_providers)

    except Exception as error:

        print(f"\nMODEL ERROR: {error}")

        input("\nPress Enter to exit...")
        return

    # --------------------------------------------------------
    # BATCH PROCESSING
    # --------------------------------------------------------

    successful = 0
    failed = 0

    processing_times = []

    overall_start = time.time()

    print("\n" + "=" * 60)
    print("             STARTING BATCH PROCESSING")
    print("=" * 60)

    for index, image_path in enumerate(images, start=1):

        image_start = time.time()

        print(
            f"\n[{index}/{total_images}] "
            f"{image_path.name}"
        )

        try:

            with Image.open(image_path) as original:

                # Correct EXIF orientation
                image = ImageOps.exif_transpose(original)

                # Convert to RGB
                image = image.convert("RGB")

                # Background removal
                result = remove(
                    image,
                    session=session,
                    decontaminate=True
                )

                # Handle byte output
                if isinstance(result, bytes):

                    with Image.open(
                        io.BytesIO(result)
                    ) as processed:

                        result = processed.convert("RGBA")

                else:

                    result = result.convert("RGBA")

                # Generate unique output path
                output_path = get_output_path(
                    output_folder,
                    image_path
                )

                # Save transparent PNG
                result.save(
                    output_path,
                    format="PNG",
                    optimize=True
                )

                # Release image objects
                del image
                del result

            successful += 1

            elapsed = time.time() - image_start

            processing_times.append(elapsed)

            average_time = (
                sum(processing_times) /
                len(processing_times)
            )

            remaining = (
                total_images - index
            ) * average_time

            percentage = (
                index / total_images
            ) * 100

            print("    SUCCESS")

            print(
                f"    Progress: {percentage:.1f}%"
            )

            print(
                f"    Processing time: "
                f"{format_time(elapsed)}"
            )

            print(
                f"    Average time: "
                f"{format_time(average_time)}"
            )

            print(
                f"    Estimated remaining: "
                f"{format_time(remaining)}"
            )

        except Exception as error:

            failed += 1

            print("    FAILED")
            print(f"    Reason: {error}")

        # ----------------------------------------------------
        # CURRENT STATUS
        # ----------------------------------------------------

        print(
            f"\n    Completed: {successful + failed}/{total_images}"
            f" | Successful: {successful}"
            f" | Failed: {failed}"
        )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    total_time = time.time() - overall_start

    print("\n" + "=" * 60)
    print("                  COMPLETED")
    print("=" * 60)

    print(f"Total images       : {total_images}")
    print(f"Successful         : {successful}")
    print(f"Failed             : {failed}")

    print(
        f"Total processing   : {format_time(total_time)}"
    )

    if processing_times:

        print(
            f"Average per image  : "
            f"{format_time(sum(processing_times) / len(processing_times))}"
        )

    print("\nOutput folder:")
    print(output_folder)

    print("\n" + "=" * 60)

    input("\nPress Enter to exit...")


if __name__ == "__main__":
    main()
