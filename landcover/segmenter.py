
import numpy as np
from PIL import Image
import rasterio
from rasterio.io import MemoryFile
from io import BytesIO

CLASS_NAMES = [
    "Background",
    "Building",
    "Woodland",
    "Water",
    "Road"
]

CLASS_COLORS = {
    0: (35, 35, 35),
    1: (220, 50, 50),
    2: (34, 139, 34),
    3: (30, 144, 255),
    4: (255, 200, 0)
}

CONFIDENCE_THRESHOLD = 0.8


def load_rgb_image(uploaded_file):
    """Load an RGB image from PNG, JPG or RGB TIFF."""

    file_bytes = uploaded_file.getvalue()
    filename = uploaded_file.name.lower()

    if filename.endswith((".tif", ".tiff")):
        try:
            with MemoryFile(file_bytes) as memfile:
                with memfile.open() as src:
                    if src.count < 3:
                        raise ValueError(
                            "TIFF must contain at least 3 RGB bands."
                        )

                    rgb = src.read([1, 2, 3])
                    rgb = np.moveaxis(rgb, 0, -1).astype(np.float32)

                    valid = np.isfinite(rgb).all(axis=2)

                    if not valid.any():
                        raise ValueError("No valid image pixels found.")

                    # Preserve 8-bit RGB and normalized RGB.
                    maximum = float(np.nanmax(rgb[valid]))

                    if maximum <= 1.5 and np.nanmin(rgb[valid]) >= 0:
                        rgb = rgb * 255.0
                    elif maximum > 255 or np.nanmin(rgb[valid]) < 0:
                        # Percentile stretch for higher-bit-depth imagery.
                        for channel in range(3):
                            values = rgb[:, :, channel][valid]
                            low, high = np.percentile(values, [2, 98])
                            if high > low:
                                rgb[:, :, channel] = (
                                    (rgb[:, :, channel] - low)
                                    / (high - low) * 255
                                )

                    rgb = np.nan_to_num(
                        rgb, nan=0, posinf=255, neginf=0
                    )

                    return np.clip(rgb, 0, 255).astype(np.uint8)

        except Exception as e:
            raise ValueError(f"Could not read RGB TIFF: {e}")

    image = Image.open(BytesIO(file_bytes)).convert("RGB")
    return np.array(image)


def predict_segmentation(image, model):
    """
    Predict pixel-level land cover using U-Net.

    Model input: 256 x 256 x 3, RGB normalized to [0, 1].
    Low-confidence pixels are assigned to Background.
    """

    original_height, original_width = image.shape[:2]

    resized = Image.fromarray(image).resize(
        (256, 256),
        Image.Resampling.BILINEAR
    )

    input_array = np.asarray(
        resized, dtype=np.float32
    ) / 255.0

    input_array = np.expand_dims(input_array, axis=0)

    probabilities = model.predict(input_array, verbose=0)[0]

    if probabilities.shape != (256, 256, len(CLASS_NAMES)):
        raise ValueError(
            f"Unexpected U-Net output shape: {probabilities.shape}. "
            "Expected (256, 256, 5)."
        )

    if not np.all(np.isfinite(probabilities)):
        raise ValueError("U-Net returned invalid prediction values.")

    predicted_mask = np.argmax(probabilities, axis=-1).astype(np.uint8)
    confidence = np.max(probabilities, axis=-1)

    # Diagnostic: class distribution BEFORE confidence threshold
    unique, counts = np.unique(predicted_mask, return_counts=True)

    print("\n========== U-NET DIAGNOSTICS ==========")

    for class_id, count in zip(unique, counts):
        percentage = (count / predicted_mask.size) * 100
        print(
            f"{CLASS_NAMES[class_id]}: "
            f"{count} pixels ({percentage:.2f}%)"
        )

    print("Average confidence:", float(np.mean(confidence)))
    print("Minimum confidence:", float(np.min(confidence)))
    print("Maximum confidence:", float(np.max(confidence)))

    print("======================================\n")

    # Apply the selected confidence threshold.
    predicted_mask[confidence < CONFIDENCE_THRESHOLD] = 0

    # Resize the segmentation mask to the original image dimensions.
    mask_image = Image.fromarray(predicted_mask).resize(
        (original_width, original_height),
        Image.Resampling.NEAREST
    )

    final_mask = np.asarray(mask_image, dtype=np.uint8)

    # Generate a colour-coded segmentation image.
    colour_map = np.zeros(
        (original_height, original_width, 3),
        dtype=np.uint8
    )

    for class_id, color in CLASS_COLORS.items():
        colour_map[final_mask == class_id] = color

    return final_mask, colour_map, confidence


def get_class_distribution(mask):
    """Calculate predicted pixel counts and percentages."""

    total_pixels = mask.size
    results = []

    for class_id, class_name in enumerate(CLASS_NAMES):
        count = int(np.sum(mask == class_id))

        results.append({
            "Class": class_name,
            "Pixels": count,
            "Percentage": round(
                count / total_pixels * 100, 2
            )
        })

    return results
