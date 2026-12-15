
import os
import csv

import numpy as np
import rasterio

from rasterio.transform import xy
from PIL import Image
from pyproj import CRS

from tensorflow.keras.applications.resnet50 import preprocess_input


# ============================================================
# MODEL CLASS CONFIGURATION
# IMPORTANT: Keep this order identical to model output indexes.
# ============================================================

CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
]

CLASS_COLORS = {
    "AnnualCrop": (255, 215, 0),
    "Forest": (34, 139, 34),
    "HerbaceousVegetation": (144, 238, 144),
    "Highway": (128, 128, 128),
    "Industrial": (255, 140, 0),
    "Pasture": (154, 205, 50),
    "PermanentCrop": (218, 165, 32),
    "Residential": (220, 20, 60),
    "River": (30, 144, 255),
    "SeaLake": (0, 0, 139)
}

NODATA_CLASS = 255
LOW_CONFIDENCE_THRESHOLD = 0.60


# ============================================================
# RGB BAND IDENTIFICATION
# ============================================================

def find_rgb_bands(src):
    """
    Identify Red, Green and Blue bands.

    Uses:
    1. Band descriptions.
    2. GeoTIFF colour interpretation.
    3. Three-band fallback (assumes bands 1, 2, 3 are RGB).

    Returns indexes in RGB order.
    """

    descriptions = [
        (description or "").lower().replace(" ", "").replace("_", "")
        for description in src.descriptions
    ]

    aliases = {
        "red": ["red", "b04", "band4"],
        "green": ["green", "b03", "band3"],
        "blue": ["blue", "b02", "band2"]
    }

    selected = {}

    for color, names in aliases.items():

        for index, description in enumerate(
            descriptions, start=1
        ):

            if any(
                name in description
                for name in names
            ):
                selected[color] = index
                break

    if len(selected) == 3:

        bands = [
            selected["red"],
            selected["green"],
            selected["blue"]
        ]

        if len(set(bands)) == 3:
            return bands

    # Try GeoTIFF colour interpretation.
    colorinterp = {
        str(value).lower().split(".")[-1]: index
        for index, value in enumerate(
            src.colorinterp, start=1
        )
    }

    if all(
        color in colorinterp
        for color in ["red", "green", "blue"]
    ):

        return [
            colorinterp["red"],
            colorinterp["green"],
            colorinterp["blue"]
        ]

    # Three-band TIFF fallback.
    if src.count == 3:

        return [1, 2, 3]

    raise ValueError(
        "Could not identify RGB bands reliably.\n"
        "This TIFF has more than three bands but its RGB "
        "band descriptions or colour interpretation are missing.\n"
        f"Band descriptions: {src.descriptions}\n"
        "Please provide a TIFF with identifiable Red, Green "
        "and Blue bands."
    )


# ============================================================
# RGB NORMALIZATION
# ============================================================

def normalize_rgb(rgb, valid_mask):
    """
    Convert RGB data into uint8 values between 0 and 255.

    Supports:
    - 8-bit RGB images.
    - Floating-point RGB values between 0 and 1.
    - Higher-bit-depth satellite imagery.

    Higher-bit-depth data uses a 2nd-98th percentile
    stretch independently for each channel.
    """

    rgb = np.asarray(rgb, dtype=np.float32)

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with 3 channels.")

    if not np.any(valid_mask):
        raise ValueError("The TIFF contains no valid RGB pixels.")

    output = np.zeros(
        rgb.shape,
        dtype=np.uint8
    )

    valid_values = rgb[valid_mask]

    minimum = float(np.min(valid_values))
    maximum = float(np.max(valid_values))

    # Preserve ordinary 8-bit RGB imagery.
    if minimum >= 0 and maximum <= 255 and maximum > 1.5:

        output = np.clip(
            np.nan_to_num(rgb, nan=0.0),
            0,
            255
        ).astype(np.uint8)

        output[~valid_mask] = 0

        return output

    # Handle normalized floating-point imagery.
    if minimum >= 0 and maximum <= 1.5:

        output = np.clip(
            np.nan_to_num(rgb, nan=0.0) * 255,
            0,
            255
        ).astype(np.uint8)

        output[~valid_mask] = 0

        return output

    # Adaptive stretch for higher-bit-depth satellite imagery.
    for channel in range(3):

        channel_data = rgb[:, :, channel]

        values = channel_data[valid_mask]
        values = values[np.isfinite(values)]

        if values.size == 0:
            continue

        low, high = np.percentile(
            values,
            [2, 98]
        )

        if high <= low:
            output[:, :, channel] = 0
            continue

        stretched = (
            (channel_data - low)
            / (high - low)
            * 255.0
        )

        stretched = np.nan_to_num(
            stretched,
            nan=0.0,
            posinf=255.0,
            neginf=0.0
        )

        output[:, :, channel] = np.clip(
            stretched,
            0,
            255
        ).astype(np.uint8)

    output[~valid_mask] = 0

    return output


# ============================================================
# PIXEL AREA CALCULATION
# ============================================================

def calculate_pixel_area_m2(
    transform,
    crs,
    width,
    height
):
    """
    Calculate average pixel area in square metres.

    Projected CRS:
        Uses affine determinant and CRS unit conversion.

    Geographic CRS:
        Uses geodesic area of the complete raster footprint
        divided by the number of pixels.

    Geographic pixel area is an average approximation because
    ground area varies with latitude.
    """

    if crs is None:
        raise ValueError(
            "This GeoTIFF has no CRS. "
            "Cannot calculate reliable geographic area."
        )

    parsed_crs = CRS.from_user_input(crs)

    if parsed_crs.is_projected:

        axis_info = parsed_crs.axis_info

        if not axis_info:
            raise ValueError(
                "Could not determine the projected CRS units."
            )

        unit_factor = axis_info[0].unit_conversion_factor

        if unit_factor is None:
            raise ValueError(
                "Could not convert CRS units into metres."
            )

        pixel_area = abs(
            transform.a * transform.e
            - transform.b * transform.d
        )

        return float(
            pixel_area * (unit_factor ** 2)
        )

    if parsed_crs.is_geographic:

        geod = parsed_crs.get_geod()

        corners = [
            transform * (0, 0),
            transform * (width, 0),
            transform * (width, height),
            transform * (0, height)
        ]

        longitudes = [
            point[0] for point in corners
        ]

        latitudes = [
            point[1] for point in corners
        ]

        total_area, _ = geod.polygon_area_perimeter(
            longitudes,
            latitudes
        )

        return float(
            abs(total_area) / (width * height)
        )

    raise ValueError(
        "Unsupported CRS type for area calculation."
    )


# ============================================================
# GEO TIFF ANALYSIS
# ============================================================

def analyze_geotiff(
    file_path,
    model,
    patch_size=64,
    batch_size=16
):
    """
    Classify a GeoTIFF using non-overlapping patches.

    Each patch receives one ResNet50 prediction.
    That prediction is assigned to the valid pixels
    inside the patch.

    This is patch-based classification, not semantic
    segmentation.
    """

    if patch_size <= 0 or batch_size <= 0:
        raise ValueError(
            "patch_size and batch_size must be positive."
        )

    # --------------------------------------------------------
    # READ TIFF
    # --------------------------------------------------------

    with rasterio.open(file_path) as src:

        if src.count < 3:
            raise ValueError(
                "The GeoTIFF must contain at least 3 bands."
            )

        height = src.height
        width = src.width

        if height == 0 or width == 0:
            raise ValueError("The TIFF has invalid dimensions.")

        rgb_bands = find_rgb_bands(src)

        # Read selected RGB bands as masked arrays.
        masked_rgb = src.read(
            indexes=rgb_bands,
            masked=True
        )

        # IMPORTANT:
        # Convert uint16 to float32 BEFORE filling masked
        # pixels with NaN. This fixes the uint16/NaN error.
        rgb_float = np.moveaxis(
            masked_rgb.astype(np.float32).filled(np.nan),
            0,
            -1
        )

        # Combine masks from all selected bands.
        invalid_mask = np.any(
            np.ma.getmaskarray(masked_rgb),
            axis=0
        )

        # Exclude NaN and infinity.
        invalid_mask |= ~np.all(
            np.isfinite(rgb_float),
            axis=2
        )

        valid_mask = ~invalid_mask

        if not np.any(valid_mask):
            raise ValueError(
                "The GeoTIFF contains no valid RGB pixels."
            )

        # Apply band scale and offset metadata.
        for channel, band_index in enumerate(rgb_bands):

            scale = src.scales[band_index - 1]
            offset = src.offsets[band_index - 1]

            if scale is None:
                scale = 1.0

            if offset is None:
                offset = 0.0

            if scale != 1.0 or offset != 0.0:

                rgb_float[:, :, channel] = (
                    rgb_float[:, :, channel] * scale
                    + offset
                )

        # Recheck values after scale and offset.
        valid_mask &= np.all(
            np.isfinite(rgb_float),
            axis=2
        )

        if not np.any(valid_mask):
            raise ValueError(
                "No valid RGB pixels remain after applying "
                "band scale and offset."
            )

        profile = src.profile.copy()
        transform = src.transform
        crs = src.crs

        pixel_area_m2 = calculate_pixel_area_m2(
            transform,
            crs,
            width,
            height
        )

    # --------------------------------------------------------
    # NORMALIZE RGB
    # --------------------------------------------------------

    rgb = normalize_rgb(
        rgb_float,
        valid_mask
    )

    # --------------------------------------------------------
    # CREATE PATCHES
    # --------------------------------------------------------

    rows = (
        height + patch_size - 1
    ) // patch_size

    cols = (
        width + patch_size - 1
    ) // patch_size

    class_map = np.full(
        (height, width),
        NODATA_CLASS,
        dtype=np.uint8
    )

    confidence_map = np.zeros(
        (height, width),
        dtype=np.float32
    )

    patches = []
    positions = []

    for row in range(rows):

        for col in range(cols):

            y = row * patch_size
            x = col * patch_size

            y_end = min(y + patch_size, height)
            x_end = min(x + patch_size, width)

            patch = rgb[y:y_end, x:x_end]

            patch_valid = valid_mask[
                y:y_end,
                x:x_end
            ]

            valid_h, valid_w = patch.shape[:2]

            # Skip completely invalid patches.
            if not patch_valid.any():
                continue

            # Pad edge patches.
            pad_h = patch_size - valid_h
            pad_w = patch_size - valid_w

            if pad_h > 0 or pad_w > 0:

                pad_mode = (
                    "reflect"
                    if valid_h > 1 and valid_w > 1
                    else "edge"
                )

                padded = np.pad(
                    patch,
                    (
                        (0, pad_h),
                        (0, pad_w),
                        (0, 0)
                    ),
                    mode=pad_mode
                )

            else:
                padded = patch.copy()

            # Invalid pixels should not affect the model.
            padded_valid = np.zeros(
                (patch_size, patch_size),
                dtype=bool
            )

            padded_valid[:valid_h, :valid_w] = patch_valid

            padded[~padded_valid] = 0

            # Resize to model input size.
            resized = Image.fromarray(
                padded.astype(np.uint8)
            ).resize(
                (224, 224),
                Image.Resampling.BILINEAR
            )

            patches.append(
                np.asarray(resized, dtype=np.uint8)
            )

            positions.append(
                (y, x, valid_h, valid_w)
            )

    if not patches:
        raise ValueError(
            "No valid image patches were found."
        )

    # --------------------------------------------------------
    # MODEL PREDICTIONS
    # --------------------------------------------------------

    for start in range(
        0,
        len(patches),
        batch_size
    ):

        batch = np.asarray(
            patches[start:start + batch_size],
            dtype=np.float32
        )

        batch = preprocess_input(batch)

        probabilities = model.predict(
            batch,
            verbose=0
        )

        if probabilities.ndim != 2:
            raise ValueError(
                "Unexpected model output shape."
            )

        if probabilities.shape[1] != len(CLASS_NAMES):
            raise ValueError(
                "Model output count does not match CLASS_NAMES. "
                f"Expected {len(CLASS_NAMES)}, "
                f"received {probabilities.shape[1]}."
            )

        if not np.all(np.isfinite(probabilities)):
            raise ValueError(
                "The model returned invalid prediction values."
            )

        for i, probs in enumerate(probabilities):

            y, x, valid_h, valid_w = positions[start + i]

            predicted_class = int(np.argmax(probs))
            confidence = float(np.max(probs))

            local_valid = valid_mask[
                y:y + valid_h,
                x:x + valid_w
            ]

            local_classes = class_map[
                y:y + valid_h,
                x:x + valid_w
            ]

            local_confidence = confidence_map[
                y:y + valid_h,
                x:x + valid_w
            ]

            local_classes[local_valid] = predicted_class

            local_confidence[local_valid] = confidence

    # --------------------------------------------------------
    # AREA SUMMARY
    # --------------------------------------------------------

    valid_pixels = class_map != NODATA_CLASS

    valid_pixel_count = int(
        np.sum(valid_pixels)
    )

    if valid_pixel_count == 0:
        raise ValueError(
            "Classification produced no valid pixels."
        )

    area_summary = []

    for class_id, class_name in enumerate(CLASS_NAMES):

        count = int(
            np.sum(class_map == class_id)
        )

        area_m2 = count * pixel_area_m2

        area_summary.append({
            "Class": class_name,
            "Pixels": count,
            "Area_ha": area_m2 / 10000.0,
            "Area_km2": area_m2 / 1000000.0,
            "Percentage": (
                count / valid_pixel_count * 100.0
            )
        })

    # --------------------------------------------------------
    # CONFIDENCE METRICS
    # --------------------------------------------------------

    low_confidence_pixels = int(
        np.sum(
            (confidence_map < LOW_CONFIDENCE_THRESHOLD)
            & valid_pixels
        )
    )

    mean_confidence = float(
        confidence_map[valid_pixels].mean()
    )

    low_confidence_percentage = (
        low_confidence_pixels / valid_pixel_count * 100.0
    )

    # --------------------------------------------------------
    # METADATA
    # --------------------------------------------------------

    metadata = {
        "width": width,
        "height": height,
        "crs": str(crs),
        "pixel_area_m2": pixel_area_m2,
        "patch_count": len(patches),
        "valid_pixel_count": valid_pixel_count,
        "mean_confidence": mean_confidence,
        "low_confidence_pixels": low_confidence_pixels,
        "low_confidence_percentage": low_confidence_percentage,
        "rgb_bands": rgb_bands
    }

    return (
        class_map,
        confidence_map,
        area_summary,
        metadata,
        profile
    )


# ============================================================
# EXPORT RESULTS
# ============================================================

def export_results(
    class_map,
    confidence_map,
    area_summary,
    metadata,
    profile,
    output_dir="outputs",
    patch_size=64
):
    """
    Export:
    1. Classified GeoTIFF.
    2. Land-cover colour map.
    3. Confidence map.
    4. Low-confidence map.
    5. Area summary CSV.
    6. Patch prediction CSV.
    """

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    height, width = class_map.shape

    # --------------------------------------------------------
    # 1. CLASSIFIED GEOTIFF
    # --------------------------------------------------------

    output_profile = profile.copy()

    output_profile.update(
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="uint8",
        nodata=NODATA_CLASS,
        compress="lzw"
    )

    tif_path = os.path.join(
        output_dir,
        "terravision_landcover.tif"
    )

    with rasterio.open(
        tif_path,
        "w",
        **output_profile
    ) as dst:

        dst.write(
            class_map.astype(np.uint8),
            1
        )

    # --------------------------------------------------------
    # 2. LAND-COVER COLOUR MAP
    # --------------------------------------------------------

    color_map = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    for class_id, class_name in enumerate(CLASS_NAMES):

        color_map[
            class_map == class_id
        ] = CLASS_COLORS[class_name]

    landcover_path = os.path.join(
        output_dir,
        "terravision_landcover_map.png"
    )

    Image.fromarray(color_map).save(
        landcover_path
    )

    # --------------------------------------------------------
    # 3. CONFIDENCE MAP
    # --------------------------------------------------------

    valid = class_map != NODATA_CLASS

    confidence_visual = np.clip(
        confidence_map * 255.0,
        0,
        255
    ).astype(np.uint8)

    confidence_visual[~valid] = 0

    confidence_path = os.path.join(
        output_dir,
        "terravision_confidence_map.png"
    )

    Image.fromarray(
        confidence_visual
    ).save(confidence_path)

    # --------------------------------------------------------
    # 4. LOW-CONFIDENCE MAP
    # --------------------------------------------------------

    low_confidence = (
        (confidence_map < LOW_CONFIDENCE_THRESHOLD)
        & valid
    )

    low_map = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    low_map[
        valid & ~low_confidence
    ] = (40, 150, 80)

    low_map[
        low_confidence
    ] = (255, 40, 40)

    low_path = os.path.join(
        output_dir,
        "terravision_low_confidence_map.png"
    )

    Image.fromarray(low_map).save(
        low_path
    )

    # --------------------------------------------------------
    # 5. AREA SUMMARY CSV
    # --------------------------------------------------------

    area_path = os.path.join(
        output_dir,
        "terravision_area_summary.csv"
    )

    with open(
        area_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Class",
                "Pixels",
                "Area_ha",
                "Area_km2",
                "Percentage"
            ]
        )

        writer.writeheader()
        writer.writerows(area_summary)

    # --------------------------------------------------------
    # 6. PATCH PREDICTIONS CSV
    # --------------------------------------------------------

    patch_path = os.path.join(
        output_dir,
        "terravision_patch_predictions.csv"
    )

    with open(
        patch_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        fieldnames = [
            "Patch_ID",
            "Row",
            "Column",
            "Predicted_Class",
            "Predicted_Index",
            "Confidence",
            "Center_X",
            "Center_Y"
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        patch_id = 0

        for y in range(0, height, patch_size):

            for x in range(0, width, patch_size):

                valid_h = min(
                    patch_size,
                    height - y
                )

                valid_w = min(
                    patch_size,
                    width - x
                )

                patch_classes = class_map[
                    y:y + valid_h,
                    x:x + valid_w
                ]

                patch_confidence = confidence_map[
                    y:y + valid_h,
                    x:x + valid_w
                ]

                patch_valid = (
                    patch_classes != NODATA_CLASS
                )

                if not patch_valid.any():
                    continue

                # Majority predicted class in this patch.
                class_counts = np.bincount(
                    patch_classes[patch_valid].astype(int),
                    minlength=len(CLASS_NAMES)
                )

                class_id = int(
                    np.argmax(class_counts)
                )

                mean_confidence = float(
                    patch_confidence[patch_valid].mean()
                )

                # Centre of the valid patch footprint.
                center_row = y + (valid_h - 1) / 2.0
                center_col = x + (valid_w - 1) / 2.0

                center_x, center_y = xy(
                    profile["transform"],
                    center_row,
                    center_col
                )

                writer.writerow({
                    "Patch_ID": patch_id,
                    "Row": y,
                    "Column": x,
                    "Predicted_Class": CLASS_NAMES[class_id],
                    "Predicted_Index": class_id,
                    "Confidence": round(mean_confidence, 4),
                    "Center_X": center_x,
                    "Center_Y": center_y
                })

                patch_id += 1

    # --------------------------------------------------------
    # RETURN OUTPUT PATHS
    # --------------------------------------------------------

    output_files = {
        "geotiff": tif_path,
        "landcover_map": landcover_path,
        "confidence_map": confidence_path,
        "low_confidence_map": low_path,
        "area_summary": area_path,
        "patch_predictions": patch_path
    }

    print("\nTerraVision exports completed.")

    for path in output_files.values():
        print("Saved:", path)

    return output_files
