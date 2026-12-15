import tensorflow as tf
from geospatial.analyzer import analyze_geotiff
from geospatial.analyzer import analyze_geotiff, export_results
MODEL_PATH = "models/terravision_resnet50.keras"
IMAGE_PATH = "data/geospatial/sample.tif"

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

print("\nRunning geospatial analysis...")

class_map, confidence_map, area_summary, metadata, profile = (
    analyze_geotiff(IMAGE_PATH, model)
)

print("\nAnalysis completed!")
print("Patch count:", metadata["patch_count"])
print("Mean confidence:", round(metadata["mean_confidence"] * 100, 2), "%")
print("Low-confidence pixels:", metadata["low_confidence_pixels"])

print("\nArea Summary:")
for item in area_summary:
    print(
        item["Class"],
        "|",
        round(item["Area_km2"], 4),
        "km² |",
        round(item["Percentage"], 2),
        "%"
    )

print("\nExporting TerraVision results...")

export_results(
    class_map,
    confidence_map,
    area_summary,
    metadata,
    profile
)