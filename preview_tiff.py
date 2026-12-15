
import rasterio
import numpy as np
import matplotlib.pyplot as plt

path = "data/geospatial/sentinel2_small.tif"

with rasterio.open(path) as src:
    rgb = src.read([3, 2, 1]).astype(np.float32)

# Percentile stretch independently for each RGB band
preview = np.zeros_like(rgb)

for i in range(3):
    low = np.percentile(rgb[i], 2)
    high = np.percentile(rgb[i], 98)

    preview[i] = np.clip(
        (rgb[i] - low) / (high - low),
        0,
        1
    )

preview = np.moveaxis(preview, 0, -1)

plt.figure(figsize=(10, 10))
plt.imshow(preview)
plt.title("Sentinel-2 RGB Preview")
plt.axis("off")
plt.tight_layout()
plt.savefig("outputs/sentinel2_rgb_preview.png", dpi=150)
plt.show()
