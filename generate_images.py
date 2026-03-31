import os
import random
from PIL import Image, ImageDraw, ImageFilter

# -------------------------------
# Paths
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "datasets")
FAKE_DIR = os.path.join(DATASET_DIR, "fake")
REAL_DIR = os.path.join(DATASET_DIR, "real")

os.makedirs(FAKE_DIR, exist_ok=True)
os.makedirs(REAL_DIR, exist_ok=True)

# -------------------------------
# Image generation function
# -------------------------------
def generate_pattern_images(folder, prefix, num_images, base_color, size=(128, 128), blur=False):
    print(f"Generating {num_images} {prefix} images in {folder} ...")
    for i in range(num_images):
        img = Image.new("RGB", size, (255, 255, 255))
        draw = ImageDraw.Draw(img)

        for _ in range(random.randint(5, 15)):
            x1, y1 = random.randint(0, size[0]-1), random.randint(0, size[1]-1)
            x2, y2 = random.randint(0, size[0]-1), random.randint(0, size[1]-1)
            x0, x1c = sorted([x1, x2])
            y0, y1c = sorted([y1, y2])

            color = (
                min(255, max(0, base_color[0]+random.randint(-30,30))),
                min(255, max(0, base_color[1]+random.randint(-30,30))),
                min(255, max(0, base_color[2]+random.randint(-30,30))),
            )

            draw.ellipse([x0, y0, x1c, y1c], fill=color)

        if blur:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 2.0)))

        img.save(os.path.join(folder, f"{prefix}_{i+1}.png"))
    print(f"{prefix.capitalize()} images generated successfully!\n")

# -------------------------------
# Generate datasets
# -------------------------------
print("🎨 Generating synthetic image dataset...")
generate_pattern_images(FAKE_DIR, "fake", 500, (220, 70, 50), blur=True)
generate_pattern_images(REAL_DIR, "real", 500, (50, 150, 220), blur=True)
print("✅ Dataset generation complete!")
