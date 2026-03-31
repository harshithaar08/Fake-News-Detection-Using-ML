import os
from PIL import Image, ImageDraw
import random

FAKE_DIR = "datasets/fake"
REAL_DIR = "datasets/real"
os.makedirs(FAKE_DIR, exist_ok=True)
os.makedirs(REAL_DIR, exist_ok=True)

def create_dummy_image(path, size=(64,64), text="X"):
    img = Image.new("RGB", size, color=(random.randint(0,255), random.randint(0,255), random.randint(0,255)))
    draw = ImageDraw.Draw(img)
    draw.text((5,5), text, fill=(255,255,255))
    img.save(path)

for i in range(5):
    create_dummy_image(os.path.join(FAKE_DIR, f"fake_{i}.png"), text="FAKE")
    create_dummy_image(os.path.join(REAL_DIR, f"real_{i}.png"), text="REAL")
