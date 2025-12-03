"""
Script 1: Generate Class Images (Run Once)
Execute: python scripts/01_generate_class_images.py
"""

import os
import torch
from diffusers import StableDiffusionPipeline

# Configuration
base_path = r'c:\Users\acer\Desktop\cv\DreamBooth_ECommerce'
class_images_folder = f"{base_path}/class_images"
class_prompt = "a photo of a hoodie"
num_class_images = 30

# Create directory
os.makedirs(class_images_folder, exist_ok=True)

# Check if already generated
existing = len([f for f in os.listdir(class_images_folder) if f.endswith('.jpg')])

if existing >= num_class_images:
    print(f"✅ Class images already exist ({existing} found). Skipping generation.")
    exit(0)

# Generate images
print(f"🎨 Generating {num_class_images} class images...")

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if torch.cuda.is_available() else torch.float32

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=dtype,
    safety_checker=None
).to(device)

for i in range(num_class_images):
    try:
        image = pipe(class_prompt, num_inference_steps=25, guidance_scale=7.5).images[0]
        image.save(f"{class_images_folder}/class_image_{i+1}.jpg")
        
        if (i + 1) % 5 == 0:
            print(f"   Progress: {i+1}/{num_class_images}")
        
        if (i + 1) % 10 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
            
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            torch.cuda.empty_cache()
            image = pipe(class_prompt, num_inference_steps=20, height=448, width=448).images[0]
            image = image.resize((512, 512))
            image.save(f"{class_images_folder}/class_image_{i+1}.jpg")

print(f"✅ Generated {num_class_images} class images!")

del pipe
if torch.cuda.is_available():
    torch.cuda.empty_cache()
