"""
Script 3: Test Trained Model
Execute: python scripts/03_test_model.py
"""

import torch
from diffusers import StableDiffusionPipeline

base_path = r'c:\Users\acer\Desktop\cv\DreamBooth_ECommerce'
model_path = f"{base_path}/trained_model"

print("🧪 Testing trained model...")

pipe = StableDiffusionPipeline.from_pretrained(
    model_path,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    safety_checker=None
)

if torch.cuda.is_available():
    pipe = pipe.to("cuda")

prompt = "a photo of sks_product hoodie on white background, studio lighting"
print(f"\nPrompt: {prompt}")

image = pipe(prompt, num_inference_steps=50, guidance_scale=7.5).images[0]
output_path = f"{base_path}/test_output.png"
image.save(output_path)

print(f"✅ Test image saved: {output_path}")
