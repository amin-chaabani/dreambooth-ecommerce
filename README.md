# 🎨 DreamBooth E-Commerce - AI Product Generator

Generate custom product images using Stable Diffusion and DreamBooth fine-tuning.

## 📋 Description

This project allows you to train a personalized AI model on your product photos and generate unlimited variations for e-commerce, marketing, or creative purposes.

## ✨ Features

- 🚀 **GPU Accelerated** - NVIDIA CUDA support
- 🎯 **DreamBooth Training** - Fine-tune on 5-10 images
- 🖼️ **Automatic Generation** - Create product variations
- 📱 **Streamlit Interface** - Easy-to-use web app
- 💾 **Smart Caching** - Load trained model instantly

## 🛠️ Requirements

### Hardware
- NVIDIA GPU with 4GB+ VRAM (tested on MX450)
- 16GB+ RAM
- 20GB+ free disk space

### Software
- Python 3.8+
- CUDA 11.8+
- NVIDIA Drivers

## 📦 Installation

1. **Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/dreambooth-ecommerce.git
cd dreambooth-ecommerce
```

2. **Install dependencies**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install diffusers transformers accelerate huggingface_hub
pip install streamlit pillow
```

3. **Verify GPU**
```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```

## 🚀 Quick Start

### 1. Prepare Training Images

Add 5-10 product photos to:
```
DreamBooth_ECommerce/training_images/
```

**Image Requirements:**
- Format: JPG, PNG
- Size: 512x512 (or will be resized)
- Quality: High-resolution, well-lit
- Variety: Different angles, backgrounds

### 2. Run Training

Open `DreamBooth_FINAL.ipynb` in Jupyter or VSCode:

```bash
jupyter notebook DreamBooth_FINAL.ipynb
```

**Execute cells in order:**
- Cells 0-6: Setup and verification (2 min)
- Cells 7-10: Training (2-3 hours first time)
- Cell 11: Generate test image
- Cell 12: Create Streamlit app

### 3. Launch Web Interface

```bash
streamlit run DreamBooth_ECommerce/app.py
```

Open: `http://localhost:8501`

## 📝 Usage

### Generate Images via Notebook

```python
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "DreamBooth_ECommerce/trained_model",
    torch_dtype=torch.float16
).to("cuda")

image = pipe("a photo of sks_product hoodie on white background").images[0]
image.save("output.png")
```

### Generate Images via Streamlit

1. Launch app: `streamlit run DreamBooth_ECommerce/app.py`
2. Enter prompt: `"a photo of sks_product hoodie, studio lighting"`
3. Adjust settings (steps, guidance scale)
4. Click **Generate**

## 🎯 Prompt Examples

```
"a photo of sks_product hoodie on white background, professional photography"
"a photo of sks_product hoodie in urban setting, street style"
"a photo of sks_product hoodie, close-up details, high quality"
"a photo of sks_product hoodie hanging on wall, minimalist aesthetic"
"a photo of sks_product hoodie worn by model, fashion shoot"
```

## 📊 Project Structure

```
cv/
├── DreamBooth_FINAL.ipynb          # Main training notebook
├── DreamBooth_ECommerce/
│   ├── training_images/            # Your product photos (5-10)
│   ├── class_images/               # Generated (auto)
│   ├── trained_model/              # Fine-tuned model (auto)
│   └── app.py                      # Streamlit interface
├── README.md                       # This file
├── .gitignore                      # Git exclusions
└── cleanup.py                      # Project cleanup script
```

## ⏱️ Performance

| Operation | First Time | Subsequent |
|-----------|------------|------------|
| Training | 2-3 hours | - |
| Load Model | - | 30 seconds |
| Generate 1 Image | 1 minute | 1 minute |
| Generate 4 Images | 4 minutes | 4 minutes |

## 🔧 Troubleshooting

### Out of Memory (OOM)

**Solution 1: Reduce batch size**
```python
args.train_batch_size = 1
args.gradient_accumulation_steps = 8
```

**Solution 2: Lower resolution**
```python
args.resolution = 256
```

**Solution 3: Enable optimizations**
```python
pipe.enable_attention_slicing()
pipe.enable_xformers_memory_efficient_attention()
```

### Slow Training

- Close other GPU applications
- Use `mixed_precision="fp16"`
- Enable `gradient_checkpointing=True`

### Model Not Found

```python
# Check model path
model_path = r'c:\Users\acer\Desktop\cv\DreamBooth_ECommerce\trained_model'
os.path.exists(f"{model_path}/model_index.json")
```

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open Pull Request

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- [Stable Diffusion](https://github.com/CompVis/stable-diffusion) by CompVis
- [Diffusers](https://github.com/huggingface/diffusers) by Hugging Face
- [DreamBooth](https://dreambooth.github.io/) paper

## 📧 Contact

**GitHub:** [@amin-chaabani](https://github.com/amin-chaabani)

---

⭐ **Star this repo if it helped you!**
