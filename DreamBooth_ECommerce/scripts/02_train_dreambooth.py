"""
Script 2: Train DreamBooth (Run Once)
Execute: python scripts/02_train_dreambooth.py
"""

import os
import sys
import math
import itertools
from pathlib import Path
from argparse import Namespace
from logging import getLogger

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import (
    StableDiffusionPipeline,
    AutoencoderKL,
    UNet2DConditionModel,
    DDPMScheduler
)
from diffusers.optimization import get_scheduler
from accelerate import Accelerator
from accelerate.utils import set_seed
from tqdm.auto import tqdm

# Configuration
base_path = r'c:\Users\acer\Desktop\cv\DreamBooth_ECommerce'
instance_prompt = "a photo of sks_product hoodie"
class_prompt = "a photo of a hoodie"

# Check if training already done
if os.path.exists(f"{base_path}/trained_model/model_index.json"):
    print("✅ Model already trained! Skipping training.")
    print(f"   Model location: {base_path}/trained_model")
    exit(0)

# Check training images
training_images = list(Path(f"{base_path}/training_images").glob("*"))
if len(training_images) == 0:
    print(f"❌ ERROR: No training images found!")
    print(f"   Please add 5-10 images to: {base_path}/training_images")
    exit(1)

print(f"✅ Found {len(training_images)} training images")

# Load models
print("📥 Loading Stable Diffusion components...")

pretrained_model = "runwayml/stable-diffusion-v1-5"
text_encoder = CLIPTextModel.from_pretrained(pretrained_model, subfolder="text_encoder")
vae = AutoencoderKL.from_pretrained(pretrained_model, subfolder="vae")
unet = UNet2DConditionModel.from_pretrained(pretrained_model, subfolder="unet")
tokenizer = CLIPTokenizer.from_pretrained(pretrained_model, subfolder="tokenizer")

# Training args
args = Namespace(
    pretrained_model_name_or_path=pretrained_model,
    resolution=512,
    center_crop=True,
    train_text_encoder=False,
    instance_data_dir=f'{base_path}/training_images',
    instance_prompt=instance_prompt,
    learning_rate=5e-06,
    max_train_steps=200,
    save_steps=100,
    train_batch_size=1,
    gradient_accumulation_steps=4,
    max_grad_norm=1.0,
    mixed_precision="fp16",
    gradient_checkpointing=True,
    use_8bit_adam=False,
    seed=42,
    with_prior_preservation=True,
    prior_loss_weight=0.5,
    sample_batch_size=1,
    class_data_dir=f"{base_path}/class_images",
    class_prompt=class_prompt,
    num_class_images=30,
    lr_scheduler="constant",
    lr_warmup_steps=0,
    output_dir=f"{base_path}/trained_model",
)

# Dataset class
class DreamBoothDataset(Dataset):
    # ...existing code... (same as notebook)
    def __init__(self, instance_data_root, instance_prompt, tokenizer, 
                 class_data_root=None, class_prompt=None, size=512, center_crop=False):
        self.size = size
        self.center_crop = center_crop
        self.tokenizer = tokenizer
        self.instance_data_root = Path(instance_data_root)
        self.instance_images_path = list(self.instance_data_root.iterdir())
        self.num_instance_images = len(self.instance_images_path)
        self.instance_prompt = instance_prompt
        self._length = self.num_instance_images

        if class_data_root is not None:
            self.class_data_root = Path(class_data_root)
            self.class_images_path = list(self.class_data_root.iterdir())
            self.num_class_images = len(self.class_images_path)
            self._length = max(self.num_class_images, self.num_instance_images)
            self.class_prompt = class_prompt
        else:
            self.class_data_root = None

        self.image_transforms = transforms.Compose([
            transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(size) if center_crop else transforms.RandomCrop(size),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        example = {}
        instance_image = Image.open(self.instance_images_path[index % self.num_instance_images])
        if not instance_image.mode == "RGB":
            instance_image = instance_image.convert("RGB")
        example["instance_images"] = self.image_transforms(instance_image)
        example["instance_prompt_ids"] = self.tokenizer(
            self.instance_prompt, padding="do_not_pad", truncation=True,
            max_length=self.tokenizer.model_max_length
        ).input_ids

        if self.class_data_root:
            class_image = Image.open(self.class_images_path[index % self.num_class_images])
            if not class_image.mode == "RGB":
                class_image = class_image.convert("RGB")
            example["class_images"] = self.image_transforms(class_image)
            example["class_prompt_ids"] = self.tokenizer(
                self.class_prompt, padding="do_not_pad", truncation=True,
                max_length=self.tokenizer.model_max_length
            ).input_ids

        return example

# Training function
def train():
    logger = getLogger(__name__)
    set_seed(args.seed)
    
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision
    )

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    
    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.learning_rate)
    noise_scheduler = DDPMScheduler.from_config(pretrained_model, subfolder="scheduler")

    train_dataset = DreamBoothDataset(
        instance_data_root=args.instance_data_dir,
        instance_prompt=args.instance_prompt,
        class_data_root=args.class_data_dir,
        class_prompt=args.class_prompt,
        tokenizer=tokenizer,
        size=args.resolution,
        center_crop=args.center_crop
    )

    def collate_fn(examples):
        input_ids = [example["instance_prompt_ids"] for example in examples]
        pixel_values = [example["instance_images"] for example in examples]

        if args.with_prior_preservation:
            input_ids += [example["class_prompt_ids"] for example in examples]
            pixel_values += [example["class_images"] for example in examples]

        pixel_values = torch.stack(pixel_values).to(memory_format=torch.contiguous_format).float()
        input_ids = tokenizer.pad(
            {"input_ids": input_ids}, padding="max_length",
            return_tensors="pt", max_length=tokenizer.model_max_length
        ).input_ids

        return {"input_ids": input_ids, "pixel_values": pixel_values}

    train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=collate_fn)

    lr_scheduler = get_scheduler(
        "constant", optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=args.max_train_steps * args.gradient_accumulation_steps
    )

    unet, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        unet, optimizer, train_dataloader, lr_scheduler
    )

    weight_dtype = torch.float16 if accelerator.mixed_precision == "fp16" else torch.float32
    vae.to(accelerator.device, dtype=weight_dtype)
    vae.decoder.to("cpu")
    text_encoder.to(accelerator.device, dtype=weight_dtype)

    print(f"\n🚀 Training on: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"   Steps: {args.max_train_steps}")
    print(f"   Estimated time: 1-2 hours\n")

    progress_bar = tqdm(range(args.max_train_steps))
    global_step = 0

    for epoch in range(100):
        unet.train()
        for batch in train_dataloader:
            with accelerator.accumulate(unet):
                try:
                    # Encode images
                    latents = vae.encode(batch["pixel_values"].to(dtype=weight_dtype)).latent_dist.sample() * 0.18215
                    noise = torch.randn_like(latents)
                    timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=latents.device).long()
                    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                    encoder_hidden_states = text_encoder(batch["input_ids"])[0]
                    noise_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

                    if args.with_prior_preservation:
                        noise_pred, noise_pred_prior = torch.chunk(noise_pred, 2, dim=0)
                        target, target_prior = torch.chunk(noise, 2, dim=0)
                        loss = F.mse_loss(noise_pred.float(), target.float(), reduction="none").mean([1,2,3]).mean()
                        prior_loss = F.mse_loss(noise_pred_prior.float(), target_prior.float(), reduction="mean")
                        loss = loss + args.prior_loss_weight * prior_loss
                    else:
                        loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")

                    # Backprop
                    accelerator.backward(loss)
                    accelerator.clip_grad_norm_(unet.parameters(), args.max_grad_norm)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()

                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        torch.cuda.empty_cache()
                        continue
                    raise e

            progress_bar.update(1)
            progress_bar.set_postfix({"loss": loss.detach().item()})
            global_step += 1

            if global_step % args.save_steps == 0:
                pipeline = StableDiffusionPipeline.from_pretrained(
                    pretrained_model,
                    unet=accelerator.unwrap_model(unet),
                    text_encoder=accelerator.unwrap_model(text_encoder)
                )
                pipeline.save_pretrained(os.path.join(args.output_dir, f"checkpoint-{global_step}"))
                print(f"\n💾 Checkpoint saved at step {global_step}")

            if global_step >= args.max_train_steps:
                break

        if global_step >= args.max_train_steps:
            break

    # Save final model
    pipeline = StableDiffusionPipeline.from_pretrained(
        pretrained_model,
        unet=accelerator.unwrap_model(unet),
        text_encoder=accelerator.unwrap_model(text_encoder)
    )
    pipeline.save_pretrained(args.output_dir)
    print(f"\n✅ Training complete! Model saved to: {args.output_dir}")

if __name__ == "__main__":
    train()