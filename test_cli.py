from core.model_manager import ModelManager
import logging
from core.custom_pipeline import ProgressiveUpscalePipeline
from core.image_utils import ImageUtils
import config
import torch

# 1. Setup logging so you can see your custom phases and the tqdm progress bar
logging.basicConfig(level=logging.INFO, force=True, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

# print(ImageUtils.read_metadata(r"C:\Users\maxda\Documents\KNU\диплом\stable-diffusion-incremental-gen\outputs\gen_20260524_191932.png"))

print("🚀 Loading base pipeline...")

base_pipe = ModelManager.get_pipeline(
    model_file="counterfeitV30_v30.safetensors", 
    sampler_name="CustomEuler",
    vae_file="vae-ft-mse-840000-ema-pruned.ckpt",
)

generator = torch.Generator(device=config.DEVICE).manual_seed(44)


print("✨ Initializing Progressive Upscaler...")
runner = ProgressiveUpscalePipeline(base_pipe)

print("🎨 Running the Sawtooth Generation...")
generated_data = runner.generate(
    prompt="Cinematic wide shot of cyberpunk megacity at night. Towering skyscrapers, giant animated holograms, glowing neon signs. Rain-slicked streets reflecting pink and cyan lights. Flying futuristic cars on multi-layered aerial highways. Dense crowd in techwear walking through misty alleyways, steam from vents. Photorealistic, ultra-detailed, 8k resolution, Unreal Engine 5 render, cyberpunk aesthetic",
    negative_prompt="blurry, (low quality, worst quality)++, deformed, artifacts",
    target_res=(1024, 752),
    # target_res=(512, 512),
    num_inference_steps=30,
    upscale_factor=2,
    upscale_start_step=15,
    noise_amount=0.6,
    guidance_scale=8,
    # clip_skip = 2,
    return_metadata=True,
    generator=generator
)

ImageUtils.save(generated_data[0], config.OUTPUTS_DIR, generated_data[1])