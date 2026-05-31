import os
import torch
from pathlib import Path
import logging

# Коренева папка проєкту
BASE_DIR = Path(__file__).resolve().parent

# Папки для різних типів моделей
LATENT_UPSCALERS_DIR = BASE_DIR / "latent_upscalers" # Для мікро-мереж апскейлу City96
VAE_MODELS_DIR = BASE_DIR / "vae"                  # Для кастомних VAE (якщо потрібно окремо)
CHECKPOINT_MODELS_DIR = BASE_DIR / "checkpoints"          # Для оригінальних чекпойнтів (якщо потрібно окремо)

# Папка для готових зображень
OUTPUTS_DIR = BASE_DIR / "outputs"

# Створюємо всі папки автоматично
os.makedirs(VAE_MODELS_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_MODELS_DIR, exist_ok=True)
os.makedirs(LATENT_UPSCALERS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# Налаштування заліза
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TORCH_DTYPE = torch.float16

# Глобальні параметри ШІ-апскейлера
AI_UPSCALER_FILES = {1.25: "latent-upscaler-v2.1_SDv1-x1.25.safetensors",
                      1.5: "latent-upscaler-v2.1_SDv1-x1.5.safetensors", 
                      2: "latent-upscaler-v2.1_SDv1-x2.0.safetensors"}

BASE_MODEL_RESOLUTION = 512  # Базова роздільна здатність моделі, від якої починається апскейл

LOG_LEVEL = logging.WARNING

SAVE_DETAILED_INTERMEDIATE_DATA = True # зберігає більшу кількість проміжних зображень. тепер зберігаються зображнння до і після апскейлу

logging.info(f"Checkpoint models folder: {CHECKPOINT_MODELS_DIR}")
logging.info(f"VAE models folder: {VAE_MODELS_DIR}")
logging.info(f"AI upscalers folder: {LATENT_UPSCALERS_DIR}")
logging.info(f"Active upscaling factors: {list(AI_UPSCALER_FILES.keys())}")