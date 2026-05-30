from core.custom_pipeline import ProgressiveUpscalePipeline
from core.image_utils import ImageUtils
from core.model_manager import ModelManager
from core.upscale_scheduler import UpscaleScheduler
import config
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Tuple, Optional
import random
import torch
import logging
import os

logging.basicConfig(
    level=config.LOG_LEVEL,
    force=True,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)

app = FastAPI()


class GenerationRequest(BaseModel):
    prompt: str
    negative_prompt: str = ""
    target_res: Tuple[int, int]
    num_inference_steps: int
    guidance_scale: float
    upscale_factor: Optional[float] = None
    upscale_start_step: Optional[int] = None
    noise_amount: Optional[float] = None
    clip_skip: Optional[int] = 0
    save_intermediates: Optional[bool] = False
    seed: Optional[int] = None
    batch: Optional[int] = 1
    model_file: str
    sampler_name: Optional[str] = "CustomEuler"
    vae_file: Optional[str] = None
    sharpening: Optional[float] = 0.02


import asyncio

app = FastAPI()

# CORS & Static Mounts
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/outputs", StaticFiles(directory=config.OUTPUTS_DIR), name="outputs")


gpu_lock = asyncio.Lock()

current_progress = {
    "percentage": 0,
    "status": "idle",
    "images_in_queue": 0,
    "completed_files": [] 
}

@app.get("/progress")
async def get_progress():
    return current_progress
def run_generation_task(req: GenerationRequest, loop: asyncio.AbstractEventLoop):
    global current_progress
    
    future = asyncio.run_coroutine_threadsafe(gpu_lock.acquire(), loop)
    future.result()

    try:
        current_progress["percentage"] = 0
        current_progress["status"] = "generating"

        base_pipe = ModelManager.get_pipeline(
            model_file=req.model_file, 
            sampler_name=req.sampler_name,
            vae_file=req.vae_file,
        )
        runner = ProgressiveUpscalePipeline(base_pipe)

        def step_callback(pipe, step_index, timestep, callback_kwargs):
            percent = int(((step_index + 1) / req.num_inference_steps) * 100)
            current_progress["percentage"] = percent
            return callback_kwargs

        start_seed = req.seed if req.seed is not None else random.randint(0, 2**32 - 1)

        for i in range(req.batch):
            current_seed = start_seed + i
            logging.info(f"Generating image {i+1}/{req.batch} | Seed: {current_seed}")
            
            base_pipe.scheduler.set_timesteps(
                timesteps=torch.Tensor.cpu(base_pipe.scheduler.timesteps), 
                device=config.DEVICE
            )            
            generator = torch.Generator(device=config.DEVICE).manual_seed(current_seed)
            
            generated_data = runner.generate(
                prompt=req.prompt,
                negative_prompt=req.negative_prompt,
                target_res=req.target_res,
                num_inference_steps=req.num_inference_steps,
                guidance_scale=req.guidance_scale,
                upscale_factor=req.upscale_factor,
                upscale_start_step=req.upscale_start_step,
                noise_amount=req.noise_amount,
                clip_skip=req.clip_skip,
                generator=generator,
                return_metadata=True,
                callback_on_step_end=step_callback,
                save_intermediates=req.save_intermediates,
                sharpening=req.sharpening
            )
            
            img, metadata = generated_data
            metadata["model_file"] = req.model_file
            if req.vae_file:
                metadata["vae_file"] = req.vae_file
            file_name = ImageUtils.save(img, config.OUTPUTS_DIR, metadata)
            file_url = f"http://127.0.0.1:8000/outputs/{file_name}"
            
            current_progress["completed_files"].append(file_url)
            current_progress["images_in_queue"] -= 1

        current_progress["status"] = "finished"
        current_progress["percentage"] = 100

    finally:
        asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop)
        loop.call_soon_threadsafe(gpu_lock.release)


@app.post("/generate")
async def generate_images(req: GenerationRequest, background_tasks: BackgroundTasks):
    global current_progress
    
    loop = asyncio.get_running_loop()

    if current_progress["status"] == "generating":
        current_progress["images_in_queue"] += req.batch
    else:
        current_progress["percentage"] = 0
        current_progress["status"] = "generating"
        current_progress["images_in_queue"] = req.batch
        current_progress["completed_files"] = []

    background_tasks.add_task(run_generation_task, req, loop)
    
    return {"status": "Queued", "message": "Generation added to background queue."}

@app.get("/models")
async def get_models():
    """Returns a list of model filenames for the React dropdown"""
    models = [f.name for f in ModelManager.get_available_models()]
    return {"models": models}

@app.get("/vaes")
async def get_vaes():
    """Returns a list of VAE filenames for the React dropdown"""
    vaes = [f.name for f in ModelManager.get_available_vaes()]
    return {"vaes": vaes}

@app.get("/gallery")
async def get_gallery():
    """"Returns a list of all generated image URLs, sorted newest first"""
    if not os.path.exists(config.OUTPUTS_DIR):
        return {"images": []}

    all_files = [
        os.path.join(config.OUTPUTS_DIR, f) 
        for f in os.listdir(config.OUTPUTS_DIR) 
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))
    ]

    all_files.sort(key=os.path.getmtime, reverse=True)

    image_urls = []
    for file_path in all_files:
        file_name = os.path.basename(file_path)
        image_urls.append(f"http://127.0.0.1:8000/outputs/{file_name}")

    return {"images": image_urls}

@app.get("/metadata/{filename}")
async def get_metadata(filename: str):
    """Reads the PNG info chunks to display prompt settings in the UI"""
    file_path = os.path.join(config.OUTPUTS_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Image not found")
    
    metadata = ImageUtils.read_metadata(file_path)
    return {"metadata": metadata}

class SchedulePreviewRequest(BaseModel):
    target_res: Tuple[int, int]
    total_steps: int
    factor: float
    upscale_start_step: int
    noise_amount: float

@app.get("/upscalers")
async def get_upscalers():
    """Returns the available upscaler models"""
    return {"upscalers": list(config.AI_UPSCALER_FILES.keys())}

@app.post("/upscale-info")
async def get_upscale_info(req: SchedulePreviewRequest):
    """Returns the calculated upscale steps and phase schedule for UI graphing"""
    try:
        calc_data = UpscaleScheduler.calculate_upscale_steps(
            target_res=req.target_res, 
            step_ratio=req.factor
        )
        
        schedule_data = UpscaleScheduler.get_schedule(
            target_res=req.target_res, 
            total_steps=req.total_steps, 
            factor=req.factor, 
            upscale_start_step=req.upscale_start_step, 
            noise_amount=req.noise_amount
        )
        
        timesteps = UpscaleScheduler.generate_timesteps_from_playbook(schedule_data)

        return {
            "calculation": calc_data,
            "schedule": schedule_data,
            "timesteps": list(timesteps)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))