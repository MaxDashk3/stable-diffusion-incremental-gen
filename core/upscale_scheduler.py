import math
import logging
import config
from diffusers import EulerDiscreteScheduler

class UpscaleScheduler():
    
    @staticmethod
    def _calculate_initial_resolution(target_res: tuple[int, int], base_res: int = 512) -> tuple[int, int]:
        target_width, target_height = target_res
        aspect_ratio = target_width / target_height
        base_area = base_res * base_res
        
        init_height = math.sqrt(base_area / aspect_ratio)
        init_width = init_height * aspect_ratio
        
        init_width_aligned = max(8, int(round(init_width / 8) * 8))
        init_height_aligned = max(8, int(round(init_height / 8) * 8))
        
        return (init_width_aligned, init_height_aligned)
    
    @staticmethod
    def calculate_upscale_steps(init_res: tuple[int, int], target_res: tuple[int, int], step_ratio: float) -> dict:
        """
        Returns total upscale factor between target and init res, calculates amount of steps needed to do with set factor 
        for latent upscale and final resolution (possibly overshot because of fixed upscale factor steps)
        """
        if step_ratio <= 1.0:
            raise ValueError("step_ratio must be greater than 1.0 to upscale.")
            
        init_w, init_h = init_res
        target_w, target_h = target_res
        total_factor = max(target_w / init_w, target_h / init_h)
        
        current_w, current_h = init_w, init_h
        upscale_cycles = 0
        
        while current_w < target_w or current_h < target_h:
            upscale_cycles += 1
            latent_w, latent_h = current_w // 8, current_h // 8
            
            new_latent_w = math.floor(latent_w * step_ratio)
            new_latent_h = math.floor(latent_h * step_ratio)
            
            current_w, current_h = new_latent_w * 8, new_latent_h * 8

        return {
            "total_factor": total_factor,
            "upscale_cycles": upscale_cycles,
            "final_resolution": (current_w, current_h)
        }

    @staticmethod
    def get_schedule(target_res: tuple[int, int], total_steps: int, factor: float, upscale_start_step: int, noise_amount: float) -> list[dict]:
        """
        Generates a custom sawtooth playbook.
        Instead of just returning a list of factors, it returns the exact
        'virtual steps' and 'slice indices' needed to trick the default 
        scheduler into generating our custom timestep peaks.
        """
        # Safety Clamps
        upscale_start_step = max(1, min(upscale_start_step, total_steps - 1))
        
        init_res = UpscaleScheduler._calculate_initial_resolution(target_res, getattr(config, "BASE_MODEL_RESOLUTION", 512))
        upscale_cycles = UpscaleScheduler.calculate_upscale_steps(init_res, target_res, factor)["upscale_cycles"]
        
        schedule = []
        
        # --- PHASE 0: Base Generation ---
        # It takes all steps up to upscale_start_step to reach 0% noise.
        base_steps = upscale_start_step if upscale_cycles > 0 else total_steps
        
        schedule.append({
            "phase": "base",
            "virtual_total_steps": base_steps,  # Tell scheduler to make a curve of this length
            "start_step_index": 0,              # Start from the top of the curve
            "steps_to_run": base_steps,  # Run all of them
            "factor": 1.0,
            "noise": 1.0
        })
        
        # --- PHASE 1+: Upscale Cycles ---
        if upscale_cycles > 0:
            remaining_steps = total_steps - base_steps
            
            # Distribute remaining steps evenly across however many upscale cycles we have
            steps_per_cycle = remaining_steps // upscale_cycles
            remainder = remaining_steps % upscale_cycles
            
            for i in range(upscale_cycles):
                # Add any remainder steps to the final cycle so we perfectly hit 'total_steps'
                cycle_steps = steps_per_cycle + (remainder if i == upscale_cycles - 1 else 0)
                
                # To get a timeline curve that starts at our exact `noise_amount` peak 
                # and decays to 0 over exactly `cycle_steps`, we calculate how long 
                # the "full" curve would theoretically be.
                virtual_steps = int(cycle_steps / noise_amount) if noise_amount > 0 else cycle_steps
                
                # We slice the tail end off that virtual curve
                start_index = virtual_steps - cycle_steps
                
                schedule.append({
                    "phase": f"upscale_{i+1}",
                    "virtual_total_steps": virtual_steps,
                    "start_step_index": start_index,
                    "steps_to_run": cycle_steps,
                    "factor": factor,
                    "noise": noise_amount
                })
                
        logging.info(f"Successfully calculated Sawtooth Schedule: {len(schedule)} phases.")
        return schedule

    @staticmethod
    def generate_timesteps_from_playbook(playbook: list[dict], device = config.DEVICE, ref_scheduler = EulerDiscreteScheduler()) -> list[float]:
        """
        Takes the custom sawtooth playbook metadata and maps it to a single 
        master list of standard decreasing discrete Euler timesteps (integers from 999 to 0).
        """
        # Create a lightweight temporary standard scheduler to act as a mathematical reference
        master_timesteps = []
        
        for phase in playbook:
            v_total = phase["virtual_total_steps"]
            start_idx = phase["start_step_index"]
            run_count = phase["steps_to_run"]
            
            # 1. Ask Euler to generate a clean decay curve of this virtual length
            ref_scheduler.set_timesteps(v_total, device=device)
            virtual_curve = ref_scheduler.timesteps.tolist()
            
            # 2. Slice out the exact chunk needed for this specific graph peak
            # Example: For a 40% noise peak, we skip the top 60% of high-noise steps
            phase_timesteps = virtual_curve[start_idx : start_idx + run_count]
            
            # 3. Append to our master sequence
            master_timesteps.extend(phase_timesteps)
            
        # Ensure they are all standard clean Python integers
        return master_timesteps


# testing
if __name__ == "__main__":
    import json
    
    # Generate the metadata playbook
    playbook = UpscaleScheduler.get_schedule(
        target_res=(2048, 2048), 
        total_steps=50, 
        factor=1.5, 
        upscale_start_step=30, 
        noise_amount=0.4
    )
    print("--- METADATA PLAYBOOK ---")
    print(json.dumps(playbook, indent=2))
    print("\n" + "="*40 + "\n")
    
    # Transform that playbook into the actual numeric schedule!
    master_timeline = UpscaleScheduler.generate_timesteps_from_playbook(playbook, device="cpu")
    
    print("--- MASTER GENERATED TIMESTEPS LIST ---")
    print(f"Total scheduled steps: {len(master_timeline)}")
    print(master_timeline)