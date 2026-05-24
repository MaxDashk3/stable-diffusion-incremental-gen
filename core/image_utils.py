import os
import json
from datetime import datetime
from PIL import Image
from PIL.PngImagePlugin import PngInfo
import logging

class ImageUtils:
    @staticmethod
    def save(image: Image.Image, output_dir: str, metadata: dict = None) -> str:
        """
        Saves image in png format adding metadata
        """
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"gen_{timestamp}.png"
        filepath = os.path.join(output_dir, filename)
        if metadata:
            pnginfo = PngInfo()
            
            meta_json = json.dumps(metadata, ensure_ascii=False)
            
            pnginfo.add_text("parameters", meta_json)
            
            image.save(filepath, format="PNG", pnginfo=pnginfo)
        else:
            image.save(filepath, format="PNG")

        logging.info(f"Image saved successfully: {filepath}")
        return filepath

    @staticmethod
    def read_metadata(filepath: str) -> dict:
        """
        Reads metadata from a saved image
        """
        if not os.path.exists(filepath):
            logging.warning(f"File not found: {filepath}")
            return {}
            
        try:
            with Image.open(filepath) as img:
                info = img.info
                
                if "parameters" in info:
                    meta_json = info["parameters"]
                    metadata = json.loads(meta_json)
                    return metadata
                else:
                    return {}
        except Exception as e:
            logging.warning(f"Error while reading metadata from {filepath}: {e}")
            return {}