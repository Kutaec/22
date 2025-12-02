import requests
import torch
import os
import folder_paths as comfy_paths
import logging
import time
import datetime
import shutil
import json
from PIL import Image, ImageOps, ImageSequence
import node_helpers
import numpy as np
import io
import comfy.utils
import base64

# 使用 __file__ 获取当前文件的真实路径
ROOT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Constants
BASE_URL = "https://api.meshy.ai"
API_HEADERS = {
    "Content-Type": "application/json"
}

# Supported 3D file extensions
SUPPORTED_3D_EXTENSIONS = (
    '.obj',
    '.glb',
    '.fbx',
    '.stl',
    '.usdz',
)

# API Key Parameter
API_KEY_PARAMETER = {
    "api_key": ("APIKEY", {"forceInput": True, "multiline": True}),
}

# Text-to-3D Parameters
TEXT_TO_3D_PARAMETERS = {
    "prompt": ("STRING", {"default": "A 3D model of a cute cat", "multiline": True}),
    "art_style": (["realistic", "cartoon", "low-poly", "sculpture", "pbr"], {"default": "realistic"}),
    "ai_model": (["meshy-4", "meshy-5", "meshy-6"], {"default": "meshy-4"}),
    "topology": (["triangle", "quad"], {"default": "triangle"}),
    "target_polycount": ("INT", {"default": 30000, "min": 100, "max": 300000, "step": 1000}),
    "seed": ("INT", {"default": 0, "min": -1, "max": 2147483647, "step": 1}),
    "enable_pbr": ("BOOLEAN", {"default": True}),
}

# Image-to-3D Parameters
IMAGE_TO_3D_PARAMETERS = {
    "image": ("IMAGE", {"forceInput": True}),
    "ai_model": (["meshy-4", "meshy-5", "meshy-6"], {"default": "meshy-4"}),
    "topology": (["triangle", "quad"], {"default": "triangle"}),
    "target_polycount": ("INT", {"default": 30000, "min": 100, "max": 300000, "step": 1000}),
    "enable_pbr": ("BOOLEAN", {"default": True}),
}


def post_request(endpoint, api_key, data, max_retries=5, delay=2):
    """Send POST request to Meshy API"""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    full_url = f"{BASE_URL}{endpoint}"
    
    print(f"[Meshy] POST Request to: {full_url}")
    print(f"[Meshy] Request data: {json.dumps(data, indent=2)}")
    
    for attempt in range(max_retries):
        try:
            response = requests.post(full_url, headers=headers, json=data)
            print(f"[Meshy] Response status code: {response.status_code}")
            print(f"[Meshy] Response body: {response.text[:500]}")
            response.raise_for_status()
            result = response.json()
            print(f"[Meshy] Parsed response: {result}")
            return result
        except requests.ConnectionError as e:
            print(f"[Meshy] Connection error: {e}. Retrying {attempt + 1}/{max_retries}...")
        except requests.Timeout as e:
            print(f"[Meshy] Timeout error: {e}. Retrying {attempt + 1}/{max_retries}...")
        except requests.HTTPError as e:
            print(f"[Meshy] HTTP error: {e}")
            print(f"[Meshy] Response text: {response.text if response else 'No response'}")
            if response and response.status_code == 401:
                print("[Meshy] ERROR: Authentication failed. Please check your API key.")
            break
        except Exception as e:
            print(f"[Meshy] Unexpected error: {e}. Retrying {attempt + 1}/{max_retries}...")
        
        time.sleep(delay)
    
    print("[Meshy] ERROR: Max retries reached. Request failed.")
    return None


def get_request(endpoint, api_key, max_retries=5, delay=2):
    """Send GET request to Meshy API"""
    headers = {
        "Authorization": f"Bearer {api_key}"
    }
    full_url = f"{BASE_URL}{endpoint}"
    
    for attempt in range(max_retries):
        try:
            response = requests.get(full_url, headers=headers)
            response.raise_for_status()
            return response.json()
        except requests.ConnectionError as e:
            print(f"[Meshy] Connection error: {e}. Retrying {attempt + 1}/{max_retries}...")
        except requests.Timeout as e:
            print(f"[Meshy] Timeout error: {e}. Retrying {attempt + 1}/{max_retries}...")
        except requests.HTTPError as e:
            print(f"[Meshy] HTTP error: {e}. Response: {response.text if response else 'No response'}")
            break
        except Exception as e:
            logging.info(f"An unexpected error occurred: {e}. Retrying {attempt + 1}/{max_retries}...")
        
        time.sleep(delay)
    
    logging.error("[ Meshy.get_request ] Max retries reached. Request failed.")
    return None


def check_task_status(api_key, task_id, task_type="text-to-3d"):
    """Check the status of a task"""
    # Image-to-3D uses v1 API, Text-to-3D uses v2 API
    if task_type == "image-to-3d":
        endpoint = f"/openapi/v1/{task_type}/{task_id}"
    else:
        endpoint = f"/openapi/v2/{task_type}/{task_id}"
    return get_request(endpoint, api_key)


def load_image(image_path):
    """Load image from file path"""
    img = node_helpers.pillow(Image.open, image_path)
    
    output_images = []
    w, h = None, None

    excluded_formats = ['MPO']
    
    for i in ImageSequence.Iterator(img):
        i = node_helpers.pillow(ImageOps.exif_transpose, i)

        if i.mode == 'I':
            i = i.point(lambda i: i * (1 / 255))
        image = i.convert("RGB")

        if len(output_images) == 0:
            w = image.size[0]
            h = image.size[1]
        
        if image.size[0] != w or image.size[1] != h:
            continue
        
        image = np.array(image).astype(np.float32) / 255.0
        image = torch.from_numpy(image)[None,]
        output_images.append(image)

    if len(output_images) > 1 and img.format not in excluded_formats:
        output_image = torch.cat(output_images, dim=0)
    else:
        output_image = output_images[0]

    return output_image


def get_error_image():
    """Get error placeholder image"""
    error_img_path = os.path.join(ROOT_PATH, 'asset', 'error.png')
    if os.path.exists(error_img_path):
        return load_image(error_img_path)
    # Return a simple red placeholder if error.png doesn't exist
    error_tensor = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
    error_tensor[..., 0] = 1.0  # Red channel
    return error_tensor


def tensor_to_base64(tensor):
    """Convert a PyTorch tensor to base64 encoded string"""
    array = tensor.cpu().numpy()
    array = (array * 255).astype('uint8')
    image = Image.fromarray(array, 'RGB')
    img_byte_arr = io.BytesIO()
    image.save(img_byte_arr, format='PNG')
    img_byte_arr.seek(0)
    return base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')


def tensor_to_data_url(tensor):
    """Convert a PyTorch tensor to data URL"""
    base64_str = tensor_to_base64(tensor)
    return f"data:image/png;base64,{base64_str}"


def download_file(url, save_path, max_retries=5):
    """Download a file from URL"""
    for attempt in range(max_retries):
        try:
            with requests.get(url, stream=True) as r:
                r.raise_for_status()
                with open(save_path, "wb") as f:
                    shutil.copyfileobj(r.raw, f)
            return True
        except Exception as e:
            logging.error(f"Error downloading file: {e}")
            if attempt < max_retries - 1:
                logging.info("Retrying...")
                time.sleep(2)
            else:
                logging.error(f"Failed to download file after {max_retries} attempts.")
    return False


def download_task_result(api_key, task_id, task_type="text-to-3d"):
    """Download the result of a completed task"""
    task_info = check_task_status(api_key, task_id, task_type)
    
    if not task_info or task_info.get("status") != "SUCCEEDED":
        logging.error(f"Task not completed or failed: {task_info}")
        return None, None, None, None, ""
    
    # Create save directory with task_id for easy identification
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    save_dir = os.path.join(comfy_paths.get_output_directory(), f"meshy_{timestamp}_{task_id[:8]}")
    os.makedirs(save_dir, exist_ok=True)
    
    model_file_path = ""
    thumbnail = get_error_image()
    base_color = get_error_image()
    normal = get_error_image()
    metallic_roughness = get_error_image()
    
    print(f"\n{'='*60}")
    print(f"[Meshy] 📁 SAVE DIRECTORY: {save_dir}")
    print(f"{'='*60}")
    
    # Download 3D model files
    model_urls = task_info.get("model_urls", {})
    for format_type, url in model_urls.items():
        if url:
            filename = f"model.{format_type}"
            file_path = os.path.join(save_dir, filename)
            if download_file(url, file_path):
                print(f"[Meshy] ✅ Downloaded: {file_path}")
                if format_type == "glb":
                    model_file_path = file_path
    
    # If no GLB, use any available model
    if not model_file_path:
        for format_type in ["fbx", "obj", "usdz"]:
            if model_urls.get(format_type):
                model_file_path = os.path.join(save_dir, f"model.{format_type}")
                break
    
    # Download thumbnail
    thumbnail_url = task_info.get("thumbnail_url", "")
    if thumbnail_url:
        thumbnail_path = os.path.join(save_dir, "thumbnail.png")
        if download_file(thumbnail_url, thumbnail_path):
            print(f"[Meshy] ✅ Downloaded: {thumbnail_path}")
            thumbnail = load_image(thumbnail_path)
    
    # Download texture files
    texture_urls = task_info.get("texture_urls", [])
    if texture_urls and len(texture_urls) > 0:
        texture_info = texture_urls[0]
        
        # Base color
        if texture_info.get("base_color"):
            bc_path = os.path.join(save_dir, "base_color.png")
            if download_file(texture_info["base_color"], bc_path):
                print(f"[Meshy] ✅ Downloaded: {bc_path}")
                base_color = load_image(bc_path)
        
        # Normal map
        if texture_info.get("normal"):
            normal_path = os.path.join(save_dir, "normal.png")
            if download_file(texture_info["normal"], normal_path):
                print(f"[Meshy] ✅ Downloaded: {normal_path}")
                normal = load_image(normal_path)
        
        # Metallic/Roughness
        if texture_info.get("metallic"):
            metallic_path = os.path.join(save_dir, "metallic.png")
            if download_file(texture_info["metallic"], metallic_path):
                print(f"[Meshy] ✅ Downloaded: {metallic_path}")
                metallic_roughness = load_image(metallic_path)
        elif texture_info.get("roughness"):
            roughness_path = os.path.join(save_dir, "roughness.png")
            if download_file(texture_info["roughness"], roughness_path):
                print(f"[Meshy] ✅ Downloaded: {roughness_path}")
                metallic_roughness = load_image(roughness_path)
    
    print(f"\n[Meshy] 🎯 MODEL PATH: {model_file_path}")
    print(f"[Meshy] 📂 ALL FILES IN: {save_dir}")
    print(f"{'='*60}\n")
    
    return thumbnail, base_color, normal, metallic_roughness, model_file_path


def log_info(data, name):
    """Log information in a formatted way"""
    logging.info(f"[ Meshy.{name} ]")
    if isinstance(data, dict):
        logging.info(json.dumps(data, indent=4))
    elif isinstance(data, list):
        for item in data:
            logging.info(f"  - {item}")
    else:
        logging.info(str(data))


# ==================== Node Classes ====================

class MeshyAPIKey:
    """Node to input Meshy API Key
    
    Input your Meshy API key here. All Meshy generation nodes require this connection.
    Get your API key from: https://www.meshy.ai/api
    """
    
    RETURN_TYPES = ("APIKEY",)
    RETURN_NAMES = ("api_key",)
    FUNCTION = "main_func"
    CATEGORY = "Mesh/Meshy"

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "api_key": ("STRING", {"default": "Get your API KEY from: https://www.meshy.ai/api", "multiline": True, "tooltip": "Enter your Meshy API key. Get it from https://www.meshy.ai/api"})
            },
        }

    def main_func(self, api_key):
        return (api_key,)


class MeshyTextTo3DPreview:
    """Node to create Text-to-3D Preview task
    
    Generate a preview 3D model from text description using Meshy AI.
    This node will automatically poll for completion and download the result.
    Outputs include thumbnail, textures, and the 3D model file path.
    """
    
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING", "STRING",)
    RETURN_NAMES = ("thumbnail", "base_color", "normal", "metallic_roughness", "model_path", "task_id")
    FUNCTION = "main_func"
    OUTPUT_NODE = True
    CATEGORY = "Mesh/Meshy"

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "api_key": ("APIKEY", {"forceInput": True}),
                "prompt": ("STRING", {"default": "A 3D model of a cute cat", "multiline": True, "tooltip": "Text description of the 3D model you want to generate"}),
                "art_style": (["realistic", "cartoon", "low-poly", "sculpture", "pbr"], {"default": "realistic", "tooltip": "Visual style of the generated model"}),
                "ai_model": (["meshy-4", "meshy-5", "latest"], {"default": "latest", "tooltip": "AI model version to use (latest recommended)"}),
            },
            "optional": {
                "negative_prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "What to avoid in the generation"}),
                "topology": (["triangle", "quad"], {"default": "triangle", "tooltip": "Mesh topology type"}),
                "target_polycount": ("INT", {"default": 30000, "min": 100, "max": 300000, "step": 1000, "tooltip": "Target polygon count (100-300,000)"}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647, "step": 1, "tooltip": "Random seed (-1 for random)"}),
                "enable_pbr": ("BOOLEAN", {"default": True, "tooltip": "Enable PBR textures (only for meshy-5 and later)"}),
            },
        }

    def main_func(self, api_key, prompt, art_style, ai_model="latest", negative_prompt="", topology="triangle", 
                  target_polycount=30000, seed=-1, enable_pbr=True):
        
        # Prepare request data
        data = {
            "mode": "preview",
            "prompt": prompt,
            "art_style": art_style,
            "ai_model": ai_model,
            "topology": topology,
            "target_polycount": target_polycount,
            "should_remesh": True,
        }
        
        if seed >= 0:
            data["seed"] = seed
        
        if negative_prompt:
            data["negative_prompt"] = negative_prompt
            
        if ai_model != "meshy-4":  # enable_pbr only for meshy-5 and meshy-6
            data["enable_pbr"] = enable_pbr
        
        print(f"[Meshy] TextTo3D Preview Request: {data}")
        
        # Submit task
        response = post_request("/openapi/v2/text-to-3d", api_key, data)
        
        if not response:
            print(f"[Meshy] ERROR: No response received from API")
            error_img = get_error_image()
            return (error_img, error_img, error_img, error_img, "", "")
        
        if "result" not in response:
            print(f"[Meshy] ERROR: 'result' not in response. Full response: {response}")
            error_img = get_error_image()
            return (error_img, error_img, error_img, error_img, "", "")
        
        task_id = response["result"]
        print(f"[Meshy] Task created successfully! Task ID: {task_id}")
        
        # Poll for completion
        return self.poll_and_download(api_key, task_id)
    
    def poll_and_download(self, api_key, task_id):
        """Poll task status and download result when complete"""
        polling_interval = 5
        max_wait_time = 600  # 10 minutes max
        elapsed_time = 0
        
        print(f"[Meshy] Starting to poll task status for task: {task_id}")
        pbar = comfy.utils.ProgressBar(100)
        
        while elapsed_time < max_wait_time:
            task_info = check_task_status(api_key, task_id, "text-to-3d")
            
            if not task_info:
                print("[Meshy] ERROR: Failed to get task status")
                break
            
            status = task_info.get("status", "")
            progress = task_info.get("progress", 0)
            
            print(f"[Meshy] Task status: {status}, Progress: {progress}%")
            pbar.update(progress)
            
            if status == "SUCCEEDED":
                print("[Meshy] Task completed successfully! Downloading result...")
                result = download_task_result(api_key, task_id, "text-to-3d")
                # result = (thumbnail, base_color, normal, metallic_roughness, model_path)
                return (result[0], result[1], result[2], result[3], result[4], task_id)
            
            if status in ["FAILED", "CANCELED"]:
                error_msg = task_info.get("task_error", {}).get("message", "Unknown error")
                print(f"[Meshy] ERROR: Task failed: {error_msg}")
                break
            
            time.sleep(polling_interval)
            elapsed_time += polling_interval
        
        print("[Meshy] ERROR: Task did not complete in time or failed")
        error_img = get_error_image()
        return (error_img, error_img, error_img, error_img, "", "")


class MeshyTextTo3DRefine:
    """Node to create Text-to-3D Refine task (from preview)
    
    Refine a preview model with enhanced textures and details.
    Requires the task_id from Meshy - Text to 3D (Preview) node.
    This will improve the quality and add better textures to the preview model.
    """
    
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING",)
    RETURN_NAMES = ("thumbnail", "base_color", "normal", "metallic_roughness", "model_path")
    FUNCTION = "main_func"
    OUTPUT_NODE = True
    CATEGORY = "Mesh/Meshy"

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "api_key": ("APIKEY", {"forceInput": True}),
                "preview_task_id": ("STRING", {"default": "", "multiline": False, "tooltip": "Task ID from Meshy - Text to 3D (Preview) node output"}),
            },
            "optional": {
                "texture_prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Additional prompt for texturing (optional)"}),
                "enable_pbr": ("BOOLEAN", {"default": True, "tooltip": "Enable PBR textures"}),
            },
        }

    def main_func(self, api_key, preview_task_id, texture_prompt="", enable_pbr=True):
        
        # Validate preview_task_id
        if not preview_task_id or preview_task_id.strip() == "":
            print("[Meshy] ERROR: preview_task_id is required! Please run TextTo3DPreview first and connect its task_id output.")
            error_img = get_error_image()
            return (error_img, error_img, error_img, error_img, "")
        
        # Prepare request data
        data = {
            "mode": "refine",
            "preview_task_id": preview_task_id.strip(),
            "enable_pbr": enable_pbr,
        }
        
        if texture_prompt:
            data["texture_prompt"] = texture_prompt
        
        log_info(data, "TextTo3D Refine Request")
        
        # Submit task
        response = post_request("/openapi/v2/text-to-3d", api_key, data)
        
        if not response or "result" not in response:
            logging.error(f"Failed to create Text-to-3D refine task: {response}")
            error_img = get_error_image()
            return (error_img, error_img, error_img, error_img, "")
        
        task_id = response["result"]
        logging.info(f"Refine task created with ID: {task_id}")
        
        # Poll for completion
        return self.poll_and_download(api_key, task_id)
    
    def poll_and_download(self, api_key, task_id):
        """Poll task status and download result when complete"""
        polling_interval = 5
        max_wait_time = 600
        elapsed_time = 0
        
        pbar = comfy.utils.ProgressBar(100)
        
        while elapsed_time < max_wait_time:
            task_info = check_task_status(api_key, task_id, "text-to-3d")
            
            if not task_info:
                logging.error("Failed to get task status")
                break
            
            status = task_info.get("status", "")
            progress = task_info.get("progress", 0)
            
            logging.info(f"Task status: {status}, Progress: {progress}%")
            pbar.update(progress)
            
            if status == "SUCCEEDED":
                logging.info("Refine task completed successfully!")
                result = download_task_result(api_key, task_id, "text-to-3d")
                # result = (thumbnail, base_color, normal, metallic_roughness, model_path)
                return (result[0], result[1], result[2], result[3], result[4])
            
            if status in ["FAILED", "CANCELED"]:
                error_msg = task_info.get("task_error", {}).get("message", "Unknown error")
                logging.error(f"Task failed: {error_msg}")
                break
            
            time.sleep(polling_interval)
            elapsed_time += polling_interval
        
        error_img = get_error_image()
        return (error_img, error_img, error_img, error_img, "", "")


class MeshyImageTo3D:
    """Node to create Image-to-3D task
    
    Convert an input image into a 3D model using Meshy AI.
    Supports multiple AI models and customizable output settings.
    The node will automatically poll for completion and download the result.
    """
    
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING",)
    RETURN_NAMES = ("thumbnail", "base_color", "normal", "metallic_roughness", "model_path")
    FUNCTION = "main_func"
    OUTPUT_NODE = True
    CATEGORY = "Mesh/Meshy"

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "api_key": ("APIKEY", {"forceInput": True}),
                "image": ("IMAGE", {"forceInput": True, "tooltip": "Input image to convert to 3D model"}),
            },
            "optional": {
                "ai_model": (["meshy-4", "meshy-5", "latest"], {"default": "latest", "tooltip": "AI model version to use (latest recommended)"}),
                "topology": (["triangle", "quad"], {"default": "triangle", "tooltip": "Mesh topology type"}),
                "target_polycount": ("INT", {"default": 30000, "min": 100, "max": 300000, "step": 1000, "tooltip": "Target polygon count (100-300,000)"}),
                "enable_pbr": ("BOOLEAN", {"default": False, "tooltip": "Enable PBR textures"}),
                "should_remesh": ("BOOLEAN", {"default": True, "tooltip": "Enable remeshing for better topology"}),
                "should_texture": ("BOOLEAN", {"default": True, "tooltip": "Generate textures for the model"}),
            },
        }

    def main_func(self, api_key, image, ai_model="latest", topology="triangle", 
                  target_polycount=30000, enable_pbr=False, should_remesh=True, should_texture=True):
        
        # Convert image tensor to data URL
        if len(image.shape) == 4:
            image = image[0]  # Take first image if batch
        
        image_data_url = tensor_to_data_url(image)
        
        # Prepare request data
        data = {
            "image_url": image_data_url,
            "ai_model": ai_model,
            "topology": topology,
            "target_polycount": target_polycount,
            "should_remesh": should_remesh,
            "should_texture": should_texture,
            "enable_pbr": enable_pbr,
        }
        
        print(f"[Meshy] ImageTo3D: image_url length = {len(image_data_url)} chars")
        log_info({"ai_model": ai_model, "topology": topology, "target_polycount": target_polycount}, "ImageTo3D Request")
        
        # Submit task - Image-to-3D uses v1 API
        response = post_request("/openapi/v1/image-to-3d", api_key, data)
        
        if not response or "result" not in response:
            logging.error(f"Failed to create Image-to-3D task: {response}")
            error_img = get_error_image()
            return (error_img, error_img, error_img, error_img, "")
        
        task_id = response["result"]
        logging.info(f"Image-to-3D task created with ID: {task_id}")
        
        # Poll for completion
        return self.poll_and_download(api_key, task_id)
    
    def poll_and_download(self, api_key, task_id):
        """Poll task status and download result when complete"""
        polling_interval = 5
        max_wait_time = 600
        elapsed_time = 0
        
        pbar = comfy.utils.ProgressBar(100)
        
        while elapsed_time < max_wait_time:
            task_info = check_task_status(api_key, task_id, "image-to-3d")
            
            if not task_info:
                logging.error("Failed to get task status")
                break
            
            status = task_info.get("status", "")
            progress = task_info.get("progress", 0)
            
            logging.info(f"Task status: {status}, Progress: {progress}%")
            pbar.update(progress)
            
            if status == "SUCCEEDED":
                logging.info("Image-to-3D task completed successfully!")
                result = download_task_result(api_key, task_id, "image-to-3d")
                return (result[0], result[1], result[2], result[3], result[4])
            
            if status in ["FAILED", "CANCELED"]:
                error_msg = task_info.get("task_error", {}).get("message", "Unknown error")
                logging.error(f"Task failed: {error_msg}")
                break
            
            time.sleep(polling_interval)
            elapsed_time += polling_interval
        
        error_img = get_error_image()
        return (error_img, error_img, error_img, error_img, "", "")




# Node mappings for ComfyUI
NODE_CLASS_MAPPINGS = {
    "MeshyAPIKey": MeshyAPIKey,
    "MeshyTextTo3DPreview": MeshyTextTo3DPreview,
    "MeshyTextTo3DRefine": MeshyTextTo3DRefine,
    "MeshyImageTo3D": MeshyImageTo3D,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MeshyAPIKey": "Meshy - API Key",
    "MeshyTextTo3DPreview": "Meshy - Text to 3D (Preview)",
    "MeshyTextTo3DRefine": "Meshy - Text to 3D (Refine)",
    "MeshyImageTo3D": "Meshy - Image to 3D",
}

