import os
import json
import argparse
import torch
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision.utils import save_image
from tqdm import tqdm

# import flow align stuff
from utils import util
from diffusion.editing.sd3_edit import get_editor

data_path = "PIE-Bench_v1"
output_dir = "output"
method = "flowalign"                
method_output = "flowalign_results"    
img_shape = 512                      
cfg_scale = 10
nfe = 33                           
n_start = 0
overwrite = False                
seed = 123 #this is what the authors use..
device = "cuda"

def run_benchmark():
    data_root = Path(data_path)
    img_root = data_root / "annotation_images"
    mapping_file = data_root / "mapping_file.json"

    if not mapping_file.exists():
        raise FileNotFoundError(f"could NOT find {mapping_file}.")

    # load the model
    print(f"Loading ({method})...")
    sampler = get_editor(method)
    sampler = sampler.to(device=device)

    
    print(f"loading benchmark map from {mapping_file}...")
    with open(mapping_file, 'r') as f:
        mapping = json.load(f)

    # loop images
    for file_id, item in tqdm(mapping.items(), desc="Benchmarking"):
        
        rel_image_path = item['image_path']
        
        src_prompt = item['original_prompt'].replace("[", "").replace("]", "")
        tgt_prompt = item['editing_prompt'].replace("[", "").replace("]", "")
        
        # eg- output/flowalign_results/annotation_images/0_random_140/00000.jpg
        save_path = Path(output_dir) / method_output / "annotation_images" / rel_image_path
        
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # skip! for continuation/resuming..
        if save_path.exists() and not overwrite:
            continue

        # load src
        src_img_path = img_root / rel_image_path
        if not src_img_path.exists():
            print(f"Skipping missing file: {src_img_path}")
            continue
            
        src_pil = Image.open(src_img_path).convert("RGB").resize((img_shape, img_shape))
        
        src_img = torch.from_numpy(np.array(src_pil)).float() / 127.5 - 1.0
        src_img = src_img.permute(2, 0, 1).unsqueeze(0) # [1, 3, h, w]

        # run
        with torch.no_grad():
            output = sampler.sample(
                src_img=src_img.to(device),
                src_prompt=src_prompt,
                tgt_prompt=tgt_prompt,
                null_prompt="",
                NFE=nfe,
                img_shape=(img_shape, img_shape),
                n_start=n_start,
                cfg_scale=cfg_scale
            )

        save_image(output, save_path, normalize=True)

if __name__ == '__main__':
    util.set_seed(seed)
    run_benchmark()