import yaml
from pathlib import Path
from PIL import Image
from load_pipe import load_sd3_pipe
import json
from datetime import datetime
import torch
import random
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


full_path = Path("benchmarking/flowedit.yaml").resolve()
root_dir = full_path.parent
project_dir = root_dir.parent

with open("benchmarking/flowedit.yaml", "r") as f:
    data = yaml.safe_load(f)

pipe, sampler = load_sd3_pipe() #load this only once!

device = pipe.device
shift_factor = pipe.vae.config.shift_factor
scaling_factor = pipe.vae.config.scaling_factor

for entry in data:
    img_path = (project_dir/ "benchmarking" / entry["init_img"]).resolve()
    source_img = Image.open(img_path).convert("RGB")
    source_img = source_img.crop(
        (
            0,
            0,
            source_img.width - source_img.width % 16,
            source_img.height - source_img.height % 16,
        )
    )

    source_prompt = entry["source_prompt"]

    #ENCODE here!
    image_src = pipe.image_processor.preprocess(source_img)
    image_src = image_src.to(device).half()

    with torch.autocast("cuda"), torch.inference_mode():
        x0_src_denorm = pipe.vae.encode(image_src).latent_dist.mode()
        x0_src = (x0_src_denorm - shift_factor) * scaling_factor
        x0_src = x0_src.to(device)

    #extract img_name
    img_name = Path(entry["init_img"]).stem
    # save using target code for benchmarking later
    # os.makedirs(f"/results/{tgt_code}", exist_ok=True)
    results_dir = Path.cwd() / "results" / img_name #CHANGE THIS IF RESULT FOLDER IS TO BE CHANGED..>!!
    results_dir.mkdir(parents=True, exist_ok=True)

    for tgt_prompt, tgt_code in zip(entry["target_prompts"], entry["target_codes"]):
        
        

        #checking if it exists (for crashes/resuming)
        out_path = results_dir / f"{tgt_code}.png"
        if out_path.exists():
            print(f"skipping! {tgt_code}.png already exists")
            continue
        
        print("running edit:", tgt_code)
        print("target prompt:", tgt_prompt)
        print("Running FlowEdit...")
        start_time = datetime.now()
        with torch.autocast("cuda"), torch.inference_mode():
            x0_tar = sampler(
                x_src=x0_src,
                source_prompt=source_prompt,
                target_prompt=tgt_prompt,
                num_steps=50,
                n_max=33,
                n_min=0,
                cfg_src=3.5,
                cfg_target=13.5,
            )
            # similar to official..decoding
            x0_tar_denorm = (x0_tar / scaling_factor) + shift_factor
            image_tar = pipe.vae.decode(x0_tar_denorm, return_dict=False)[0]
            image_tar = pipe.image_processor.postprocess(image_tar)[0]
        
        end_time = datetime.now()
        
        image_tar.save(results_dir / f"{tgt_code}.png")

        #creating metadata for reference
        metadata = {
            "source_prompt": source_prompt,
            "target_prompt": tgt_prompt,
            "target_code": tgt_code,
            "params_used": {
                "num_steps": 50,
                "n_max": 33,
                "n_min": 0,
                "cfg_src": 3.5,  #NEEDSA TO BE CHANGED MANUALLY FOR NOW, IF CHANGING THESE VALS!!
                "cfg_target": 13.5
            },
            "time_taken_seconds": str(end_time - start_time)
        }
        with open(results_dir / f"{tgt_code}.json", 'w') as f:
            json.dump(metadata, f, indent=4)
    
                
