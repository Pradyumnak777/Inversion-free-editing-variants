# Inversion-free text based editing techniques

This repository attempts to perform metrics replication of the recent inversionsion-free text based image editing methods, FlowAlign and FlowEdit. Additionally, I have performed an interesting "hijack" of the official codes to propose a **custom** editing technique, built atop FlowAlign.

**(Please read the `report.pdf` file to go through my in-depth report)**

**This repository uses only Stable Diffusion 3 as the baseline rectified-flow model**

## To run FlowEdit-

- After building the environment, navigate to `/FlowEdit`. 
- You can view the Authors' dataset under `/benchmarking`, if you'd like.
- Please head over to `benchmark_functions.py` and place your cache directory in the variable `cache_dir`. If you are not sure, just delete/comment out the variable and also remove the `cache_dir` argument wherever it is used.

(**Please ensure you have all the depndencies installed. If you still encounter dependency issues despite installing the requirements.txt, please install the missing dependencies..**)

You have 2 options here. 

- You can run FlowEdit, by running `process_dataset.py`. Please note that the results will be saved to `results/` folder by default. Then to get the metrics, run `get_metrics.py` and **ENSURE** that the folder you're getting the metrics is set to the `/results` folder (check `get_metrics.py` for this).

- Alternatively, you can also run FlowAlign, benchmarked on the dataset used by FlowEdit (FlowAlign uses the PIEBench dataset by default). Run `process_dataset_flowalign.py` and ensure that the output folder name is changed accordingly. Then, run `get_metrics.py` with the new folder name (check inside `get_metrics.py` for this).   


## To run FlowAlign

- After building the environment, navigate to `/FlowAlign`. 
- You can view the PIE-Bench dataset used to evaluate FlowAlign under `/PIE-Bench_v1`, if you'd like.

(**Please ensure you have all the depndencies installed. If you still encounter dependency issues despite installing the requirements.txt, please install the missing dependencies..**)

You can run FlowAlign by running `get_edit_images.py`. The outputs are stored in `/output` by default. This can be altered by changing the `output_dir` variable in `get_edit_images.py`. Then you can run `evaluate.py` taken from the PIE-Bench repository(*credit: https://github.com/cure-lab/PnPInversion/tree/main*). Make sure to add the concerned output folder under `all_tgt_image_folders` variable in `evaluate.py`. Run it using the following command from the terminal: 

`python3 evaluate.py --tgt_methods flowalign_results --result_path <YOUR_CSV_FILE_NAME>.csv --annotation_mapping_file PIE-Bench_v1/mapping_file.json --src_image_folder PIE-Bench_v1/annotation_images`

Now, the averaged metrics can be extracted by running `get_csv_metrics.py`. Again, ensure that you have the right csv_file name set up inside `get_csv_metrics.py`.



## To run Modified FlowAlign

This is my proposed change. It is meant to serve as a tool to "loosen" up FlowAlign. In the reported metrics, you can se that it interpolates nicely between the metrics of FLowEdit and FlowAlign, with it offering comparing structural similarity scores to FlowAlign, but offering slightly higher CLIP scores than FlowAlign.

- After building the environment, navigate to `/FlowAlign`. 
- You can view the PIE-Bench dataset used to evaluate FlowAlign under `/PIE-Bench_v1`, if you'd like. This method is also evaluated on PIE-Bench dataset.

You can run my custom method by running `get_edit_images_custom.py`. The outputs are stored in `/output_custom` by default. This can be altered by changing the `output_dir` variable in `get_edit_images_custom.py`. Then you can run `evaluate.py` taken from the PIE-Bench repository(*credit: https://github.com/cure-lab/PnPInversion/tree/main*). Make sure to add the concerned output folder(**it is now `/output_custom` by default!**) under `all_tgt_image_folders` variable in `evaluate.py`. Run it using the following command from the terminal: 

`python3 evaluate.py --tgt_methods flowalign_results --result_path <YOUR_CSV_FILE_NAME>.csv --annotation_mapping_file PIE-Bench_v1/mapping_file.json --src_image_folder PIE-Bench_v1/annotation_images`

Now, the averaged metrics can be extracted by running `get_csv_metrics.py`. Again, ensure that you have the right csv_file name set up inside `get_csv_metrics.py`.





*This work is part of my final project for the course Vision and Language(CSE 589) at Penn State, Fall 2025.*

credits:
- https://github.com/FlowAlign/FlowAlign
- https://github.com/fallenshock/FlowEdit
