# Inversion-free text based editing techniques

This repository attempts to perform metrics replication of the recent inversionsion-free text based image editing methods, FlowAlign and FlowEdit. Additionally, I have performed an interesting "hijack" of the official codes to propose a **custom** editing technique, built atop FlowAlign.

**This repository uses only Stable Diffusion 3 as the baseline rectified-flow model**

## To run FlowEdit-

*credit: https://github.com/fallenshock/FlowEdit*

- After building the environment, navigate to `/FlowEdit`. 
- You can view the Authors' dataset under `/benchmarking`, if you'd like.

(**Please ensure you have all the depndencies installed. If you still encounter dependency issues despite installing the requirements.txt, please install the missing dependencies..**)

You have 2 options here. 

- You can run FlowEdit, by running `process_dataset.py`. Please note that the results will be saved to `results/` folder by default. Then to get the metrics, run `get_metrics.py` and **ENSURE** that the folder you're getting the metrics is set to the `/results` folder (check `get_metrics.py` for this).

- Alternatively, you can also run FlowAlign, benchmarked on the dataset used by FlowEdit (FlowAlign uses the PIEBench dataset by default). Run `process_dataset_flowalign.py` and ensure that the output folder name is changed accordingly. Then, run `get_metrics.py` with the new folder name (check inside `get_metrics.py` for this).   


## To run FlowAlign

*credit: https://github.com/FlowAlign/FlowAlign*



