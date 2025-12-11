import pandas as pd

def calculate_metrics(csv_path):
    df = pd.read_csv(csv_path)
    print(f"loaded {csv_path}")

    metric_cols = [col for col in df.columns if '|' in col]

    # find average
    results = {}
    for col in metric_cols:
        name = col.split('|')[-1]
        results[name] = df[col].mean()

    print("PIE-Bench report:")

    # metrics below
    print(f"Structure Distance: {results.get('structure_distance', 0):.4f}  (Lower is better)")
    print(f"Background PSNR: {results.get('psnr_unedit_part', 0):.4f}  (Higher is better)")
    print(f"Background LPIPS: {results.get('lpips_unedit_part', 0):.4f}  (Lower is better)")
    print(f"Background MSE: {results.get('mse_unedit_part', 0):.5f}  (Lower is better)")
    print(f"Background SSIM: {results.get('ssim_unedit_part', 0):.4f}  (Higher is better)")
    
    print(f"CLIP Entire: {results.get('clip_similarity_target_image', 0):.4f}")
    print(f"CLIP Edited: {results.get('clip_similarity_target_image_edit_part', 0):.4f}") #this is for the mask
    

if __name__ == "__main__":
    calculate_metrics("flowalign_custom_metrics_sensitivity_11.csv")