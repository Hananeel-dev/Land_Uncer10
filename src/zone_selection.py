import torch
import pandas as pd
import numpy as np
from skimage.measure import label
from skimage.measure import regionprops_table
from scipy.ndimage import distance_transform_edt

def select_landing_zone(r_final_np, threshold=0.5, min_area=500):
    binary_mask = r_final_np < threshold
    connected_regions = label(binary_mask, connectivity=2)
    info = regionprops_table(connected_regions, properties=("label", "area"))
    df = pd.DataFrame(info)
    df = df[df["area"] >= min_area]
    if df.empty:
        return None

    mean_risk = []
    for row in df.itertuples():
        b_mask = connected_regions == row.label
        mean_risk.append(r_final_np[b_mask].mean())
    df["mean_risk"] = mean_risk
    best_label = int(df.loc[df["mean_risk"].idxmin(), "label"])

    # --- FIX 3: pick the deepest interior point of the region, not the centroid ---
    # (centroid can fall OUTSIDE an L/C-shaped region → guaranteed false-safe)
    b_mask = connected_regions == best_label
    dist = distance_transform_edt(b_mask)
    r, c = np.unravel_index(np.argmax(dist), dist.shape)
    return (float(r), float(c))
    