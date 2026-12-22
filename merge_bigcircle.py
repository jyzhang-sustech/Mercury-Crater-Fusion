"""Merge two Mercury crater catalogs, giving one catalog priority.

Set the paths and priority order below before running the script. Both layers
should contain valid polygons of positive area in the same projected CRS,
with positive D_Merc values in matching units. No reprojection is performed.

Keep every high-priority record and append unmatched low-priority records.
Only cross-catalog pairs are checked. The output is a UTF-8 tab-separated
table of attributes and centroid coordinates.
"""

import geopandas as gpd
import pandas as pd
import numpy as np

# Assign the catalog whose records must always survive to this path.
shp_high_priority = r"F:\mercury_data\04merge_by_score\area_0914\area_shp\area1\area1_bdr_proj.shp"
shp_low_priority = r"F:\mercury_data\04merge_by_score\area_0914\area_shp\area1\area1.shp"
output_txt = r"F:\mercury_data\04merge_by_score\area_0914\area_shp\area1\merged_area1bdr.txt"

diameter_field = "D_Merc"
# A duplicate must satisfy both limits. Equality counts for each.
overlap_ratio_threshold = 0.80
diameter_diff_threshold = 0.45

gdf_high = gpd.read_file(shp_high_priority)
gdf_low = gpd.read_file(shp_low_priority)

# Only the low-priority field is validated. A missing high-priority
# diameter field causes all candidate pairs to be skipped.
if diameter_field not in gdf_low.columns:
    raise ValueError(f"字段 {diameter_field} 在低优先级 shp 中不存在，请检查字段名")

# One qualifying match is enough to discard a low-priority record.
to_keep = []
for idx, row in gdf_low.iterrows():
    circle = row.geometry
    d_low = row[diameter_field]
    keep = True

    for _, hrow in gdf_high.iterrows():
        circle_h = hrow.geometry
        d_high = hrow.get(diameter_field, None)

        if d_high is None:
            continue

        if not circle.intersects(circle_h):
            continue

        # Normalize by the larger diameter so the comparison is symmetric.
        rel_diff = abs(d_low - d_high) / max(d_low, d_high)
        if rel_diff > diameter_diff_threshold:
            continue

        # Use the smaller polygon area as the denominator. Full containment
        # gives an overlap of 1 even when the two areas differ.
        inter_area = circle.intersection(circle_h).area
        min_area = min(circle.area, circle_h.area)
        overlap_ratio = inter_area / min_area

        if overlap_ratio >= overlap_ratio_threshold:
            keep = False
            break

    if keep:
        to_keep.append(idx)

gdf_low_kept = gdf_low.loc[to_keep]

# Use the low-priority schema. Drop high-only fields and fill missing
# attributes with NaN when mapping high-priority records.
target_columns = list(gdf_low.columns)

gdf_high_mapped = gpd.GeoDataFrame(columns=target_columns, crs=gdf_high.crs)
for col in target_columns:
    if col in gdf_high.columns:
        gdf_high_mapped[col] = gdf_high[col]
    elif col == "geometry":
        gdf_high_mapped[col] = gdf_high.geometry
    else:
        gdf_high_mapped[col] = np.nan

gdf_merged = gpd.GeoDataFrame(
    pd.concat([gdf_high_mapped, gdf_low_kept], ignore_index=True),
    crs=gdf_low.crs
)

df_out = pd.DataFrame(gdf_merged.drop(columns="geometry"))

# Replace any existing center coordinates with polygon centroids.
df_out["X_Merc"] = gdf_merged.geometry.centroid.x
df_out["Y_Merc"] = gdf_merged.geometry.centroid.y

# Write center coordinates and diameter first, followed by other attributes.
cols = ["X_Merc", "Y_Merc", diameter_field] + [c for c in df_out.columns if c not in ["X_Merc", "Y_Merc", diameter_field]]
df_out = df_out[cols]

df_out.to_csv(output_txt, sep="\t", index=False, encoding="utf-8")

print("✅ TXT 输出完成:", output_txt)
print(f"输出共 {len(df_out)} 个圆")
print("输出字段:", list(df_out.columns))
