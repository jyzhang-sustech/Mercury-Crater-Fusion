"""Fuse Mercury crater detections from BDR, HIE and HIW by image row.

Set the input directories, output directory and projection file in main().
All sources must use the same projected coordinates and linear units for
X_Merc, Y_Merc and D_Merc. Diameters must be positive. The projection file
only labels the output. No coordinate transformation is performed.

Run in a clean working directory. Each row uses temporary directories named
temp_<suffix>_type_<index>, which are removed with their contents after use.
"""

import os
import shapefile
import numpy as np
import torch
import shutil
from tqdm import tqdm
import glob


def read_shapefiles(shapefile_paths):
    """Read detections from three source directories in input order.

    Return a pooled list for suppression and a dictionary of original
    detections for voting. Each record is ((x, y), diameter, score, source_id).
    The coordinates come from the attribute table, independent of geometry."""
    all_circles = []
    per_type_circles = {0: [], 1: [], 2: []}
    for type_index, shapefile_path in enumerate(shapefile_paths):
        if not os.path.exists(shapefile_path):
            print(f"警告: 路径不存在 {shapefile_path}")
            continue
        try:
            shapefile_list = [os.path.join(shapefile_path, shp)
                             for shp in os.listdir(shapefile_path)
                             if shp.endswith('.shp')]
        except OSError as e:
            print(f"错误: 无法访问目录 {shapefile_path}: {e}")
            continue
        for shp_file in shapefile_list:
            try:
                with shapefile.Reader(shp_file) as shp_reader:
                    fields = [field[0] for field in shp_reader.fields[1:]]
                    required_fields = ['X_Merc', 'Y_Merc', 'D_Merc', 'Score']
                    missing_fields = [f for f in required_fields if f not in fields]
                    if missing_fields:
                        print(f"警告: 文件 {shp_file} 缺少字段: {missing_fields}")
                        continue
                    for record in shp_reader.shapeRecords():
                        attributes = dict(zip(fields, record.record))
                        try:
                            x_m = float(attributes['X_Merc'])
                            y_m = float(attributes['Y_Merc'])
                            d_m = float(attributes['D_Merc'])
                            score = float(attributes['Score'])
                            type_val = type_index
                            circle = ((x_m, y_m), d_m, score, type_val)
                            all_circles.append(circle)
                            per_type_circles[type_val].append(circle)
                        except (KeyError, ValueError) as e:
                            print(f"警告: 文件 {shp_file} 中记录数据格式错误: {e}")
                            continue
            except Exception as e:
                print(f"错误: 读取文件 {shp_file} 失败: {e}")
                continue
    return all_circles, per_type_circles


def circles_to_tensor(circles):
    """Return aligned tensors for boxes, scores, diameters, centers and source IDs.

    The legacy boxes span x +/- D and y +/- D. Only their count is used.
    The output polygons use the physical radius D / 2."""
    if not circles:
        return (torch.empty(0, 4, dtype=torch.float32),
                torch.empty(0, dtype=torch.float32),
                torch.empty(0),
                torch.empty(0, 2),
                torch.empty(0))
    boxes, scores, dia, centers, types = [], [], [], [], []
    for (x, y), d, score, type_val in circles:
        x_min = x - d
        x_max = x + d
        y_min = y - d
        y_max = y + d
        boxes.append([x_min, y_min, x_max, y_max])
        scores.append(score)
        dia.append(d)
        centers.append([x, y])
        types.append(type_val)
    return (torch.tensor(boxes, dtype=torch.float32),
            torch.tensor(scores, dtype=torch.float32),
            torch.tensor(dia),
            torch.tensor(centers),
            torch.tensor(types))


def custom_circle_nms(centers, dia, scores, distance_thresh=0.75, ratio_thresh=0.33):
    """Return indices of retained circles in descending input score order.

    For each winner, suppress a remaining detection only if both tests pass:
        center distance < distance_thresh * min(D1, D2)
        min(D1, D2) / max(D1, D2) > ratio_thresh
    Equality at either threshold keeps the candidate in contention."""
    if centers.size(0) == 0:
        return torch.empty(0, dtype=torch.long)
    keep = []
    idxs = scores.argsort(descending=True)
    while idxs.numel() > 0:
        current = idxs[0].item()
        keep.append(current)
        if idxs.numel() == 1:
            break
        current_center = centers[current]
        current_dia = dia[current]
        rest_centers = centers[idxs[1:]]
        rest_dia = dia[idxs[1:]]
        center_dist = torch.norm(rest_centers - current_center, dim=1)
        d1 = current_dia.expand_as(rest_dia)
        d2 = rest_dia
        dia_ratio = torch.min(d1, d2) / torch.max(d1, d2)
        min_dia = torch.min(d1, d2)
        too_close = center_dist < (min_dia * distance_thresh)
        too_similar = dia_ratio > ratio_thresh
        to_remove = too_close & too_similar
        idxs = idxs[1:][~to_remove]
    return torch.tensor(keep, dtype=torch.long)


def calculate_matched_scores(center, dia, source_centers, source_dia, source_scores,
                              distance_thresh=0.75, ratio_thresh=0.33):
    """Return the highest matching score per source, or zero for a missing match.

    Apply the same strict tests as NMS to the original detections, including
    suppressed candidates. Each source contributes at most one vote."""
    matched_scores = []
    for centers_t, dia_t, scores_t in zip(source_centers, source_dia, source_scores):
        if centers_t.size(0) == 0:
            matched_scores.append(0.0)
            continue
        center_dist = torch.norm(centers_t - center.unsqueeze(0), dim=1)
        d1 = dia.expand_as(dia_t)
        d2 = dia_t
        dia_ratio = torch.min(d1, d2) / torch.max(d1, d2)
        min_dia = torch.min(d1, d2)
        too_close = center_dist < (min_dia * distance_thresh)
        too_similar = dia_ratio > ratio_thresh
        matched = too_close & too_similar
        if matched.any():
            idx = torch.argmax(scores_t[matched])
            matched_scores.append(scores_t[matched][idx].item())
        else:
            matched_scores.append(0.0)
    return matched_scores


def save_shapefile_after_nms(boxes, scores, centers, dia, iou_threshold,
                              output_shapefile_path, prj_path, per_type_circles):
    """Write the winning circles and their fused and per-source scores.

    The winner supplies the center and diameter. Voting affects only the
    reported score. The legacy iou_threshold argument is unused."""
    if boxes.size(0) == 0:
        print("警告: 没有数据需要保存")
        return
    try:
        keep = custom_circle_nms(centers, dia, scores,
                                 distance_thresh=0.75,
                                 ratio_thresh=0.33)
    except Exception as e:
        print(f"错误: 执行自定义NMS失败: {e}")
        return

    source_centers, source_dia, source_scores = [], [], []
    for type_idx in [0, 1, 2]:
        _, s, d, c, _ = circles_to_tensor(per_type_circles[type_idx])
        source_centers.append(c)
        source_dia.append(d)
        source_scores.append(s)

    output_dir = os.path.dirname(output_shapefile_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    prj_wkt = None
    if os.path.exists(prj_path):
        try:
            with open(prj_path, 'r') as prj_file:
                prj_wkt = prj_file.read()
        except Exception as e:
            print(f"警告: 读取投影文件失败 {prj_path}: {e}")
    else:
        print(f"警告: 投影文件不存在 {prj_path}")

    try:
        with shapefile.Writer(output_shapefile_path) as shp:
            shp.field('X_Merc', 'N', decimal=10)
            shp.field('Y_Merc', 'N', decimal=10)
            shp.field('D_Merc', 'N', decimal=10)
            shp.field('score', 'N', decimal=10)
            shp.field('score_1', 'N', decimal=10)
            shp.field('score_2', 'N', decimal=10)
            shp.field('score_3', 'N', decimal=10)

            for idx in tqdm(keep, desc="Saving shapefile", ncols=100):
                x, y = centers[idx]
                d = dia[idx].item()
                center = centers[idx]
                d_tensor = dia[idx]
                matched_scores = calculate_matched_scores(center, d_tensor,
                                                          source_centers, source_dia, source_scores,
                                                          distance_thresh=0.75,
                                                          ratio_thresh=0.33)
                # Only scores strictly above 0.5 vote. The fused score can exceed 1.
                vote_count = sum(1 for s in matched_scores if s > 0.5)
                max_score = max(matched_scores) if matched_scores else 0.0
                score_fusion = max_score + 0.1 * vote_count
                radius = d / 2
                # Sample the circumference every 10 degrees, including 360 degrees.
                polygon = []
                for angle in range(0, 370, 10):
                    coor_x = x + np.cos(np.deg2rad(angle)) * radius
                    coor_y = y + np.sin(np.deg2rad(angle)) * radius
                    polygon.append([coor_x, coor_y])
                shp.poly([polygon])
                shp.record(x, y, d, score_fusion, *matched_scores)
    except Exception as e:
        print(f"错误: 保存shapefile失败: {e}")
        return

    if prj_wkt:
        try:
            output_prj_path = f'{os.path.splitext(output_shapefile_path)[0]}.prj'
            with open(output_prj_path, 'w') as prj_file:
                prj_file.write(prj_wkt)
        except Exception as e:
            print(f"警告: 写入投影文件失败 {output_prj_path}: {e}")


def get_files_by_suffix(base_paths, suffix):
    """Collect paths ending in _<suffix>.shp across all source directories."""
    files = []
    for base_path in base_paths:
        pattern = os.path.join(base_path, f"*_{suffix}.shp")
        matched_files = glob.glob(pattern)
        files.extend(matched_files)
    return files


def process_suffix_group(base_paths, suffix, output_base_path, prj_path):
    """Fuse one row across all sources and write matched_<suffix>.shp."""
    print(f"处理后缀为 {suffix} 的文件...")

    # Stage each source separately to preserve its identity during voting.
    temp_dirs = []
    for i, base_path in enumerate(base_paths):
        temp_dir = f"temp_{suffix}_type_{i}"
        os.makedirs(temp_dir, exist_ok=True)
        temp_dirs.append(temp_dir)

        pattern = os.path.join(base_path, f"*_{suffix}.shp")
        matched_files = glob.glob(pattern)

        for shp_file in matched_files:
            try:
                shutil.copy(shp_file, temp_dir)
                # Keep the index, attribute table and projection alongside the geometry.
                base_name = os.path.splitext(shp_file)[0]
                for ext in ['.shx', '.dbf', '.prj']:
                    related_file = base_name + ext
                    if os.path.exists(related_file):
                        shutil.copy(related_file, temp_dir)
            except Exception as e:
                print(f"警告: 复制文件 {shp_file} 失败: {e}")

    shapefile_paths = temp_dirs
    output_shapefile_path = os.path.join(output_base_path, f"matched_{suffix}.shp")

    print("开始读取shapefile数据...")
    all_circles, per_type_circles = read_shapefiles(shapefile_paths)
    print(f"总共读取到 {len(all_circles)} 个圆形数据")
    for type_idx in [0, 1, 2]:
        print(f"  类型 {type_idx}: {len(per_type_circles[type_idx])} 个")

    if len(all_circles) == 0:
        print(f"错误: 没有读取到 {suffix} 组的数据，程序跳过")
        for temp_dir in temp_dirs:
            shutil.rmtree(temp_dir, ignore_errors=True)
        return

    print("转换数据为张量...")
    boxes, scores, dia, centers, types = circles_to_tensor(all_circles)

    print("执行NMS并保存结果...")
    save_shapefile_after_nms(boxes, scores, centers, dia, 0.6,
                             output_shapefile_path, prj_path, per_type_circles)
    print(f"处理完成，{suffix} 组结果保存至: {output_shapefile_path}")

    for temp_dir in temp_dirs:
        shutil.rmtree(temp_dir, ignore_errors=True)


def main():
    """Process rows independently. Duplicates across row boundaries can remain."""
    # Directory order determines score_1 (BDR), score_2 (HIE) and score_3 (HIW).
    base_paths = [
        r"F:\mercury_data\03Mercury_Crater_res\res_8row\bdr",
        r"F:\mercury_data\03Mercury_Crater_res\res_8row\hie",
        r"F:\mercury_data\03Mercury_Crater_res\res_8row\hiw"
    ]

    output_base_path = r"F:\mercury_data\04merge_by_score\matched_0818"
    prj_path = r"F:\mercury_data\03Mercury_Crater_res\BDR_res\bdr1_1.prj"

    os.makedirs(output_base_path, exist_ok=True)

    suffixes = ['row1', 'row2', 'row3','row4','row5','row6','row7','row8']

    for suffix in suffixes:
        process_suffix_group(base_paths, suffix, output_base_path, prj_path)

if __name__ == "__main__":
    main()
