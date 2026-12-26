"""Evaluate Mercury crater detections against reference catalogs by area.

Only raster metadata and shapefile attributes are used. Supply one --area
argument per prediction/reference pair. Run with --help for usage.
"""

import argparse
import csv
import os
from pathlib import Path

import shapefile
from osgeo import gdal


def calculate_iou(box1, box2):
    """Return the IoU of two [xmin, ymin, xmax, ymax] boxes in pixel coordinates."""
    x1, y1, x2, y2 = box1
    x1_gt, y1_gt, x2_gt, y2_gt = box2

    xi1 = max(x1, x1_gt)
    yi1 = max(y1, y1_gt)
    xi2 = min(x2, x2_gt)
    yi2 = min(y2, y2_gt)

    inter_width = max(0, xi2 - xi1)
    inter_height = max(0, yi2 - yi1)
    intersection = inter_width * inter_height

    area1 = max(0, x2 - x1) * max(0, y2 - y1)
    area2 = max(0, x2_gt - x1_gt) * max(0, y2_gt - y1_gt)

    union = area1 + area2 - intersection

    if union <= 0:
        return 0

    return intersection / union


def geo_to_pixel(geo_transform, x, y):
    """Convert projected coordinates to pixel indices by truncating toward zero."""
    px = int((x - geo_transform[0]) / geo_transform[1])
    py = int((y - geo_transform[3]) / geo_transform[5])
    return px, py


def record_get(record, field_name):
    """Read a required attribute from a PyShp record."""
    try:
        return record[field_name]
    except (KeyError, IndexError, AttributeError, ValueError, TypeError):
        raise KeyError(f"Missing required field: {field_name}")


def shp_to_boxes(shapefile_path, geo_transform, image_width, image_height, is_prediction=False):
    """Build raster-clipped boxes from projected center and diameter attributes."""
    if not os.path.exists(shapefile_path):
        raise FileNotFoundError(f"Shapefile not found: {shapefile_path}")

    pixel_size_x = abs(geo_transform[1])
    pixel_size_y = abs(geo_transform[5])

    boxes = []

    with shapefile.Reader(shapefile_path) as shp:
        for sr in shp.shapeRecords():
            record = sr.record

            x_merc = float(record_get(record, "X_Merc"))
            y_merc = float(record_get(record, "Y_Merc"))
            d_merc = float(record_get(record, "D_Merc"))

            # Predictions without a usable confidence value receive a score of 1.0.
            if is_prediction:
                try:
                    score = float(record["score_norm"])
                except (KeyError, IndexError, AttributeError, ValueError, TypeError):
                    score = 1.0
            else:
                score = 0.0

            px, py = geo_to_pixel(geo_transform, x_merc, y_merc)

            # Scale each axis independently to accommodate non-square pixels.
            half_d_x = (d_merc / 2.0) / pixel_size_x
            half_d_y = (d_merc / 2.0) / pixel_size_y

            xmin = max(px - half_d_x, 0)
            ymin = max(py - half_d_y, 0)
            xmax = min(px + half_d_x, image_width - 1)
            ymax = min(py + half_d_y, image_height - 1)

            boxes.append({
                "bbox": [xmin, ymin, xmax, ymax],
                "center": [x_merc, y_merc],
                "diameter_merc": d_merc,
                "score": score
            })

    return boxes


def calculate_tp_fp_fn(gt_boxes, pred_boxes, iou_threshold=0.5):
    """Return TP, FP, FN, precision, recall and F1 for one validation area."""
    # Stable sorting preserves the input order for equal confidence scores.
    pred_boxes = sorted(pred_boxes, key=lambda x: x["score"], reverse=True)

    matched_gt = set()
    tp_boxes = []
    fp_boxes = []
    fn_boxes = []

    for pred_box in pred_boxes:
        matched = False

        # Accept the first eligible unmatched reference in file order.
        for i, gt_box in enumerate(gt_boxes):
            if i in matched_gt:
                continue

            iou = calculate_iou(pred_box["bbox"], gt_box["bbox"])

            if iou >= iou_threshold:
                tp_boxes.append(pred_box)
                matched_gt.add(i)
                matched = True
                break

        if not matched:
            fp_boxes.append(pred_box)

    for i, gt_box in enumerate(gt_boxes):
        if i not in matched_gt:
            fn_boxes.append(gt_box)

    tp = len(tp_boxes)
    fp = len(fp_boxes)
    fn = len(fn_boxes)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    return tp, fp, fn, precision, recall, f1_score


def evaluate_all_areas(tif_path, area_configs, iou_threshold=0.5):
    """Evaluate each pair of shapefiles and express the three metrics as percentages."""
    dataset = gdal.Open(tif_path)

    if dataset is None:
        raise RuntimeError(f"Cannot open raster: {tif_path}")

    geo_transform = dataset.GetGeoTransform(can_return_null=True)
    image_width = dataset.RasterXSize
    image_height = dataset.RasterYSize

    dataset = None
    if (not geo_transform or geo_transform[2] or geo_transform[4]
            or not geo_transform[1] or not geo_transform[5]):
        raise ValueError("Use an unrotated raster with nonzero pixel dimensions.")

    results = []

    for cfg in area_configs:
        area_id = cfg["area_id"]
        pred_shp = cfg["pred_shp"]
        gt_shp = cfg["gt_shp"]

        print("=" * 60)
        print(f"Evaluating Area {area_id}")
        print(f"GT   : {gt_shp}")
        print(f"Pred : {pred_shp}")

        gt_boxes = shp_to_boxes(
            gt_shp,
            geo_transform,
            image_width,
            image_height,
            is_prediction=False
        )

        pred_boxes = shp_to_boxes(
            pred_shp,
            geo_transform,
            image_width,
            image_height,
            is_prediction=True
        )

        tp, fp, fn, precision, recall, f1_score = calculate_tp_fp_fn(
            gt_boxes,
            pred_boxes,
            iou_threshold=iou_threshold
        )

        gt_count = len(gt_boxes)
        pred_count = len(pred_boxes)

        print(f"GT count   : {gt_count}")
        print(f"Pred count : {pred_count}")
        print(f"TP={tp}, FP={fp}, FN={fn}")
        print(f"Precision={precision * 100:.2f}%")
        print(f"Recall   ={recall * 100:.2f}%")
        print(f"F1-score ={f1_score * 100:.2f}%")

        results.append({
            "area_id": area_id,
            "gt_count": gt_count,
            "pred_count": pred_count,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Precision": precision * 100,
            "Recall": recall * 100,
            "F1_score": f1_score * 100
        })

    return results


def save_results_csv(results, output_csv):
    """Write one row per area using UTF-8 with a byte order mark."""
    fieldnames = [
        "area_id",
        "gt_count",
        "pred_count",
        "TP",
        "FP",
        "FN",
        "Precision",
        "Recall",
        "F1_score"
    ]

    with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in results:
            writer.writerow(row)

    print(f"\nSummary CSV saved to: {output_csv}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raster", required=True, help="Projected reference GeoTIFF")
    parser.add_argument(
        "--area", action="append", nargs=3, required=True,
        metavar=("ID", "PRED_SHP", "GT_SHP"),
        help="Area ID, predictions and reference shapefile. Repeat for each area.",
    )
    parser.add_argument("--iou", type=float, default=0.5,
                        help="Minimum bounding-box IoU (default: 0.5)")
    parser.add_argument("--output", type=Path, default=Path("validation_metrics_from_shp.csv"),
                        help="Output CSV (existing file will be overwritten)")
    args = parser.parse_args()
    if not 0 < args.iou <= 1:
        parser.error("--iou must be greater than 0 and at most 1.")
    if len({row[0] for row in args.area}) != len(args.area):
        parser.error("Each area must have a unique ID.")
    areas = [
        {"area_id": label, "pred_shp": pred, "gt_shp": gt}
        for label, pred, gt in args.area
    ]
    gdal.UseExceptions()
    results = evaluate_all_areas(args.raster, areas, args.iou)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_results_csv(results, args.output)


if __name__ == "__main__":
    main()
