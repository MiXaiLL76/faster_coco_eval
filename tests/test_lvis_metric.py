#!/usr/bin/python3

import os
import unittest

import numpy as np
import pytest

from faster_coco_eval import COCO, COCOeval_faster
from faster_coco_eval.core import mask


@pytest.mark.parametrize(("negative_categories", "expected_ap"), [([], 1.0), ([1], 0.5)])
def test_lvis_segm_detections_on_image_without_annotations(negative_categories, expected_ap):
    polygon = [10, 10, 40, 10, 40, 40, 10, 40]
    coco_gt = COCO({
        "images": [
            {"id": 1, "height": 100, "width": 100},
            {"id": 2, "height": 100, "width": 100, "neg_category_ids": negative_categories},
        ],
        "categories": [{"id": 1, "name": "object", "frequency": "f"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "segmentation": [polygon],
                "bbox": [10, 10, 30, 30],
                "area": 900,
                "iscrowd": 0,
            }
        ],
    })
    rle = mask.frPyObjects([polygon], 100, 100)[0]
    coco_dt = coco_gt.loadRes([
        {"image_id": 1, "category_id": 1, "segmentation": rle, "score": 0.8},
        {"image_id": 2, "category_id": 1, "segmentation": rle.copy(), "score": 0.9},
    ])
    evaluator = COCOeval_faster(coco_gt, coco_dt, "segm", lvis_style=True)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    assert evaluator.stats_as_dict["AP_all"] == pytest.approx(expected_ap)


@pytest.mark.parametrize(
    ("limit", "other_dets", "cat_ids", "score", "expected_ap"),
    [
        (1, 1, [1, 2], 0.9, 0.5),
        (1, 1, [1], 0.9, 0.0),
        (1, 1, [1], 0.8, 1.0),
        (None, 299, [1], 0.9, 1.0),
        (None, 300, [1], 0.9, 0.0),
    ],
)
def test_lvis_max_dets_per_image(limit, other_dets, cat_ids, score, expected_ap):
    gt = COCO({
        "images": [{"id": 1, "height": 64, "width": 64}],
        "categories": [{"id": k, "name": str(k), "frequency": "f"} for k in (1, 2)],
        "annotations": [
            {"id": k, "image_id": 1, "category_id": k, "bbox": [20 * k, 0, 10, 10], "area": 100, "iscrowd": 0}
            for k in (1, 2)
        ],
    })
    detections = [{"image_id": 1, "category_id": 1, "bbox": [20, 0, 10, 10], "score": 0.8}]
    detections.extend(
        {"image_id": 1, "category_id": 2, "bbox": [40, 0, 10, 10], "score": score} for _ in range(other_dets)
    )
    dt = gt.loadRes(detections)
    evaluator = COCOeval_faster(gt, dt, "bbox", lvis_style=True)
    if limit is not None:
        evaluator.params.maxDets = [limit]
    evaluator.params.catIds = cat_ids
    evaluator.run()

    assert evaluator.stats_as_dict["AP_all"] == pytest.approx(expected_ap)


@pytest.mark.parametrize("limit", [1, 3])
def test_lvis_rejects_nan_before_filtering_detections(limit):
    gt = COCO({
        "images": [{"id": 1, "height": 64, "width": 64}],
        "categories": [{"id": 1, "name": "object", "frequency": "f"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [20, 0, 10, 10], "area": 100, "iscrowd": 0}],
    })
    detections = [
        {"image_id": 1, "category_id": 1, "bbox": [x, 0, 10, 10], "score": score}
        for x, score in [(0, 0.1), (0, float("nan")), (20, 0.9)]
    ]
    evaluator = COCOeval_faster(gt, gt.loadRes(detections), "bbox", lvis_style=True)
    evaluator.params.maxDets = [limit]

    with pytest.raises(ValueError, match="Detection scores must not be NaN"):
        evaluator.evaluate()


@pytest.mark.parametrize("limits", [[], [-1], [-1, 100]])
def test_lvis_rejects_invalid_detection_limits(limits):
    gt = COCO({"images": [], "categories": [], "annotations": []})
    evaluator = COCOeval_faster(gt, COCO(), "bbox", lvis_style=True)
    evaluator.params.maxDets = limits

    with pytest.raises(
        ValueError, match="LVIS maxDets must contain at least one value and all values must be non-negative"
    ):
        evaluator.evaluate()


@pytest.mark.parametrize("frequencies", ["f", "rcf", "ffr"])
def test_lvis_pooled_categories_have_no_frequency_summary(frequencies):
    category_ids = range(1, len(frequencies) + 1)
    boxes = {category_id: [30 * category_id, 10, 20, 20] for category_id in category_ids}
    coco_gt = COCO({
        "images": [{"id": 1, "height": 200, "width": 200}],
        "categories": [
            {"id": category_id, "name": str(category_id), "frequency": frequency}
            for category_id, frequency in zip(category_ids, frequencies)
        ],
        "annotations": [
            {"id": category_id, "image_id": 1, "category_id": category_id, "bbox": bbox, "area": 400, "iscrowd": 0}
            for category_id, bbox in boxes.items()
        ],
    })
    coco_dt = coco_gt.loadRes([
        {"image_id": 1, "category_id": category_id, "bbox": bbox, "score": 0.9} for category_id, bbox in boxes.items()
    ])
    evaluator = COCOeval_faster(coco_gt, coco_dt, "bbox", lvis_style=True, print_function=lambda *_: None)
    evaluator.params.useCats = 0
    evaluator.run()

    stats = evaluator.stats_as_dict
    assert stats["AP_all"] == pytest.approx(1.0)
    assert stats["AR_all"] == pytest.approx(1.0)
    assert [stats["APr"], stats["APc"], stats["APf"]] == [-1, -1, -1]


class TestBaseLvis(unittest.TestCase):
    """Test basic LVIS functionality."""

    prepared_coco_in_dict = None
    prepared_anns = None
    maxDiff = None

    def setUp(self):
        self.gt_file = os.path.join("lvis_dataset", "lvis_val_100.json")
        self.dt_file = os.path.join("lvis_dataset", "lvis_results_100.json")

        if not os.path.exists(self.gt_file):
            self.gt_file = os.path.join(os.path.dirname(__file__), self.gt_file)
            self.dt_file = os.path.join(os.path.dirname(__file__), self.dt_file)

        self.prepared_coco_in_dict = COCO.load_json(self.gt_file)
        self.prepared_anns = COCO.load_json(self.dt_file)

        self.prepared_anns_numpy = []
        for ann in self.prepared_anns:
            self.prepared_anns_numpy.append([ann["image_id"]] + ann["bbox"] + [ann["score"]] + [ann["category_id"]])

        self.prepared_anns_numpy = np.array(self.prepared_anns_numpy)

        # Regression pin, recorded 2026-07-22 against faster_coco_eval 1.7.2.
        # Cross-check with the official LVIS API using scripts/derive_lvis_golden.py.
        self.stats_as_dict_result = {
            "AP_all": 0.3676645003471999,
            "AP_50": 0.626197183778713,
            "AP_75": 0.3842680457694463,
            "AP_small": 0.30144006848393434,
            "AP_medium": 0.4383116520502349,
            "AP_large": 0.44698568700634994,
            "AR_all": 0.4298204126791178,
            "AR_second": 0.0,
            "AR_third": 0.0,
            "AR_small": 0.3451549077565635,
            "AR_medium": 0.48783590386221964,
            "AR_large": 0.5153266620657926,
            "AR_50": 0.7196670897103968,
            "AR_75": 0.44532527811852934,
            "APr": 0.0,
            "APc": 0.2743466491059044,
            "APf": 0.3875839974389359,
        }

    def test_lvis_eval(self):
        iouType = "bbox"
        cocoGt = COCO(self.prepared_coco_in_dict)
        cocoDt = cocoGt.loadRes(self.prepared_anns)

        cocoEval = COCOeval_faster(cocoGt, cocoDt, iouType, lvis_style=True)

        cocoEval.evaluate()
        cocoEval.accumulate()
        cocoEval.summarize()

        for key in self.stats_as_dict_result.keys():
            self.assertAlmostEqual(cocoEval.stats_as_dict[key], self.stats_as_dict_result[key], places=10, msg=key)

    def test_loadNumpyAnnotations(self):
        iouType = "bbox"
        cocoGt = COCO(self.prepared_coco_in_dict)
        cocoDt = cocoGt.loadRes(self.prepared_anns_numpy)

        cocoEval = COCOeval_faster(cocoGt, cocoDt, iouType, lvis_style=True)
        cocoEval.params.maxDets = [300]

        cocoEval.evaluate()
        cocoEval.accumulate()
        cocoEval.summarize()

        for key in self.stats_as_dict_result.keys():
            self.assertAlmostEqual(cocoEval.stats_as_dict[key], self.stats_as_dict_result[key], places=10, msg=key)

    def test_getAnnIds(self):
        cocoGt = COCO(self.gt_file)
        self.assertEqual(cocoGt.getAnnIds(), list(cocoGt.anns.keys()))

        category_id = 1
        self.assertEqual(
            cocoGt.getAnnIds(catIds=[category_id]),
            [key for key, val in cocoGt.anns.items() if int(val["category_id"]) == category_id],
        )

        image_id = 521509
        category_id = 191
        self.assertEqual(
            cocoGt.getAnnIds(catIds=[category_id], imgIds=[image_id]),
            [
                key
                for key, val in cocoGt.anns.items()
                if (int(val["category_id"]) == category_id) and (int(val["image_id"]) == image_id)
            ],
        )

        image_id = 521509
        areaRng = [0, 300]
        self.assertEqual(
            cocoGt.get_ann_ids(img_ids=[image_id], area_rng=areaRng, iscrowd=False),
            [
                key
                for key, val in cocoGt.anns.items()
                if (val["area"] > areaRng[0] and val["area"] < areaRng[1]) and (int(val["image_id"]) == image_id)
            ],
        )

    def test_getCatIds(self):
        cocoGt = COCO(self.gt_file)
        self.assertEqual(cocoGt.getCatIds(), list(cocoGt.cats.keys()))

        category_name = "acorn"
        self.assertEqual(
            cocoGt.get_cat_ids(cat_names=[category_name]),
            [key for key, val in cocoGt.cats.items() if val["name"] == category_name],
        )

        category_id = 191
        self.assertEqual(
            cocoGt.get_cat_ids(cat_ids=[category_id]),
            [key for key, val in cocoGt.cats.items() if val["id"] == category_id],
        )

    def test_getImgIds(self):
        cocoGt = COCO(self.gt_file)
        self.assertEqual(cocoGt.getImgIds(), list(cocoGt.imgs.keys()))

        category_id = 191

        self.assertEqual(
            cocoGt.get_img_ids(cat_ids=[category_id]),
            list(set([val["image_id"] for _, val in cocoGt.anns.items() if int(val["category_id"]) == category_id])),
        )

        self.assertEqual(
            cocoGt.get_img_ids(cat_ids=[category_id], img_ids=[121744]),
            [121744],
        )

    def test_load_all(self):
        cocoGt = COCO(self.gt_file)

        with self.assertRaises(TypeError):
            self.assertEqual(cocoGt.load_anns(), list(cocoGt.imgs.keys()))

        with self.assertRaises(TypeError):
            self.assertEqual(cocoGt.load_imgs(), list(cocoGt.imgs.keys()))

        with self.assertRaises(TypeError):
            self.assertEqual(cocoGt.load_cats(), list(cocoGt.cats.keys()))

        image_id = 521509
        self.assertEqual(cocoGt.load_imgs(ids=image_id), [cocoGt.imgs[521509]])

        self.assertEqual(cocoGt.load_imgs(ids=[image_id]), [cocoGt.imgs[521509]])

        category_id = 191
        self.assertEqual(cocoGt.load_cats(ids=category_id), [cocoGt.cats[category_id]])
        self.assertEqual(cocoGt.load_cats(ids=[category_id]), [cocoGt.cats[category_id]])

        ann_id = 1
        self.assertEqual(cocoGt.load_anns(ids=ann_id), [cocoGt.anns[ann_id]])


if __name__ == "__main__":
    unittest.main()
