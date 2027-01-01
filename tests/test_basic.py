#!/usr/bin/python3
import math
import os
import unittest

import numpy as np
import pytest

import faster_coco_eval
import faster_coco_eval.core.mask as mask_util
from faster_coco_eval import COCO, COCOeval_faster
from faster_coco_eval.core.cocoeval import Params
from faster_coco_eval.core.faster_eval_api import COCOeval
from faster_coco_eval.extra import PreviewResults


class TestBaseCoco(unittest.TestCase):
    """Test basic COCO functionality."""

    maxDiff = None

    def setUp(self):
        self.root_folder = "dataset"

        self.gt_file = os.path.join(self.root_folder, "gt_dataset.json")
        self.dt_file = os.path.join(self.root_folder, "dt_dataset.json")
        self.gt_ignore_test_file = os.path.join(self.root_folder, "gt_ignore_test.json")
        self.dt_ignore_test_file = os.path.join(self.root_folder, "dt_ignore_test.json")

        if not os.path.exists(self.gt_file):
            self.root_folder = os.path.join(os.path.dirname(__file__), "dataset")

            self.gt_file = os.path.join(self.root_folder, "gt_dataset.json")
            self.dt_file = os.path.join(self.root_folder, "dt_dataset.json")
            self.gt_ignore_test_file = os.path.join(self.root_folder, "gt_ignore_test.json")
            self.dt_ignore_test_file = os.path.join(self.root_folder, "dt_ignore_test.json")

        prepared_anns = COCO.load_json(self.dt_file)

        cocoGt = COCO(self.gt_file)
        self.prepared_anns_droped_bbox = [
            {
                "image_id": ann["image_id"],
                "category_id": ann["category_id"],
                "iscrowd": ann["iscrowd"],
                "id": ann["id"],
                "score": ann["score"],
                "segmentation": mask_util.merge(
                    mask_util.frPyObjects(
                        ann["segmentation"],
                        cocoGt.imgs[ann["image_id"]]["height"],
                        cocoGt.imgs[ann["image_id"]]["width"],
                    )
                ),
            }
            for ann in prepared_anns
        ]

    def test_params(self):
        kp_params = Params(iouType="keypoints", kpt_sigmas=[1, 2, 3])
        kp_params.iouThrs = [0.5, 0.6, 0.7]
        kp_params.recThrs = [0.8, 0.9, 1.0]
        kp_params.areaRng = [[0, 100**2], [100**2, 200**2]]
        kp_params.imgIds = [1, 2, 3]
        self.assertEqual(kp_params.kpt_oks_sigmas.tolist(), [1, 2, 3])
        self.assertEqual(kp_params.iou_type, "keypoints")
        self.assertEqual(kp_params.iou_thrs, [0.5, 0.6, 0.7])
        self.assertEqual(kp_params.rec_thrs, [0.8, 0.9, 1.0])
        self.assertEqual(kp_params.max_dets, [20])
        self.assertEqual(kp_params.use_cats, 1)
        self.assertEqual(kp_params.area_rng, [[0, 100**2], [100**2, 200**2]])
        self.assertEqual(kp_params.img_ids, [1, 2, 3])
        self.assertEqual(kp_params.area_rng_lbl, ["all", "medium", "large"])

        kp_params.useSegm = 1
        self.assertEqual(kp_params.iou_type, "segm")

    def test_bad_coco_set(self):
        with self.assertRaises(TypeError):
            COCO(1)

    def test_bad_iou_type(self):
        with self.assertRaises(TypeError):
            ignore_prepared_anns = COCO.load_json(self.gt_ignore_test_file)
            cocoGt = COCO(ignore_prepared_anns)
            cocoDt = cocoGt.loadRes(self.dt_ignore_test_file)
            COCOeval_faster(cocoGt, cocoDt, "iouType")

    def test_ignore_coco_eval(self):
        """Keep the ignore-case regression metrics within numeric tolerance."""
        # Regression pin, recorded 2026-07-22 against faster_coco_eval 1.7.2.
        stats_as_dict = {
            "AP_all": 0.7099009900990099,
            "AP_50": 1.0,
            "AP_75": 0.8415841584158416,
            "AP_small": -1.0,
            "AP_medium": 0.7099009900990099,
            "AP_large": -1.0,
            "AR_all": 0.0,
            "AR_second": 0.45384615384615384,
            "AR_third": 0.7153846153846154,
            "AR_small": -1.0,
            "AR_medium": 0.7153846153846154,
            "AR_large": -1.0,
            "AR_50": 1.0,
            "AR_75": 0.8461538461538461,
        }

        iouType = "bbox"

        ignore_prepared_anns = COCO.load_json(self.gt_ignore_test_file)
        cocoGt = COCO(ignore_prepared_anns, use_deepcopy=True)

        self.assertNotEqual(id(ignore_prepared_anns), id(cocoGt.dataset))

        cocoDt = cocoGt.loadRes(self.dt_ignore_test_file, min_score=0.1)

        cocoEval = COCOeval_faster(cocoGt, cocoDt, iouType, separate_eval=True)

        cocoEval.run()

        for imgId, catId in cocoEval.ious:
            actual_ious = np.asarray(cocoEval.ious[(imgId, catId)])
            expected_ious = np.load(os.path.join(self.root_folder, f"{imgId}_{catId}.npy"))
            self.assertEqual(actual_ious.shape, expected_ious.shape)
            # Native builds can differ by a few ULPs.
            np.testing.assert_allclose(actual_ious, expected_ious, rtol=0, atol=1e-15)

        for key in stats_as_dict:
            self.assertAlmostEqual(cocoEval.stats_as_dict[key], stats_as_dict[key], places=10, msg=key)

    def test_coco_eval(self):
        """Keep the standard evaluation regression metrics within numeric
        tolerance."""
        # Regression pin, recorded 2026-07-22 against faster_coco_eval 1.7.2.
        stats_as_dict = {
            "AP_all": 0.6947194719471946,
            "AP_50": 0.6947194719471946,
            "AP_75": 0.6947194719471946,
            "AP_small": -1.0,
            "AP_medium": 0.7367986798679867,
            "AP_large": 0.0,
            "AR_all": 0.6666666666666666,
            "AR_second": 0.75,
            "AR_third": 0.75,
            "AR_small": -1.0,
            "AR_medium": 0.7916666666666666,
            "AR_large": 0.0,
            "AR_50": 0.75,
            "AR_75": 0.75,
            "mIoU": 1.0,
            # Integrate each valid precision curve at maxDets=100 over the recall grid.
            "mAUC_50": 0.6344444444444444,
        }

        cocoGt = COCO(self.gt_file)

        cocoDt = cocoGt.loadRes(self.prepared_anns_droped_bbox)

        # iouType="segm" as default!
        cocoEval = COCOeval(cocoGt, cocoDt, extra_calc=True)
        self.assertEqual(cocoEval.params.useSegm, 1)

        cocoEval.evaluate()
        cocoEval.accumulate()
        cocoEval.summarize()

        self.assertEqual(cocoEval.matched, True)
        for key, expected_value in stats_as_dict.items():
            self.assertAlmostEqual(cocoEval.stats_as_dict[key], expected_value, places=10, msg=key)

    def test_confusion_matrix(self):
        prepared_result = [
            [2.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
        ]

        iouType = "segm"
        useCats = False

        cocoGt = COCO(self.gt_file)
        cocoDt = cocoGt.loadRes(self.dt_file)

        results = PreviewResults(
            cocoGt=cocoGt,
            cocoDt=cocoDt,
            iouType=iouType,
            iou_tresh=0.5,
            useCats=useCats,
        )

        self.assertEqual(results.cocoEval.matched, True)

        result_cm = results.compute_confusion_matrix().tolist()

        self.assertEqual(result_cm, prepared_result)

    def test_rerp(self):
        cocoGt = COCO(self.gt_file)
        cocoDt = cocoGt.loadRes(self.prepared_anns_droped_bbox)
        cocoEval = COCOeval_faster(cocoGt, cocoDt, extra_calc=True)

        self.assertEqual(
            repr(cocoGt),
            f"COCO(annotation_file) # __author__='{faster_coco_eval.__author__}';"
            f" __version__='{faster_coco_eval.__version__}';",
        )
        self.assertEqual(
            repr(cocoEval),
            f"COCOeval_faster() # __author__='{faster_coco_eval.__author__}';"
            f" __version__='{faster_coco_eval.__version__}';",
        )

    def test_auc(self):
        x = np.linspace(0, 0.55, 100)
        y = np.linspace(0, 2, 100) + 0.1

        cpp_auc = COCOeval_faster.calc_auc(x, y)
        py_auc = COCOeval_faster.calc_auc(x, y, method="py")
        # sklearn not in test space!
        # from sklearn import metrics
        # orig_auc = metrics.auc(x, y)
        orig_auc = 1.1550000000000005

        self.assertAlmostEqual(cpp_auc, orig_auc, places=8)
        self.assertAlmostEqual(py_auc, orig_auc, places=8)

    def test_to_dict(self):
        orig_data = COCO.load_json(self.gt_file)
        cocoGt = COCO(self.gt_file)

        parsed_data = cocoGt.to_dict()

        self.assertListEqual(parsed_data["annotations"], orig_data["annotations"])
        self.assertListEqual(parsed_data["categories"], orig_data["categories"])
        self.assertListEqual(parsed_data["images"], orig_data["images"])

        parsed_data = dict(cocoGt)

        self.assertListEqual(parsed_data["annotations"], orig_data["annotations"])
        self.assertListEqual(parsed_data["categories"], orig_data["categories"])
        self.assertListEqual(parsed_data["images"], orig_data["images"])


# ---------------------------------------------------------------------------
# Extended-metrics tests (pytest-style)
# ---------------------------------------------------------------------------
_SIZE = 200
_SPACING = 250
_ROW = 260


def _contained_box(gt_box, iou):
    x, y, s, _ = gt_box
    p = s * math.sqrt(iou)
    off = (s - p) / 2
    return [x + off, y + off, p, p]


@pytest.fixture
def coco_gt_dt_with_fp():
    """COCO GT/DT pair with two categories:

    - cat1: 10 GTs, 10 TPs (conf 0.0–0.9), 0 FPs
    - cat2: 10 GTs, 10 TPs (conf 0.5–0.95), 10 FPs (conf 0.0–0.45)
    """
    image_id = 1
    anns, dets = [], []
    ann_id = 1

    # cat1: perfect predictions
    for i, conf in enumerate([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]):
        gt = [float(i * _SPACING), 0.0, float(_SIZE), float(_SIZE)]
        anns.append({
            "id": ann_id,
            "image_id": image_id,
            "category_id": 1,
            "bbox": gt,
            "area": gt[2] * gt[3],
            "iscrowd": 0,
        })
        dets.append({
            "image_id": image_id,
            "category_id": 1,
            "bbox": _contained_box(gt, 0.96),
            "score": conf,
        })
        ann_id += 1

    # cat2: 10 TPs followed by 10 FPs at lower confidence
    for i, conf in enumerate([0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50]):
        gt = [float(i * _SPACING), float(_ROW), float(_SIZE), float(_SIZE)]
        anns.append({
            "id": ann_id,
            "image_id": image_id,
            "category_id": 2,
            "bbox": gt,
            "area": gt[2] * gt[3],
            "iscrowd": 0,
        })
        dets.append({
            "image_id": image_id,
            "category_id": 2,
            "bbox": _contained_box(gt, 0.96),
            "score": conf,
        })
        ann_id += 1

    # cat2 FPs (no GT overlap)
    for i, conf in enumerate([0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]):
        dets.append({
            "image_id": image_id,
            "category_id": 2,
            "bbox": [float(i * _SPACING), float(2 * _ROW), float(_SIZE), float(_SIZE)],
            "score": conf,
        })

    coco_gt = COCO()
    coco_gt.dataset = {
        "images": [{"id": image_id, "width": 10 * _SPACING, "height": 3 * _ROW}],
        "annotations": anns,
        "categories": [{"id": 1, "name": "cat1"}, {"id": 2, "name": "cat2"}],
    }
    coco_gt.createIndex()
    coco_dt = coco_gt.loadRes(dets)
    return coco_gt, coco_dt


def test_extended_metrics_precision_not_overestimated(coco_gt_dt_with_fp):
    """Regression test: extended_metrics must not over-estimate precision.

    When cat2 has FPs at low confidence (below the recall ceiling), the
    interpolated PR-curve hides those FPs and reports precision=1.0.  The
    correct macro-precision at the F1-optimal confidence threshold is 0.75.
    """
    coco_gt, coco_dt = coco_gt_dt_with_fp
    coco_eval = COCOeval_faster(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    m = coco_eval.extended_metrics

    # At the F1-optimal global threshold both classes must reach recall=1.0.
    # cat1: P=1.0, R=1.0;  cat2: P=0.5, R=1.0  →  macro P=0.75, R=1.0
    assert m["precision"] == pytest.approx(0.75, abs=1e-6), (
        "Macro-precision must not use interpolated (overestimated) values"
    )
    assert m["recall"] == pytest.approx(1.0, abs=1e-6), "Macro-recall should be 1.0 at the F1-optimal threshold"


def test_extended_metrics_perfect_predictions():
    """All predictions are correct TPs: precision=recall=1.0."""
    image_id = 1
    anns, dets = [], []
    ann_id = 1
    for i, conf in enumerate([0.9, 0.8, 0.7, 0.6, 0.5]):
        gt = [float(i * _SPACING), 0.0, float(_SIZE), float(_SIZE)]
        anns.append({
            "id": ann_id,
            "image_id": image_id,
            "category_id": 1,
            "bbox": gt,
            "area": gt[2] * gt[3],
            "iscrowd": 0,
        })
        dets.append({"image_id": image_id, "category_id": 1, "bbox": _contained_box(gt, 0.96), "score": conf})
        ann_id += 1

    coco_gt = COCO()
    coco_gt.dataset = {
        "images": [{"id": image_id, "width": 10 * _SPACING, "height": _SIZE + 10}],
        "annotations": anns,
        "categories": [{"id": 1, "name": "cat1"}],
    }
    coco_gt.createIndex()
    coco_dt = coco_gt.loadRes(dets)
    coco_eval = COCOeval_faster(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    m = coco_eval.extended_metrics
    assert m["precision"] == pytest.approx(1.0, abs=1e-6)
    assert m["recall"] == pytest.approx(1.0, abs=1e-6)


if __name__ == "__main__":
    unittest.main()
