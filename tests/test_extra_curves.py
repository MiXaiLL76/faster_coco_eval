from types import SimpleNamespace

import numpy as np
import pytest

from faster_coco_eval import COCO
from faster_coco_eval.extra.curves import Curves


def test_build_curve_uses_real_category_ids_and_masks_sentinel_values(caplog):
    """Build curves with real ids and omit categories with only invalid
    precision."""
    curves = Curves.__new__(Curves)
    curves.cocoGt = SimpleNamespace(cats={1: {"name": "cat"}, 17: {"name": "dog"}})
    curves.eval = {
        "precision": np.array([[[[[1.0]], [[-1.0]]], [[[0.5]], [[-1.0]]], [[[0.25]], [[-1.0]]]]]),
        "scores": np.array([[[[[0.9]], [[-1.0]]], [[[0.5]], [[-1.0]]], [[[0.1]], [[-1.0]]]]]),
    }
    curves.recThrs = np.array([0.0, 0.5, 1.0])
    curves.useCats = True

    with caplog.at_level("WARNING"):
        result = curves.build_curve("category_id")

    assert len(result) == 1
    assert result[0]["category_id"] == 1
    assert result[0]["label"] == "[category_id=1] "
    np.testing.assert_array_equal(result[0]["recall_list"], [0.0, 0.5, 1.0])
    np.testing.assert_array_equal(result[0]["precision_list"], [1.0, 0.5, 0.25])
    np.testing.assert_array_equal(result[0]["scores"], [0.9, 0.5, 0.1])
    assert "17" in caplog.text


def _build_ced_curves(mae_values):
    """Build CED curves from one-keypoint annotations with known MAEs."""
    curves = Curves.__new__(Curves)
    curves.cocoGt = SimpleNamespace(
        cats={1: {"id": 1, "name": "cat", "keypoints": ["nose"]}},
        anns={index: {"keypoints": [0.0, 0.0, 2], "dt_id": index} for index in range(len(mae_values))},
        get_ann_ids=lambda cat_ids: list(range(len(mae_values))),
    )
    curves.cocoDt = SimpleNamespace(anns={index: {"keypoints": [mae, mae, 2]} for index, mae in enumerate(mae_values)})
    curves.eval = {}
    curves.iouType = "keypoints"
    return curves.build_ced_curve(mae_count=3)


def test_build_ced_curve_keeps_x_values_nondecreasing():
    """Keep CED sample points ordered through the final endpoint."""
    curves = _build_ced_curves([0.0, 1.0, 2.0, 3.0])

    x_values = curves[0]["mae"]["MEAN"]["x"]
    assert np.all(np.diff(x_values) >= 0)


def test_build_ced_curve_avoids_repeating_zero_error_points():
    """Represent an all-zero error distribution with its endpoints only."""
    curves = _build_ced_curves([0.0])

    assert curves[0]["mae"]["MEAN"] == {"x": [0, 0.0], "y": [0, 1]}


def test_build_ced_curve_ignores_unlabeled_keypoints():
    """Keypoints with v=0 have no ground truth position to compare against."""
    curves = Curves.__new__(Curves)
    curves.cocoGt = SimpleNamespace(
        cats={1: {"id": 1, "name": "cat", "keypoints": ["nose", "tail"]}},
        anns={0: {"keypoints": [10.0, 10.0, 1, 0.0, 0.0, 0], "dt_id": 0}},
        get_ann_ids=lambda cat_ids: [0],
    )
    curves.cocoDt = SimpleNamespace(anns={0: {"keypoints": [11.0, 11.0, 0, 500.0, 500.0, 2]}})
    curves.eval = {}
    curves.iouType = "keypoints"

    result = curves.build_ced_curve(mae_count=3)

    assert curves.cocoDt.anns[0]["mae"] == 1.0
    assert result[0]["mae"]["MEAN"]["x"][-1] == 1.0
    assert "tail" not in result[0]["mae"]
    assert curves.cocoDt.anns[0]["mae_keypoints"] == [1.0, None]

    curves.cocoGt.anns[0]["keypoints"][2] = 0

    assert curves.build_ced_curve(mae_count=3) == []
    assert curves.cocoDt.anns[0]["mae_keypoints"] == [None, None]
    assert "mae" not in curves.cocoDt.anns[0]


def test_build_ced_curve_uses_evaluation_matches():
    keypoints = [10.0, 10.0, 2, 20.0, 10.0, 2, 15.0, 20.0, 2]
    coco_gt = COCO({
        "images": [{"id": 1, "width": 100, "height": 100}],
        "categories": [{"id": 1, "name": "face", "keypoints": ["a", "b", "c"], "skeleton": []}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "iscrowd": 0,
                "num_keypoints": 3,
                "bbox": [10, 10, 10, 10],
                "area": 100,
                "keypoints": keypoints,
            }
        ],
    })
    # every x and y is one pixel off
    shifted = [value if index % 3 == 2 else value + 1 for index, value in enumerate(keypoints)]
    coco_dt = coco_gt.loadRes([{"image_id": 1, "category_id": 1, "score": 0.9, "keypoints": shifted}])

    result = Curves(coco_gt, coco_dt, iouType="keypoints", kpt_oks_sigmas=[0.5, 0.5, 0.5]).build_ced_curve(mae_count=3)

    assert [curve["all_mae"] for curve in result] == [[1.0]]


def test_build_ced_curve_pairs_each_ground_truth_with_its_best_match():
    keypoints = [10.0, 10.0, 2, 20.0, 10.0, 2, 15.0, 20.0, 2]
    # OKS of about 0.53: the higher-scored detection only wins at the 0.50 threshold
    shifted = [value if index % 3 == 2 else value + 8 for index, value in enumerate(keypoints)]
    image_ids = list(range(1, 51))
    unmatched_image_id = 51
    coco_gt = COCO({
        "images": [{"id": i, "width": 100, "height": 100} for i in [*image_ids, unmatched_image_id]],
        "categories": [{"id": 1, "name": "face", "keypoints": ["a", "b", "c"], "skeleton": []}],
        "annotations": [
            {
                "id": i,
                "image_id": i,
                "category_id": 1,
                "iscrowd": 0,
                "num_keypoints": 3,
                "bbox": [10, 10, 10, 10],
                "area": 100,
                "keypoints": keypoints,
            }
            for i in [*image_ids, unmatched_image_id]
        ],
    })
    coco_dt = coco_gt.loadRes([
        {"image_id": i, "category_id": 1, "score": score, "keypoints": points}
        for i in image_ids
        for score, points in ((0.9, shifted), (0.8, keypoints))
    ])

    curves = Curves(coco_gt, coco_dt, iouType="keypoints", kpt_oks_sigmas=[0.5, 0.5, 0.5])
    result = curves.build_ced_curve(mae_count=3)

    assert result[0]["all_mae"] == [0.0] * len(image_ids)
    # display code reads the same pairing
    for image_id in image_ids:
        assert curves.cocoDt.anns[curves.cocoGt.anns[image_id]["dt_id"]]["score"] == 0.8
    assert curves.cocoGt.anns[unmatched_image_id].get("dt_id") is None


def test_build_ced_curve_rejects_other_iou_types():
    curves = object.__new__(Curves)
    curves.eval = {}
    curves.iouType = "bbox"
    curves.cocoGt = SimpleNamespace(cats={})

    with pytest.raises(ValueError, match="not supported iouType bbox"):
        curves.build_ced_curve()
