from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from faster_coco_eval import COCO, COCOeval_faster
from faster_coco_eval.extra.display import PreviewResults
from faster_coco_eval.extra.extra import ExtraEval


def test_extra_eval_init_assertions():
    """Test ExtraEval initialization assertions."""
    # Test assertion for None cocoGt
    with pytest.raises(AssertionError, match="cocoGt is empty"):
        ExtraEval(cocoGt=None)


def test_extra_eval_keypoints_usecats():
    """Test that keypoints iouType sets useCats to True."""
    mock_gt = Mock()
    mock_gt.anns = {}

    with patch.object(ExtraEval, "evaluate"):
        extra_eval = ExtraEval(
            cocoGt=mock_gt,
            cocoDt=None,
            iouType="keypoints",
            useCats=False,  # Should be overridden to True
            kpt_oks_sigmas=[0.026, 0.025, 0.025],
        )

        assert extra_eval.useCats is True
        assert extra_eval.kpt_oks_sigmas is not None
        assert isinstance(extra_eval.kpt_oks_sigmas, np.ndarray)


def test_extra_eval_keypoints_preserves_absent_oks_sigmas():
    """Keep an omitted OKS-sigma configuration as None for the evaluator."""
    mock_gt = Mock()
    mock_gt.anns = {}

    with patch.object(ExtraEval, "evaluate"):
        extra_eval = ExtraEval(cocoGt=mock_gt, cocoDt=None, iouType="keypoints")

    assert extra_eval.kpt_oks_sigmas is None


def test_extra_eval_evaluates_eagerly_with_legacy_iou_threshold_name():
    """Preserve construction-time evaluation and the iou_tresh API spelling."""
    mock_gt = Mock()
    mock_gt.anns = {}
    mock_dt = Mock()
    mock_dt.anns = {}

    with patch.object(ExtraEval, "evaluate") as evaluate:
        extra_eval = ExtraEval(cocoGt=mock_gt, cocoDt=mock_dt, iou_tresh=0.25)

    assert extra_eval.iou_tresh == 0.25
    evaluate.assert_called_once_with()


def test_extra_eval_non_keypoints():
    """Test ExtraEval for non-keypoints iouType."""
    mock_gt = Mock()
    mock_gt.anns = {}

    with patch.object(ExtraEval, "evaluate"):
        extra_eval = ExtraEval(cocoGt=mock_gt, cocoDt=None, iouType="bbox", useCats=True)

        assert extra_eval.useCats is True
        assert extra_eval.kpt_oks_sigmas is None


def test_confusion_matrix_ignores_detection_category_outside_ground_truth():
    """Ignore unmatched category ids instead of indexing outside the matrix."""
    preview = PreviewResults.__new__(PreviewResults)
    preview.cocoGt = SimpleNamespace(cats={1: {"id": 1}})

    result = preview._compute_confusion_matrix([1], [99])

    np.testing.assert_array_equal(result, np.zeros((1, 3), dtype=np.float32))


def test_evaluate_assertion():
    """Test evaluate method assertion for None cocoDt."""
    mock_gt = Mock()
    mock_gt.anns = {}

    # Don't patch evaluate to test the actual assertion
    extra_eval = ExtraEval(cocoGt=mock_gt, cocoDt=None)
    extra_eval.cocoDt = None

    with pytest.raises(AssertionError, match="cocoDt is empty"):
        extra_eval.evaluate()


def test_drop_cocodt_by_score_assertion():
    """Test drop_cocodt_by_score assertion for None cocoDt."""
    mock_gt = Mock()
    mock_gt.anns = {}

    with patch.object(ExtraEval, "evaluate"):
        extra_eval = ExtraEval(cocoGt=mock_gt, cocoDt=None)
        extra_eval.cocoDt = None

        with pytest.raises(AssertionError, match="cocoDt is empty"):
            extra_eval.drop_cocodt_by_score(0.5)


def test_drop_cocodt_by_score_zero():
    """Test drop_cocodt_by_score with zero min_score (should do nothing)."""
    mock_gt = Mock()
    mock_gt.anns = {}
    mock_dt = Mock()
    mock_dt.anns = {1: {"score": 0.3, "image_id": 1, "id": 1}}
    mock_dt.imgToAnns = {1: [{"score": 0.3, "image_id": 1, "id": 1}]}

    with patch.object(ExtraEval, "evaluate"):
        extra_eval = ExtraEval(cocoGt=mock_gt, cocoDt=None)
        extra_eval.cocoDt = mock_dt

        # Should not modify anything when min_score is 0
        extra_eval.drop_cocodt_by_score(0.0)
        assert len(mock_dt.anns) == 1


def test_evaluate_uses_detection_count_for_max_dets():
    """Score all detections even when the ground truth has fewer
    annotations."""
    mock_gt = Mock()
    mock_gt.anns = {1: {"id": 1}}
    mock_dt = Mock()
    mock_dt.anns = {index: {"id": index} for index in range(1, 1202)}

    with patch.object(ExtraEval, "evaluate"):
        extra_eval = ExtraEval(cocoGt=mock_gt, cocoDt=None)
    extra_eval.cocoDt = mock_dt

    fake_eval = Mock()
    fake_eval.params = SimpleNamespace()
    fake_eval.eval = {}
    with patch("faster_coco_eval.extra.extra.COCOeval_faster", return_value=fake_eval):
        extra_eval.evaluate()

    assert fake_eval.params.maxDets == [1201]


def test_drop_cocodt_by_score_rebuilds_all_indexes():
    """Remove low-score detections from the dataset and every derived index."""
    ground_truth = COCO()
    ground_truth.dataset = {
        "images": [{"id": 1}],
        "annotations": [],
        "categories": [{"id": 1}],
    }
    ground_truth.createIndex()

    detections = COCO()
    detections.dataset = {
        "images": [{"id": 1}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "score": 0.1},
            {"id": 2, "image_id": 1, "category_id": 1, "score": 0.9},
        ],
        "categories": [{"id": 1}],
    }
    detections.createIndex()

    with patch.object(ExtraEval, "evaluate"):
        extra_eval = ExtraEval(cocoGt=ground_truth, cocoDt=detections)

    extra_eval.drop_cocodt_by_score(0.5)

    assert [ann["id"] for ann in extra_eval.cocoDt.dataset["annotations"]] == [2]
    assert list(extra_eval.cocoDt.anns) == [2]
    assert [ann["id"] for ann in extra_eval.cocoDt.imgToAnns[1]] == [2]
    assert extra_eval.cocoDt.catToImgs[1] == [1]


def test_fp_image_ann_map_empty():
    """Test fp_image_ann_map with no false positives."""
    mock_gt = Mock()
    mock_gt.anns = {}
    mock_dt = Mock()
    mock_dt.anns = {
        1: {"image_id": 1, "id": 1},  # No 'fp' key
        2: {"image_id": 2, "id": 2, "fp": False},  # fp is False
    }

    with patch.object(ExtraEval, "evaluate"):
        extra_eval = ExtraEval(cocoGt=mock_gt, cocoDt=None)
        extra_eval.cocoDt = mock_dt

        fp_map = extra_eval.fp_image_ann_map

        # Should be empty since no fp=True annotations
        assert len(fp_map) == 0


def test_fp_image_ann_map_with_fps():
    """Test fp_image_ann_map with false positives."""
    mock_gt = Mock()
    mock_gt.anns = {}
    mock_dt = Mock()
    mock_dt.anns = {
        1: {"image_id": 1, "id": 1, "fp": True},
        2: {"image_id": 1, "id": 2, "fp": True},
        3: {"image_id": 2, "id": 3, "fp": False},
        4: {"image_id": 2, "id": 4, "fp": True},
    }

    with patch.object(ExtraEval, "evaluate"):
        extra_eval = ExtraEval(cocoGt=mock_gt, cocoDt=None)
        extra_eval.cocoDt = mock_dt

        fp_map = extra_eval.fp_image_ann_map

        assert len(fp_map) == 2
        assert fp_map[1] == {1, 2}
        assert fp_map[2] == {4}


def test_fn_image_ann_map_empty():
    """Test fn_image_ann_map with no false negatives."""
    mock_gt = Mock()
    mock_gt.anns = {
        1: {"image_id": 1, "id": 1},  # No 'fn' key
        2: {"image_id": 2, "id": 2, "fn": False},  # fn is False
    }

    with patch.object(ExtraEval, "evaluate"):
        extra_eval = ExtraEval(cocoGt=mock_gt, cocoDt=None)

        fn_map = extra_eval.fn_image_ann_map

        # Should be empty since no fn=True annotations
        assert len(fn_map) == 0


def test_fn_image_ann_map_with_fns():
    """Test fn_image_ann_map with false negatives."""
    mock_gt = Mock()
    mock_gt.anns = {
        1: {"image_id": 1, "id": 1, "fn": True},
        2: {"image_id": 1, "id": 2, "fn": True},
        3: {"image_id": 2, "id": 3, "fn": False},
        4: {"image_id": 2, "id": 4, "fn": True},
    }

    with patch.object(ExtraEval, "evaluate"):
        extra_eval = ExtraEval(cocoGt=mock_gt, cocoDt=None)

        fn_map = extra_eval.fn_image_ann_map

        assert len(fn_map) == 2
        assert fn_map[1] == {1, 2}
        assert fn_map[2] == {4}


def _make_coco_eval(iou_thrs=None):
    """Helper: build a minimal COCOeval_faster with optional custom iouThrs."""
    image_id = 1
    SIZE = 200
    bbox = [0.0, 0.0, float(SIZE), float(SIZE)]

    coco_gt = COCO()
    coco_gt.dataset = {
        "images": [{"id": image_id, "width": 1000, "height": 1000}],
        "annotations": [
            {
                "id": 1,
                "image_id": image_id,
                "category_id": 1,
                "bbox": bbox,
                "area": SIZE * SIZE,
                "iscrowd": 0,
            }
        ],
        "categories": [{"id": 1, "name": "cat1"}],
    }
    coco_gt.createIndex()

    pred_bbox = [10.0, 10.0, float(SIZE - 20), float(SIZE - 20)]
    coco_dt = coco_gt.loadRes([{"image_id": image_id, "category_id": 1, "bbox": pred_bbox, "score": 0.9}])

    coco_eval = COCOeval_faster(coco_gt, coco_dt, iouType="bbox")
    if iou_thrs is not None:
        coco_eval.params.iouThrs = np.array(iou_thrs)
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    return coco_eval


def test_extended_metrics_raises_when_iou50_missing():
    """extended_metrics must raise ValueError when 0.50 is absent from
    iouThrs."""
    coco_eval = _make_coco_eval(iou_thrs=[0.55, 0.65, 0.75, 0.85, 0.95])
    with pytest.raises(ValueError, match="0.50"):
        _ = coco_eval.extended_metrics


def test_extended_metrics_works_with_iou50():
    """extended_metrics must succeed when 0.50 is present in iouThrs."""
    # Default iouThrs includes 0.50
    coco_eval = _make_coco_eval()

    result = coco_eval.extended_metrics
    assert "map" in result
    assert "precision" in result
    assert "recall" in result
    assert "class_map" in result


def _preview_with_ignored(annotations: list[dict], detections: list[dict], iou_type: str) -> PreviewResults:
    """Evaluate one image with a single "person" category."""
    coco_gt = COCO({
        "images": [{"id": 1, "width": 200, "height": 200}],
        "categories": [{"id": 1, "name": "person", "keypoints": ["nose"], "skeleton": []}],
        "annotations": [{"image_id": 1, "category_id": 1, "iscrowd": 0, **ann} for ann in annotations],
    })
    coco_dt = coco_gt.loadRes([{"image_id": 1, "category_id": 1, **det} for det in detections])
    return PreviewResults(coco_gt, coco_dt, iouType=iou_type, iou_tresh=0.5, kpt_oks_sigmas=[0.05])


def test_crowd_regions_are_left_out_of_extra_results():
    """Crowd regions and the detections inside them must not count, as in
    AP."""
    preview = _preview_with_ignored(
        annotations=[
            {"id": 1, "bbox": [10, 10, 20, 20], "area": 400},
            # This crowd covers the person. Its IoU with the first detection is 1.0, the person's only 0.6.
            {"id": 2, "bbox": [0, 0, 60, 60], "area": 3600, "iscrowd": 1},
            {"id": 3, "bbox": [150, 150, 40, 40], "area": 1600, "iscrowd": 1},
        ],
        detections=[
            {"bbox": [10, 10, 20, 12], "score": 0.9},
            {"bbox": [40, 40, 10, 10], "score": 0.8},
        ],
        iou_type="bbox",
    )

    # Columns: person, fp, fn.
    assert preview.compute_confusion_matrix().tolist() == [[1.0, 0.0, 0.0]]
    assert preview.fp_image_ann_map == {}
    assert preview.fn_image_ann_map == {}

    # The stricter default thresholds pair the first detection with the crowd as well.
    evaluator = COCOeval_faster(preview.cocoGt, preview.cocoDt, "bbox", extra_calc=True)
    evaluator.run()
    person_match, crowd_match = (evaluator.cocoDt.anns[dt_id] for dt_id in (1, 2))
    assert (person_match["tp"], person_match["gt_id"], person_match["iou"]) == (True, 1, pytest.approx(0.6))
    assert crowd_match["gt_id"] == 2
    assert "tp" not in crowd_match and "fp" not in crowd_match
    assert evaluator.stats_as_dict["mIoU"] == pytest.approx(0.6)


def test_people_without_labeled_keypoints_are_not_false_negatives():
    """COCO ignores objects without labeled keypoints in keypoint
    evaluation."""
    preview = _preview_with_ignored(
        annotations=[
            {"id": 1, "bbox": [10, 10, 40, 40], "area": 1600, "num_keypoints": 1, "keypoints": [12, 12, 2]},
            {"id": 2, "bbox": [120, 120, 40, 40], "area": 1600, "num_keypoints": 0, "keypoints": [0, 0, 0]},
        ],
        detections=[{"keypoints": [12, 12, 2], "score": 0.9}],
        iou_type="keypoints",
    )

    assert preview.compute_confusion_matrix().tolist() == [[1.0, 0.0, 0.0]]
    assert preview.fn_image_ann_map == {}
