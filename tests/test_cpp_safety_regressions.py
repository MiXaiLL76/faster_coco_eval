"""Regression coverage for C++ input-validation boundaries."""

import math
import multiprocessing
import pickle
import sys
import sysconfig
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from types import SimpleNamespace

import faster_coco_eval.faster_eval_api_cpp as _eval
import faster_coco_eval.mask_api_new_cpp as _mask
import numpy as np
import pytest

from faster_coco_eval import COCO, COCOeval_faster


@pytest.mark.skipif(not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="requires free-threaded CPython")
def test_gil_stays_disabled():
    assert not sys._is_gil_enabled()


class SerializedImageEvaluation(_eval.ImageEvaluation):
    """Create a native evaluation through its supported pickle state
    boundary."""

    def __init__(self, state):
        super().__init__()
        self._state = state

    def __getstate__(self):
        return self._state


def test_to_bbox_returns_zero_box_for_empty_foreground_rle():
    """An RLE with only a background run has an empty bounding box."""
    rle = _mask.frUncompressedRLE([{"size": [2, 2], "counts": [4]}])
    bbox = _mask.toBbox(rle)

    np.testing.assert_array_equal(bbox, [[0.0, 0.0, 0.0, 0.0]])


def test_rle_varint_rejects_more_than_thirteen_chunks():
    """Malformed compressed RLE cannot shift a varint past int64 width."""
    with pytest.raises(RuntimeError, match="varint exceeds 64-bit width"):
        _mask.RLE("P" * 13 + "0", 1, 1)


def test_evaluator_rejects_nan_detection_score_before_sorting():
    """NaN scores cannot enter the native strict-weak-order comparator."""
    coco_gt = COCO({
        "images": [{"id": 1, "height": 10, "width": 10}],
        "categories": [{"id": 1, "name": "object"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0, 0, 2, 2],
                "area": 4,
                "iscrowd": 0,
            }
        ],
    })
    coco_dt = coco_gt.loadRes([{"image_id": 1, "category_id": 1, "bbox": [0, 0, 2, 2], "score": math.nan}])

    evaluator = COCOeval_faster(coco_gt, coco_dt, iouType="bbox")
    with pytest.raises(ValueError, match="Detection scores must not be NaN"):
        evaluator.evaluate()


@pytest.mark.parametrize(
    ("detection_matches", "detection_scores", "detection_ignores"),
    [
        pytest.param([0], [0.9], [False], id="non-rectangular-matches"),
        pytest.param([0] * 10, [0.9], [False], id="misaligned-ignore-buffer"),
        pytest.param([0] * 10, [0.9, 0.8], [False] * 10, id="misaligned-score-buffer"),
    ],
)
def test_accumulate_rejects_misaligned_result_buffers(detection_matches, detection_scores, detection_ignores):
    """Accumulation rejects result buffers that do not share one detection
    shape."""
    params = SimpleNamespace(
        recThrs=[0.0],
        maxDets=[1],
        iouThrs=[0.5] * 10,
        useCats=1,
        catIds=[1],
        areaRng=[[0, 100000]],
        imgIds=[1],
    )
    evaluation = pickle.loads(
        pickle.dumps(
            SerializedImageEvaluation((detection_matches, [0], detection_scores, [False], detection_ignores, []))
        )
    )

    with pytest.raises(RuntimeError, match="Detection result buffers must be rectangular"):
        _eval.COCOevalAccumulate(params, [evaluation])


def test_accumulate_rejects_nan_detection_score_before_sorting():
    """Accumulation rejects deserialized NaN scores before stable sorting."""
    params = SimpleNamespace(
        recThrs=[0.0],
        maxDets=[1],
        iouThrs=[0.5],
        useCats=1,
        catIds=[1],
        areaRng=[[0, 100000]],
        imgIds=[1],
    )
    evaluation = pickle.loads(pickle.dumps(SerializedImageEvaluation(([0], [0], [math.nan], [False], [False], []))))

    with pytest.raises(ValueError, match="Detection scores must not be NaN"):
        _eval.COCOevalAccumulate(params, [evaluation])


def _evaluate_native_annotation(annotation: dict, detection_ids: tuple[int, ...] = (100,)) -> tuple:
    """Serialize the native result for one parsed ground truth annotation."""
    ground_truth = _eval.Dataset()
    detections = _eval.Dataset()
    ground_truth.append_ref(1.0, 1.0, {"id": 1, "area": 100.0, **annotation})

    for index, detection_id in enumerate(detection_ids):
        detections.append_ref(
            1.0,
            1.0,
            {"id": detection_id, "score": 1.0 - index / 10.0, "area": 100.0},
        )

    return _eval.COCOevalEvaluateImages(
        [[0.0, 100000.0]],
        10,
        [0.5],
        [[[[1.0] for _ in detection_ids]]],
        ground_truth,
        detections,
        [1.0],
        [1.0],
        True,
    )[0].__getstate__()


class TestAnnotationFieldParsing:
    """Field lookup in the native annotation parser."""

    @pytest.mark.parametrize(
        ("annotation", "expected_matches"),
        [
            pytest.param({"is_crowd": 1, "iscrowd": 0}, [1, 1], id="preferred-crowd-key-wins"),
            pytest.param({"is_crowd": 0, "iscrowd": 1}, [1, 0], id="preferred-non-crowd-key-wins"),
            pytest.param({"iscrowd": 1}, [1, 1], id="legacy-crowd-key-fallback"),
        ],
    )
    def test_preferred_crowd_key_controls_repeated_matches(self, annotation, expected_matches):
        """The native parser honors ``is_crowd`` before ``iscrowd``.

        Two detections make the parsed crowd flag observable: a crowd ground
        truth can match both detections, while a regular ground truth cannot.
        """
        state = _evaluate_native_annotation(annotation, (100, 101))

        assert state[0] == expected_matches

    def test_raw_unconvertible_ignore_falls_back_to_default(self):
        """An unconvertible raw ``ignore`` value remains non-ignored.

        This bypasses Python evaluator preparation, which otherwise
        overwrites the annotation before the native parser sees it.
        """
        state = _evaluate_native_annotation({"ignore": object()})

        assert state[3] == [False]

    def test_failed_crowd_lookup_keeps_default_without_falling_back(self):
        """A failed preferred-key lookup is not treated as absent."""

        class ErrorKey(str):
            def __hash__(self):
                return hash("is_crowd")

            def __eq__(self, other):
                raise RuntimeError("crowd lookup failed")

        state = _evaluate_native_annotation({ErrorKey("is_crowd"): 1, "iscrowd": 1}, (100, 101))

        assert state[0] == [1, 0]

    def test_absent_optional_fields_are_tolerated(self):
        """Omitting every optional field still evaluates.

        The base annotation carries no "score", "ignore", or
        "lvis_mark"; each must read as its default rather than as a
        missing-key error.
        """
        assert _evaluate_native_annotation({})[0] == [1]

    def test_interned_field_keys_survive_repeated_parsing(self):
        """The process-global interned annotation keys are never freed by
        parsing.

        ``AnnotationKeys`` owns seven interned ``PyObject*`` and defines a
        destructor. A ``static_assert`` in ``dataset.cpp`` keeps the type
        non-copyable and non-movable so the destructor can never run twice
        and double ``Py_XDECREF`` those keys; this is the runtime backstop.
        A regressed build that double-freed an interned key would, after
        enough parsing, resurrect it as a freed/garbage object and mis-read
        or crash on every field lookup.

        Parsing the same crowd annotation many times keeps the interned
        keys under sustained lookup churn. The ``is_crowd``-before-
        ``iscrowd`` precedence stays observable (a crowd ground truth
        matches both detections) only while every interned key is still a
        live string, so a stable result across the whole run means no key
        was freed underneath the parser.
        """
        crowd = {"is_crowd": 1, "iscrowd": 0, "ignore": 0, "lvis_mark": 0}
        for _ in range(300):
            state = _evaluate_native_annotation(crowd, (100, 101))
            assert state[0] == [1, 1]
            assert state[3] == [False]


def _exercise_concurrent_evaluator_and_mask_operations():
    """Run independent evaluator and mask calls from one synchronized start."""
    barrier = threading.Barrier(4)

    def evaluate_bbox():
        coco_gt = COCO({
            "images": [{"id": 1, "height": 2, "width": 2}],
            "categories": [{"id": 1, "name": "object"}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [0, 0, 1, 1],
                    "area": 1,
                    "iscrowd": 0,
                }
            ],
        })
        coco_dt = coco_gt.loadRes([{"image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1], "score": 1.0}])
        evaluator = COCOeval_faster(coco_gt, coco_dt, iouType="bbox", print_function=lambda _: None)

        barrier.wait()
        evaluator.evaluate()
        evaluator.accumulate()
        return evaluator.eval["precision"].shape

    def evaluate_mask():
        rle = _mask.frUncompressedRLE([{"size": [2, 2], "counts": [1, 3]}])

        barrier.wait()
        return _mask.toBbox(rle).tolist()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(evaluate_bbox) for _ in range(2)]
        futures.extend(pool.submit(evaluate_mask) for _ in range(2))
        results = [future.result() for future in futures]

    assert results[:2] == [(10, 101, 1, 4, 3)] * 2
    assert results[2:] == [[[0.0, 0.0, 2.0, 2.0]]] * 2


@pytest.fixture
def shared_coco():
    annotations = [
        {
            "id": index,
            "image_id": 1,
            "category_id": 1,
            "bbox": [x, 0, 4, 4],
            "segmentation": [[x, 0, x + 4, 0, x + 4, 4, x, 4]],
            "area": 16,
            "iscrowd": 0,
            "keypoints": [x + 2, 2, 2] if index == 1 else [0, 0, 0],
            "num_keypoints": int(index == 1),
        }
        for index, x in enumerate((0, 8), start=1)
    ]
    coco_gt = COCO({
        "images": [{"id": 1, "height": 16, "width": 16}],
        "categories": [{"id": 1, "name": "object"}],
        "annotations": annotations,
    })
    coco_dt = coco_gt.loadRes([
        {"image_id": 1, "category_id": 1, "bbox": [8, 0, 4, 4], "keypoints": [2, 2, 2], "score": 1.0}
    ])
    return coco_gt, coco_dt


def test_parallel_evaluators_with_shared_coco_match_sequential_results(shared_coco):
    barrier = threading.Barrier(2)

    class SynchronizedEvaluator(COCOeval_faster):
        def _prepare(self):
            super()._prepare()
            barrier.wait(timeout=60)

    def evaluate(evaluator_type, iou_type):
        evaluator = evaluator_type(*shared_coco, iouType=iou_type, kpt_oks_sigmas=[0.1])
        evaluator.evaluate()
        evaluator.accumulate()
        return evaluator.eval["precision"], evaluator.eval["recall"]

    iou_types = ("bbox", "keypoints")
    expected = [evaluate(COCOeval_faster, iou_type) for iou_type in iou_types]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(evaluate, SynchronizedEvaluator, iou_type) for iou_type in iou_types]
        for future, (precision, recall) in zip(futures, expected):
            actual_precision, actual_recall = future.result()
            np.testing.assert_array_equal(actual_precision, precision)
            np.testing.assert_array_equal(actual_recall, recall)


@pytest.mark.parametrize("iou_type", ["bbox", "keypoints", "segm", "boundary"])
def test_evaluate_preserves_source_annotations(shared_coco, iou_type):
    original_annotations = [deepcopy(coco.anns) for coco in shared_coco]
    COCOeval_faster(*shared_coco, iouType=iou_type, kpt_oks_sigmas=[0.1]).evaluate()
    assert [coco.anns for coco in shared_coco] == original_annotations


def test_lvis_bbox_evaluate_preserves_source_annotations():
    coco_gt = COCO({
        "images": [{"id": 1, "height": 16, "width": 16, "not_exhaustive_category_ids": [1]}],
        "categories": [
            {"id": 1, "name": "annotated", "frequency": "f"},
            {"id": 2, "name": "unverified", "frequency": "r"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 4, 4], "area": 16, "iscrowd": 0}
        ],
    })
    # LVIS marks the first detection and drops the second.
    coco_dt = coco_gt.loadRes([
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 4, 4], "score": 0.9},
        {"image_id": 1, "category_id": 2, "bbox": [8, 0, 4, 4], "score": 0.8},
    ])
    original_gt = deepcopy(coco_gt.anns)
    original_dt = deepcopy(coco_dt.anns)

    COCOeval_faster(coco_gt, coco_dt, iouType="bbox", lvis_style=True).evaluate()

    assert coco_gt.anns == original_gt
    assert coco_dt.anns == original_dt


def _populated_dataset(pairs: int = 64):
    """Build a dataset spanning several image/category pairs."""
    dataset = _eval.Dataset()
    for index in range(pairs):
        dataset.append_ref(index, 1, {"id": index, "area": 10.0, "iscrowd": 0})
        dataset.append_ref(index, 1, {"id": index + 1000, "area": 20.0, "iscrowd": 1})
    return dataset


def _exercise_concurrent_readers():
    """Synchronize readers before they convert shared annotations."""
    dataset = _populated_dataset()
    barrier = threading.Barrier(8)
    results = []

    def read_all():
        barrier.wait()
        results.append([len(dataset.get_cpp_annotations(i, 1)) for i in range(64)])

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: read_all(), range(8)))

    assert results == [[2] * 64] * 8


def _exercise_clean_finalizer_reentry():
    """Re-enter Dataset while clean releases its annotation references."""
    dataset = _eval.Dataset()

    class ReenterDataset(dict):
        def __del__(self):
            len(dataset)

    dataset.append_ref(1, 1, ReenterDataset(id=1, area=10.0, iscrowd=0))
    dataset.clean()
    assert len(dataset) == 0


def _exercise_load_finalizer_reentry():
    """Re-enter Dataset while load_tuple replaces existing annotations."""
    dataset = _eval.Dataset()

    class ReenterDataset(dict):
        def __del__(self):
            len(dataset)

    dataset.append_ref(1, 1, ReenterDataset(id=1, area=10.0, iscrowd=0))
    dataset.load_tuple((0, []))
    assert len(dataset) == 0


def _exercise_load_conversion_reentry():
    """Re-enter Dataset through a numeric conversion in load_tuple."""
    dataset = _eval.Dataset()

    class ReenterIndex:
        def __index__(self):
            len(dataset)
            return 1

    dataset.load_tuple((1, [(ReenterIndex(), 1.0, [{"id": 1}])]))
    assert len(dataset) == 1


def _exercise_parse_conversion_reentry():
    """Re-enter Dataset through annotation conversion."""
    dataset = _eval.Dataset()

    class ReenterFloat:
        def __float__(self):
            len(dataset)
            return 10.0

    dataset.append_ref(1, 1, {"id": 1, "area": ReenterFloat(), "iscrowd": 0})
    assert len(dataset.get_cpp_annotations(1, 1)) == 1


def _exercise_writer_during_conversion():
    """Retry conversion when another thread appends to the same key."""
    dataset = _eval.Dataset()
    conversion_started = threading.Event()
    append_completed = threading.Event()

    class WaitForAppend:
        def __float__(self):
            conversion_started.set()
            append_completed.wait()
            return 10.0

    dataset.append_ref(1, 1, {"id": 1, "area": WaitForAppend(), "iscrowd": 0})

    def append_annotation():
        conversion_started.wait()
        dataset.append_ref(1, 1, {"id": 2, "area": 20.0, "iscrowd": 0})
        append_completed.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        append_future = pool.submit(append_annotation)
        assert len(dataset.get_cpp_annotations(1, 1)) == 2
        append_future.result()


def _exercise_repeated_writer_during_conversion():
    """Bound retries when a conversion hook keeps changing the same key."""
    dataset = _eval.Dataset()
    keep_appending = True

    class AppendSameKey:
        def __float__(self):
            if keep_appending:
                dataset.append_ref(1, 1, {"id": 2, "area": 20.0})
            return 10.0

    dataset.append_ref(1, 1, {"id": 1, "area": AppendSameKey()})
    assert len(dataset.get_cpp_annotations(1, 1)) == 8

    keep_appending = False
    assert len(dataset.get_cpp_annotations(1, 1)) == 9


def _exercise_annotation_field_removed_during_conversion():
    """Keep a field alive when its conversion hook removes it."""
    events = []
    annotation = {"id": 1}

    class Area:
        def __float__(self):
            events.append("float")
            annotation.pop("area", None)
            raise TypeError

        def __del__(self):
            events.append("del")

    annotation["area"] = Area()
    dataset = _eval.Dataset()
    dataset.append_ref(1, 1, annotation)

    assert len(dataset.get_cpp_annotations(1, 1)) == 1
    assert "area" not in annotation
    assert events[0] == "float"
    assert events[-1] == "del"
    assert events.count("del") == 1


def _exercise_annotation_field_replacement():
    """Keep values alive across field lookup and native conversion."""
    assert not sys._is_gil_enabled()

    class Area:
        def __float__(self):
            return 10.0

    annotation = {"id": 1, "area": Area()}
    dataset = _eval.Dataset()
    dataset.append_ref(1, 1, annotation)
    barrier = threading.Barrier(4)

    def replace():
        barrier.wait()
        for _ in range(50_000):
            annotation["area"] = Area()

    def parse():
        barrier.wait()
        for _ in range(10_000):
            assert len(dataset.get_cpp_annotations(1, 1)) == 1

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker) for worker in (replace, replace, parse, parse)]
        for future in futures:
            future.result()


def _exercise_unrelated_writer_during_conversion():
    """Appending another key from a conversion hook cannot starve this read."""
    dataset = _eval.Dataset()

    class AppendOtherKey:
        def __float__(self):
            dataset.append_ref("other", 1, {"id": 2, "area": 20.0})
            return 10.0

    dataset.append_ref(2**63 + 1, 1, {"id": 1, "area": AppendOtherKey()})
    assert len(dataset.get_cpp_annotations(2**63 + 1, 1)) == 1
    assert len(dataset.get("other", 1)) == 1


def _assert_completes_in_subprocess(target):
    """Fail externally when a deadlock-sensitive scenario does not finish."""
    process = multiprocessing.get_context("spawn").Process(target=target)
    process.start()
    process.join(timeout=60)
    if process.is_alive():
        process.terminate()
        process.join(timeout=5)
        pytest.fail(f"{target.__name__} did not complete within 60 seconds")
    assert process.exitcode == 0


class TestDatasetConcurrency:
    """Locking behaviour of the native dataset."""

    def test_concurrent_readers_complete(self):
        """Synchronized readers finish within an external timeout."""
        _assert_completes_in_subprocess(_exercise_concurrent_readers)

    def test_concurrent_evaluator_and_mask_operations(self):
        """Independent evaluator and mask calls cannot deadlock the process."""
        _assert_completes_in_subprocess(_exercise_concurrent_evaluator_and_mask_operations)

    @pytest.mark.parametrize(
        "scenario",
        [
            pytest.param(_exercise_clean_finalizer_reentry, id="clean-finalizer"),
            pytest.param(_exercise_load_finalizer_reentry, id="load-finalizer"),
            pytest.param(_exercise_load_conversion_reentry, id="load-conversion"),
            pytest.param(_exercise_parse_conversion_reentry, id="parse-conversion"),
        ],
    )
    def test_python_reentry_completes(self, scenario):
        """Python callbacks cannot self-deadlock on the Dataset mutex."""
        _assert_completes_in_subprocess(scenario)

    def test_writer_during_conversion_retries_with_updated_annotations(self):
        """A reader retries when a writer changes its source snapshot."""
        _assert_completes_in_subprocess(_exercise_writer_during_conversion)

    def test_repeated_writer_during_conversion_returns_snapshot(self):
        _assert_completes_in_subprocess(_exercise_repeated_writer_during_conversion)

    def test_annotation_field_removed_during_conversion(self):
        """A conversion hook can remove its own field without crashing."""
        _assert_completes_in_subprocess(_exercise_annotation_field_removed_during_conversion)

    @pytest.mark.skipif(not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="requires free-threaded CPython")
    def test_concurrent_annotation_field_replacement(self):
        """A concurrent dict update cannot free a field during conversion."""
        _assert_completes_in_subprocess(_exercise_annotation_field_replacement)

    def test_unrelated_writer_does_not_invalidate_snapshot(self):
        """Retrying depends only on changes to the requested key."""
        _assert_completes_in_subprocess(_exercise_unrelated_writer_during_conversion)

    def test_native_reads_reflect_edits_to_referenced_annotation(self):
        converted_areas = []

        class Area:
            def __init__(self, value):
                self.value = value

            def __float__(self):
                converted_areas.append(self.value)
                return self.value

        dataset = _eval.Dataset()
        annotation = {"id": 1, "area": Area(10.0)}
        dataset.append_ref(1, 1, annotation)

        assert len(dataset.get_cpp_annotations(1, 1)) == 1
        annotation["area"] = Area(20.0)
        assert len(dataset.get_cpp_instances([1], [1], True)[0][0]) == 1
        assert converted_areas == [10.0, 20.0]

    def test_native_reads_include_appended_annotations(self):
        """Native reads include annotations appended after a previous read."""
        dataset = _eval.Dataset()
        dataset.append_ref(1, 1, {"id": 1, "area": 10.0, "iscrowd": 0})
        assert len(dataset.get_cpp_annotations(1, 1)) == 1

        dataset.append_batch([{"image_id": 1, "category_id": 1, "id": 2, "area": 20.0, "iscrowd": 0}], False)

        assert [annotation["id"] for annotation in dataset.get(1, 1)] == [1, 2]
        assert len(dataset.get_cpp_annotations(1, 1)) == 2

    def test_dataset_pickle_round_trip_preserves_python_and_native_data(self):
        """Dataset pickle exercises __setstate__ and preserves all contents."""
        dataset = _eval.Dataset()
        annotations = [
            {"id": 1, "area": 10.0, "iscrowd": 0},
            {"id": 2, "area": 20.0, "iscrowd": 1},
        ]
        for annotation in annotations:
            dataset.append_ref(1, 1, annotation)
        dataset.append_ref(2, 1, {"id": 3, "area": 30.0, "iscrowd": 0})

        restored = pickle.loads(pickle.dumps(dataset))

        assert len(restored) == 2
        assert restored.get(1, 1) == annotations
        assert [len(restored.get_cpp_annotations(image_id, 1)) for image_id in (1, 2)] == [2, 1]
