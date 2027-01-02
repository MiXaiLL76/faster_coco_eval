# Original work Copyright (c) Facebook, Inc. and its affiliates.
# Modified work Copyright (c) 2024 MiXaiLL76

import copy
import logging
import os
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import faster_coco_eval.faster_eval_api_cpp as _C
from faster_coco_eval.core.cocoeval import COCOeval as COCOevalBase
from faster_coco_eval.core.cocoeval import _sorted_unique_ids

logger = logging.getLogger(__name__)


def _available_cpu_count() -> int:
    """Return the logical CPU capacity available to this process."""
    process_cpu_count = getattr(os, "process_cpu_count", None)
    if callable(process_cpu_count):
        try:
            cpu_count = process_cpu_count()
        except (NotImplementedError, OSError):
            logger.debug("Unable to read the process CPU count; falling back to CPU affinity.", exc_info=True)
        else:
            if cpu_count is not None:
                return cpu_count

    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    if callable(sched_getaffinity):
        try:
            available_cpus = sched_getaffinity(0)
        except (AttributeError, NotImplementedError, OSError):
            logger.debug("Unable to read CPU affinity; falling back to the host CPU count.", exc_info=True)
            available_cpus = set()
        if available_cpus:
            return len(available_cpus)

    return os.cpu_count() or 1


class _PairIoUs(Mapping):
    """IoU matrices keyed by ``(image_id, category_id)``.

    Behaves like a dictionary holding every combination of image and
    category, but stores only the computed matrices; other combinations
    read as an empty list. Large-vocabulary datasets leave nearly all
    combinations empty.
    """

    def __init__(self, image_ids: list, category_ids: list):
        self.computed: dict = {}
        self._image_ids = dict.fromkeys(image_ids)
        self._category_ids = dict.fromkeys(category_ids)

    def __getitem__(self, pair: tuple) -> list | np.ndarray:
        if pair in self.computed:
            return self.computed[pair]
        if pair in self:
            return []
        raise KeyError(pair)

    def __contains__(self, pair: object) -> bool:
        return (
            isinstance(pair, tuple) and len(pair) == 2 and pair[0] in self._image_ids and pair[1] in self._category_ids
        )

    def __iter__(self) -> Iterator[tuple]:
        return ((image_id, category_id) for image_id in self._image_ids for category_id in self._category_ids)

    def __len__(self) -> int:
        return len(self._image_ids) * len(self._category_ids)


class COCOeval_faster(COCOevalBase):
    """This is a slightly modified version of the original COCO API, where the
    functions evaluateImg() and accumulate() are implemented in C++ to speedup
    evaluation."""

    def evaluate(self):
        """Run per image evaluation on given images and store results in
        self.evalImgs_cpp, a datastructure that isn't readable from Python but
        is used by a c++ implementation of accumulate().

        Unlike the original COCO PythonAPI, we don't populate the
        datastructure self.evalImgs because this datastructure is a
        computational bottleneck.
        """
        tic = time.time()

        p = self.params

        self.print_function(f"Evaluate annotation type *{p.iouType}*")

        p.imgIds = _sorted_unique_ids(self.cocoGt._resolve_image_ids(p.imgIds))
        if p.useCats:
            p.catIds = _sorted_unique_ids(p.catIds)
        p.maxDets = sorted(p.maxDets)
        self.params = p

        self._prepare()  # not more bottleneck!

        # loop through images, area range, max detection number
        catIds = p.catIds if p.useCats else [-1]

        if p.iouType in set(["segm", "bbox", "boundary"]):
            computeIoU = self.computeIoU
        elif "keypoints" in p.iouType:
            computeIoU = self.computeOks
        else:
            raise ValueError(f"p.iouType must be segm, bbox, boundary or keypoints. Get {p.iouType}")

        self.ious = _PairIoUs(p.imgIds, catIds)
        ious = self.ious.computed
        nonempty_iou_pairs = getattr(self, "_nonempty_iou_pairs", None)
        if nonempty_iou_pairs is None:
            pairs_to_compute = list(self.ious)
        else:
            # Sort the pairs by image, then category, without walking every combination.
            image_index = {imgId: index for index, imgId in enumerate(p.imgIds)}
            category_index = {catId: index for index, catId in enumerate(catIds)}
            pairs_to_compute = [
                (p.imgIds[i], catIds[c])
                for i, c in sorted(
                    (image_index[imgId], category_index[catId])
                    for imgId, catId in nonempty_iou_pairs
                    if imgId in image_index and catId in category_index
                )
            ]

        pair_count = len(pairs_to_compute)
        max_workers = 1
        if p.compute_rle and self.rle_iou_max_workers > 1 and pair_count > 1:
            max_workers = min(_available_cpu_count(), self.rle_iou_max_workers, pair_count)
        if max_workers > 1:
            # Each task owns a distinct result key; consuming futures in input
            # order preserves deterministic dictionary layout while the bounded
            # queue prevents one future per image/category pair.
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                iou_pairs = iter(pairs_to_compute)
                pending_ious = deque()
                for _ in range(2 * max_workers):
                    try:
                        pair = next(iou_pairs)
                    except StopIteration:
                        break
                    pending_ious.append((pair, executor.submit(computeIoU, *pair)))

                while pending_ious:
                    pair, future = pending_ious.popleft()
                    ious[pair] = future.result()
                    try:
                        next_pair = next(iou_pairs)
                    except StopIteration:
                        continue
                    pending_ious.append((next_pair, executor.submit(computeIoU, *next_pair)))
        else:
            for pair in pairs_to_compute:
                ious[pair] = computeIoU(*pair)

        # Memory optimization: pass datasets directly instead of pre-loading all instances

        self._paramsEval = copy.deepcopy(self.params)

        if self.separate_eval:
            # Call C++ implementation of self.evaluateImgs()
            # List Comp faster then map of map
            empty = []
            dense_ious = [[ious.get((imgId, catId), empty) for catId in catIds] for imgId in p.imgIds]
            self._evalImgs_cpp = _C.COCOevalEvaluateImages(
                p.areaRng,
                p.maxDets[-1],
                p.iouThrs,
                dense_ious,
                self.gt_dataset,
                self.dt_dataset,
                p.imgIds,
                p.catIds,
                bool(p.useCats),
            )
        else:
            self.eval = _C.COCOevalEvaluateAccumulate(
                self._paramsEval,
                ious,
                self.gt_dataset,
                self.dt_dataset,
                p.imgIds,
                p.catIds,
                bool(p.useCats),
            )

        toc = time.time()

        self.print_function("COCOeval_opt.evaluate() finished...")
        self.print_function(f"DONE (t={toc - tic:0.2f}s).")

    def accumulate(self):
        """Accumulate per image evaluation results and store the result in
        self.eval.

        Does not support changing parameter settings from those used by
        self.evaluate()
        """
        self.print_function("Accumulating evaluation results...")
        tic = time.time()
        if self.separate_eval:
            assert hasattr(self, "_evalImgs_cpp"), "evaluate() must be called before accmulate() is called."
            self.eval = _C.COCOevalAccumulate(self._paramsEval, self._evalImgs_cpp)

        self.matched = False
        if self.extra_calc:
            try:
                self.math_matches()
                self.matched = True
            except Exception as e:
                logger.error(f"{e} math_matches error: ", exc_info=True)

        toc = time.time()

        self.print_function("COCOeval_opt.accumulate() finished...")
        self.print_function(f"DONE (t={toc - tic:0.2f}s).")

    def math_matches(self):
        """Analyze matched detections and ground truths to assign true
        positive, false positive, and false negative flags, and update
        detection and ground truth annotations in-place.

        A ground truth can be paired with different detections at different
        IoU/OKS thresholds. Its ``dt_id`` is the detection with the highest
        IoU/OKS among those pairs; ties go to the lower detection id.
        Likewise, a detection's ``gt_id`` and ``iou`` come from its highest
        IoU/OKS pair, with ties going to the lower ground truth id.

        Returns:
            None
        """
        # The annotation dictionaries are shared across evaluations, so derived
        # match flags must be removed before classifying the current result.
        for anns in (self.cocoDt.anns.values(), self.cocoGt.anns.values()):
            for ann in anns:
                for key in ("tp", "fp", "fn", "gt_id", "dt_id", "iou"):
                    ann.pop(key, None)

        pairs = [(iou, *map(int, dt_gt.split("_", 1))) for dt_gt, iou in self.eval["matched"].items()]
        pairs.sort(key=lambda pair: (-pair[0], pair[1], pair[2]))

        # Apply the pairs from worst to best, so the best one is written last.
        for iou, dt_id, gt_id in reversed(pairs):
            _gt_ann = self.cocoGt.anns[gt_id]
            _dt_ann = self.cocoDt.anns[dt_id]

            _dt_ann["tp"] = True
            _dt_ann["gt_id"] = gt_id
            _dt_ann["iou"] = iou
            _gt_ann["dt_id"] = dt_id

        for dt_id in self.cocoDt.anns.keys():
            if self.cocoDt.anns[dt_id].get("gt_id") is None:
                self.cocoDt.anns[dt_id]["fp"] = True

        for gt_id in self.cocoGt.anns.keys():
            if self.cocoGt.anns[gt_id].get("dt_id") is None:
                self.cocoGt.anns[gt_id]["fn"] = True

    def compute_mIoU(self) -> float:
        """Compute the mean Intersection over Union (mIoU) metric.

        Returns:
            float: Mean IoU across all matched detections and ground truths.
        """
        matched = self.eval.get("matched")
        if matched is None:
            raise RuntimeError("Matching data is unavailable; run the evaluation and accumulation pipeline first")
        if not matched:
            return 0.0
        return sum(matched.values()) / len(matched)

    def compute_mAUC(self) -> float:
        """Compute mean PR-curve area at the first IoU threshold and largest
        detection limit.

        Returns:
            float: Mean AUC across category and area pairs with eligible ground truth.
        """
        if "counts" not in self.eval or "precision" not in self.eval:
            raise RuntimeError("Accumulation results are unavailable; call evaluate() and accumulate() first")

        aucs = []

        # K - category
        # A - area_range
        for K in range(self.eval["counts"][2]):
            for A in range(self.eval["counts"][3]):
                precision_list = self.eval["precision"][0, :, K, A, -1]
                # Accumulation leaves the entire curve at -1 when there is no eligible ground truth.
                if precision_list.size and precision_list[0] >= 0:
                    aucs.append(COCOeval_faster.calc_auc(self.params.recThrs, precision_list))

        if len(aucs):
            return sum(aucs) / len(aucs)
        else:
            return 0.0

    def summarize(self):
        """Summarize and finalize the statistics of the evaluation.

        Returns:
            None
        """
        super().summarize()

        if self.matched:
            self.all_stats = np.append(self.all_stats, self.compute_mIoU())
            self.all_stats = np.append(self.all_stats, self.compute_mAUC())

    def run(self):
        """Wrapper function which runs the evaluation.

        Calls evaluate(), accumulate(), and summarize() in sequence.

        Returns:
            None
        """
        self.evaluate()
        self.accumulate()
        self.summarize()

    @property
    def extended_metrics(self):
        """Computes extended evaluation metrics for object detection results.

        Calculates per-class and overall (macro) metrics such as mean average precision (mAP) at IoU thresholds,
        precision, recall, and F1-score. Results are computed using evaluation results stored in the object.
        For each class, if categories are used, metrics are reported separately and for the overall dataset.

        Returns:
            dict: A dictionary with the following keys:
                - 'class_map' (list of dict): List of per-class and overall metrics, each as a dictionary containing:
                    - 'class' (str): Class name or "all" for macro metrics.
                    - 'map@50:95' (float): Mean average precision at IoU 0.50:0.95.
                    - 'map@50' (float): Mean average precision at IoU 0.50.
                    - 'precision' (float): Macro-averaged precision.
                    - 'recall' (float): Macro-averaged recall.
                - 'map' (float): Overall mean average precision at IoU 0.50.
                - 'precision' (float): Macro-averaged precision for the best F1-score.
                - 'recall' (float): Macro-averaged recall for the best F1-score.

        Notes:
            - Uses COCO-style evaluation results (precision and scores arrays).
            - Filters out classes with NaN results in any metric.
            - The best F1-score across confidence thresholds is used to select macro precision and recall.
            - Precision and recall use non-ignored detections at IoU 0.50, the first area range and the
              largest detection limit. With useCats disabled, the evaluation pools all selected categories.
        """
        iou50_idx, raw_scores = self.eval["_scores_at_50"]
        if iou50_idx < 0:
            raise ValueError(
                "extended_metrics requires IoU threshold 0.50, "
                f"but it is not present in params.iouThrs={np.asarray(self.params.iouThrs).tolist()}."
            )
        area_idx, maxdet_idx = 0, -1
        P = self.eval["precision"]

        # The public matched pairs combine all IoUs and area ranges. A lower-scoring
        # duplicate may match at a stricter IoU even though it is a false positive at 0.50.
        # Native accumulation retains the actual TP/FP scores in descending order.
        class_scores = {k: (n_gt, tp[::-1], fp[::-1]) for k, (n_gt, tp, fp) in enumerate(raw_scores) if n_gt}
        score_arrays = [scores for _, tp, fp in class_scores.values() for scores in (tp, fp) if scores.size]
        best_class_metrics = {}
        macro_precision = macro_recall = 0.0
        if score_arrays:
            # Ascending thresholds keep ties inclusive, with equal scores entering together.
            thresholds = np.unique(np.concatenate(score_arrays))
            f1_sum = np.zeros_like(thresholds)
            for n_gt, tp_scores, fp_scores in class_scores.values():
                tp = tp_scores.size - np.searchsorted(tp_scores, thresholds)
                fp = fp_scores.size - np.searchsorted(fp_scores, thresholds)
                f1_sum += 2 * tp / (n_gt + tp + fp)

            best_threshold = thresholds[f1_sum.argmax()]
            for k, (n_gt, tp_scores, fp_scores) in class_scores.items():
                tp = int(tp_scores.size - np.searchsorted(tp_scores, best_threshold))
                fp = int(fp_scores.size - np.searchsorted(fp_scores, best_threshold))
                precision = tp / (tp + fp) if tp + fp else 0.0
                recall = tp / n_gt
                best_class_metrics[k] = {"precision": precision, "recall": recall}
                macro_precision += precision
                macro_recall += recall
            macro_precision /= len(class_scores)
            macro_recall /= len(class_scores)
        else:
            best_class_metrics = {k: {"precision": 0.0, "recall": 0.0} for k in class_scores}

        per_class = []
        if self.params.useCats:
            # Map category IDs to names
            cat_ids = self.params.catIds
            cat_id_to_name = {c["id"]: c["name"] for c in self.cocoGt.loadCats(cat_ids)}
            for k, cid in enumerate(cat_ids):
                # AP per category (unchanged: uses interpolated P for mAP, which is correct)
                p_slice = P[:, :, k, area_idx, maxdet_idx]
                valid = p_slice > -1
                ap_50_95 = float(p_slice[valid].mean()) if valid.any() else float("nan")
                ap_50 = (
                    float(p_slice[iou50_idx][p_slice[iou50_idx] > -1].mean())
                    if (p_slice[iou50_idx] > -1).any()
                    else float("nan")
                )

                class_m = best_class_metrics.get(k, {})
                pc = class_m.get("precision", float("nan"))
                rc = class_m.get("recall", float("nan"))

                # Filter out dataset class if any metric is NaN
                if np.isnan(ap_50_95) or np.isnan(ap_50) or np.isnan(pc) or np.isnan(rc):
                    continue

                per_class.append({
                    "class": cat_id_to_name[int(cid)],
                    "map@50:95": ap_50_95,
                    "map@50": ap_50,
                    "precision": pc,
                    "recall": rc,
                })

        # Add metrics for all classes combined
        per_class.append({
            "class": "all",
            "map@50:95": self.stats_as_dict["AP_all"],
            "map@50": self.stats_as_dict["AP_50"],
            "precision": macro_precision,
            "recall": macro_recall,
        })

        return {
            "class_map": per_class,
            "map": self.stats_as_dict["AP_50"],
            "precision": macro_precision,
            "recall": macro_recall,
        }

    @property
    def stats_as_dict(self):
        """Return the evaluation statistics as a dictionary with descriptive
        labels.

        Returns:
            dict[str, float]: Dictionary mapping metric names to their values.

        Custom maximum-detection counts use ``AR_<maxDets>`` labels. The
        historical default and LVIS labels remain unchanged for compatibility.
        """
        if self.params.iouType in set(["segm", "bbox", "boundary"]):
            p = self.params
            AP_labels = [f"AP_{label}" for label in p.areaRngLbl if label != "all"]
            AR_labels = [f"AR_{label}" for label in p.areaRngLbl if label != "all"]
            if self.lvis_style:
                # LVIS has a legacy three-slot AR layout independent of maxDets.
                ar_max_labels = ["AR_all", "AR_second", "AR_third"]
                if len(p.maxDets) > len(ar_max_labels):
                    ar_max_labels += [f"AR_{max_dets}" for max_dets in p.maxDets[3:]]
            elif p.maxDets == [1, 10, 100]:
                ar_max_labels = ["AR_all", "AR_second", "AR_third"]
            else:
                ar_max_labels = [f"AR_{max_dets}" for max_dets in p.maxDets]
            labels = ["AP_all", "AP_50", "AP_75"]
            labels += AP_labels
            labels += ar_max_labels
            labels += AR_labels
            labels += [
                "AR_50",
                "AR_75",
            ]

            if self.lvis_style:
                labels += ["APr", "APc", "APf"]

        elif self.params.iouType == "keypoints":
            labels = [
                "AP_all",
                "AP_50",
                "AP_75",
                "AP_medium",
                "AP_large",
                "AR_all",
                "AR_50",
                "AR_75",
                "AR_medium",
                "AR_large",
            ]
        elif self.params.iouType == "keypoints_crowd":
            labels = [
                "AP_all",
                "AP_50",
                "AP_75",
                "AR_all",
                "AR_50",
                "AR_75",
                "AP_easy",
                "AP_medium",
                "AP_hard",
            ]
        else:
            raise ValueError(f"iouType must be bbox, segm, boundary or keypoints. Get {self.params.iouType}")

        if self.matched:
            labels += [
                "mIoU",
                "mAUC_" + str(int(self.params.iouThrs[0] * 100)),
            ]

        return {_label: float(self.all_stats[i]) for i, _label in enumerate(labels)}

    @staticmethod
    def calc_auc(
        recall_list: list[float] | np.ndarray,
        precision_list: list[float] | np.ndarray,
        method: str = "c++",
    ):
        """Calculate area under precision recall curve.

        Args:
            recall_list (Union[List[float], np.ndarray]): List or array of recall values.
            precision_list (Union[List[float], np.ndarray]): List or array of precision values.
            method (str, optional): Method to calculate auc. Defaults to "c++".

        Returns:
            float: Area under precision recall curve.
        """
        # https://towardsdatascience.com/how-to-efficiently-implement-area-under-precision-recall-curve-pr-auc-a85872fd7f14
        if method == "c++":
            return round(_C.calc_auc(recall_list, precision_list), 15)
        else:
            mrec = np.asarray(recall_list).copy()
            mpre = np.asarray(precision_list).copy()

            for i in range(mpre.size - 1, 0, -1):
                mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

            i = np.where(mrec[1:] != mrec[:-1])[0]
            return np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])


# Reassignment, for smooth operation of pycocotools replacement
class COCOeval(COCOeval_faster):
    @property
    def print_function(self):
        """Return the print function.

        Returns:
            Callable: The built-in print function.
        """
        return getattr(self, "_compat_print_function", print)

    @print_function.setter
    def print_function(self, value: Callable):
        """Store a compatibility print function for temporary reassignment."""
        self._compat_print_function = value
