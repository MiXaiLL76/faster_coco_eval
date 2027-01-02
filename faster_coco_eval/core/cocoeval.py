# Original work Copyright (c) Piotr Dollar and Tsung-Yi Lin, 2014.
# Modified work Copyright (c) 2024 MiXaiLL76

import logging
import math
import os
from collections import defaultdict
from collections.abc import Callable, Iterable
from operator import itemgetter
from typing import Literal

import numpy as np

import faster_coco_eval.faster_eval_api_cpp as _C
from faster_coco_eval.core import mask as maskUtils
from faster_coco_eval.core.coco import COCO, ImageId, _image_id
from faster_coco_eval.version import __author__, __version__

iouTypeT = Literal["segm", "bbox", "keypoints", "keypoints_crowd", "boundary"]

logger = logging.getLogger(__name__)


def _sorted_unique_ids(ids: Iterable[ImageId]) -> list[ImageId]:
    """Deduplicate IDs without array coercion, ordering numbers before text."""
    return sorted({_image_id(value) for value in ids}, key=lambda value: (isinstance(value, str), value))


class COCOeval:
    def __init__(
        self,
        cocoGt: COCO | None = None,
        cocoDt: COCO | None = None,
        iouType: iouTypeT = "segm",
        ranges: dict | None = None,
        print_function: Callable = logger.info,
        extra_calc: bool = False,
        kpt_oks_sigmas: list[float] | None = None,
        use_area: bool | None = True,
        lvis_style: bool = False,
        separate_eval: bool = False,
        boundary_dilation_ratio: float = 0.02,
        boundary_cpu_count: int = min(os.cpu_count() or 1, 4),
        rle_iou_max_workers: int = 8,
    ):
        """Initialize CocoEval using coco APIs for gt and dt.

        Args:
            cocoGt (Optional[COCO]): Object with ground truth annotations.
            cocoDt (Optional[COCO]): Object with detection annotations.
            iouType (iouTypeT): Type of the intersection over union, defaults to "segm".
            ranges (Optional[dict]): Dictionary of area ranges, defaults to predefined ranges when omitted.
            print_function (Callable): Function to print output, defaults to logger.info.
            extra_calc (bool): Whether to perform extra calculations, defaults to False.
                With this option enabled, evaluation writes match results into
                COCO annotations. Use separate COCO objects for concurrent evaluations.
            kpt_oks_sigmas (Optional[List[float]]): List of sigmas for keypoint evaluation, defaults to None.
            use_area (Optional[bool]): If gt annotations (eg. CrowdPose) do not have 'area', set use_area=False.
            lvis_style (bool): Use LVIS evaluation with a default limit of 300 detections per image.
            separate_eval (bool): Whether to perform separate evaluation, defaults to False.
            boundary_dilation_ratio (float): Ratio for boundary dilation, defaults to 0.02.
            boundary_cpu_count (int): Number of CPUs for boundary computation, defaults to min(os.cpu_count() or 1, 4).
            rle_iou_max_workers (int): Maximum worker threads for RLE IoU computation, defaults to 8.
        """
        if isinstance(rle_iou_max_workers, bool) or not isinstance(rle_iou_max_workers, int) or rle_iou_max_workers < 1:
            raise ValueError("rle_iou_max_workers must be a positive integer")

        if ranges is None:
            ranges = {
                "small": [0, 32**2],
                "medium": [32**2, 96**2],
                "large": [96**2, 1e5**2],
            }

        self.cocoGt: COCO = cocoGt  # ground truth COCO API
        self.cocoDt: COCO = cocoDt  # detections COCO API
        self.evalImgs = defaultdict(list)  # per-image per-category evaluation results [KxAxI] elements
        self.eval: dict = {}  # accumulated evaluation results
        self.params = Params(iouType=iouType, kpt_sigmas=kpt_oks_sigmas, ranges=ranges)  # parameters
        self._paramsEval: dict = {}  # parameters for evaluation
        self.stats: list = []  # result summarization
        self.ious: dict = {}  # ious between all gts and dts

        self.extra_calc = extra_calc
        self.matched = False
        self.lvis_style = lvis_style
        self.separate_eval = separate_eval
        self.boundary_dilation_ratio = boundary_dilation_ratio
        self.boundary_cpu_count = boundary_cpu_count
        self.rle_iou_max_workers = rle_iou_max_workers
        self.use_area = use_area

        if iouType == "keypoints" and self.lvis_style:
            logger.warning("lvis_style not supported for keypoint evaluation")
            self.lvis_style = False
        if self.lvis_style and iouType in {"bbox", "segm", "boundary"}:
            self.params.maxDets = [300]

        if self.cocoGt is not None:
            self.params.imgIds = _sorted_unique_ids(self.cocoGt.getImgIds())
            self.params.catIds = _sorted_unique_ids(self.cocoGt.getCatIds())

            if iouType == "keypoints":
                self.params.catIds = _sorted_unique_ids(self.cocoGt.cat_img_map)

        self._print_function = print_function  # output print function

        if self.cocoDt is not None:
            if self.print_function == print:
                self.cocoDt.print_function = self.print_function

        if self.cocoGt is not None:
            if self.print_function == print:
                self.cocoGt.print_function = self.print_function

        self.dt_dataset = _C.Dataset()
        self.gt_dataset = _C.Dataset()

    @property
    def print_function(self) -> Callable:
        """
        Returns:
            Callable: The function used for printing/logging.
        """
        return self._print_function

    @print_function.setter
    def print_function(self, value: Callable):
        """Set the print function.

        Args:
            value (Callable): The new print function.
        """
        self._print_function = value

    def _is_ignored(self, gt: dict) -> bool:
        """Check whether COCO leaves a ground truth out of the evaluation.

        Args:
            gt (dict): Ground truth annotation.

        Returns:
            bool: True for crowd regions and, in keypoint evaluation, for objects without labeled keypoints.
        """
        # pycocotools gives iscrowd precedence over a dataset-provided ignore flag.
        if int(gt.get("iscrowd", 0)):
            return True
        return "keypoints" in self.params.iouType and gt.get("num_keypoints", 0) == 0

    def _prepare(self):
        """Prepare self.gt_dataset and self.dt_dataset for evaluation based on
        params.

        Populates datasets with annotations, computes RLEs and
        boundaries, and applies LVIS filtering if necessary.
        """
        p = self.params

        # cleanup before create new
        self.gt_dataset.clean()
        self.dt_dataset.clean()

        cat_ids = p.catIds if p.catIds else None

        # getAnns avoids the annotation -> id -> annotation round trip that
        # loadAnns(getAnnIds(...)) performs; selection and order are identical.
        gts = [dict(ann) for ann in self.cocoGt.getAnns(imgIds=p.imgIds, catIds=cat_ids)]
        if self.lvis_style and p.iouType in {"bbox", "segm", "boundary"}:
            # LVIS caps detections across all categories before filtering by category.
            if not p.maxDets or any(limit < 0 for limit in p.maxDets):
                raise ValueError("LVIS maxDets must contain at least one value and all values must be non-negative.")
            max_dets = p.maxDets[-1]
            dts = []
            for img_id in p.imgIds:
                detections = self.cocoDt.img_ann_map.get(img_id, ())
                if any(math.isnan(dt["score"]) for dt in detections):
                    raise ValueError("Detection scores must not be NaN.")
                if len(detections) > max_dets:
                    detections = sorted(detections, key=itemgetter("score"), reverse=True)[:max_dets]
                dts.extend(detections)
            if cat_ids:
                selected = set(cat_ids)
                dts = [dt for dt in dts if dt["category_id"] in selected]
        else:
            dts = self.cocoDt.getAnns(imgIds=p.imgIds, catIds=cat_ids)
        if self.lvis_style or p.compute_rle:
            dts = [dict(ann) for ann in dts]

        for gt in gts:
            gt["ignore"] = self._is_ignored(gt)

        img_pl = defaultdict(set)  # per image list of categories present in image
        img_nl = {}  # per image map of categories not present in image

        if self.lvis_style:
            img_data = self.cocoGt.load_imgs(ids=p.imgIds)
            img_nl = {d["id"]: d.get("neg_category_ids", []) for d in img_data}
            for ann in gts:
                img_pl[ann["image_id"]].add(ann["category_id"])
            self.img_nel = {d["id"]: d.get("not_exhaustive_category_ids", []) for d in img_data}
            self.freq_groups = self._prepare_freq_group()

        img_sizes = defaultdict(tuple)

        def get_img_size_by_id(image_id: ImageId, dataset: COCO) -> tuple:
            """Get image size by image id.

            Args:
                image_id (ImageId): Image ID.
                dataset (COCO): COCO dataset.

            Returns:
                tuple: (height, width)
            """
            if img_sizes.get(image_id) is None:
                t = dataset.imgs[image_id]
                img_sizes[image_id] = t["height"], t["width"]

        for gt in gts:
            if p.compute_rle:
                get_img_size_by_id(gt["image_id"], self.cocoGt)

        maskUtils.calculateRleForAllAnnotations(
            gts,
            img_sizes,
            p.compute_rle,
            p.compute_boundary,
            self.boundary_dilation_ratio,
            self.boundary_cpu_count,
        )

        # One native call instead of one per annotation; the returned set is the
        # (image_id, category_id) pairs the per-annotation loop used to collect.
        gt_pairs = self.gt_dataset.append_batch(gts, False)

        for dt in dts:
            img_id, cat_id = dt["image_id"], dt["category_id"]
            if self.lvis_style:
                if cat_id not in img_nl.get(img_id, []) and cat_id not in img_pl[img_id]:
                    dt["drop"] = True
                    continue

                dt["lvis_mark"] = dt["category_id"] in self.img_nel[dt["image_id"]]

            if p.compute_rle:
                get_img_size_by_id(dt["image_id"], self.cocoDt)

        if self.lvis_style and p.compute_rle:
            # Dropped detections may have no entry in img_sizes.
            dts = [dt for dt in dts if not dt.get("drop", False)]

        maskUtils.calculateRleForAllAnnotations(
            dts,
            img_sizes,
            p.compute_rle,
            p.compute_boundary,
            self.boundary_dilation_ratio,
            self.boundary_cpu_count,
        )

        dt_pairs = self.dt_dataset.append_batch(dts, True)

        if p.useCats:
            self._nonempty_iou_pairs = gt_pairs & dt_pairs
        else:
            gt_image_ids = {image_id for image_id, _ in gt_pairs}
            dt_image_ids = {image_id for image_id, _ in dt_pairs}
            self._nonempty_iou_pairs = {(image_id, -1) for image_id in gt_image_ids & dt_image_ids}

    def _prepare_freq_group(self) -> list:
        """Prepare frequency group for LVIS evaluation.

        Returns:
            list: Frequency groups, grouping category indices by frequency label.
        """
        p = self.params
        freq_groups = [[] for _ in p.img_count_lbl]
        cat_data = self.cocoGt.load_cats(p.cat_ids)
        for idx, _cat_data in enumerate(cat_data):
            frequency = _cat_data["frequency"]
            freq_groups[p.img_count_lbl.index(frequency)].append(idx)
        return freq_groups

    def computeIoU(self, imgId: ImageId, catId: int) -> list[float] | np.ndarray:
        """Compute IoU between ground truth and detection for a given image and
        category.

        Args:
            imgId (ImageId): Image ID.
            catId (int): Category ID.

        Returns:
            Union[List[float], np.ndarray]: IoUs between gt and dt for the given image and category.
        """
        p = self.params

        gt = self.gt_dataset.get_instances([imgId], [catId] if p.useCats else p.catIds, bool(p.useCats))[0][
            0
        ]  # 1 imgId  1 catId

        dt = self.dt_dataset.get_instances([imgId], [catId] if p.useCats else p.catIds, bool(p.useCats))[0][
            0
        ]  # 1 imgId  1 catId

        if len(gt) == 0 or len(dt) == 0:
            return []

        inds = np.argsort([-d["score"] for d in dt], kind="mergesort")
        dt = [dt[i] for i in inds]
        if len(dt) > p.maxDets[-1]:
            dt = dt[0 : p.maxDets[-1]]

        if p.compute_rle:
            g = [g["rle"] for g in gt]
            d = [d["rle"] for d in dt]
        elif p.iouType == "bbox":
            g = [g["bbox"] for g in gt]
            d = [d["bbox"] for d in dt]
        else:
            raise ValueError(f"p.iouType must be bbox or segm or boundary. Get {p.iouType}")

        iscrowd = [int(o.get("iscrowd", 0)) for o in gt]
        # compute iou between each dt and gt region
        ious = maskUtils.iou(d, g, iscrowd)

        if p.compute_boundary:
            g_b = [g["boundary"] for g in gt]
            d_b = [d["boundary"] for d in dt]

            # compute iou between each dt and gt region boundary
            boundary_ious = maskUtils.iou(d_b, g_b, iscrowd)

            # combine mask and boundary iou
            boundary_ious = np.array(boundary_ious)
            non_crowd = ~np.asarray(iscrowd, dtype=bool)
            if non_crowd.any():
                ious[:, non_crowd] = np.minimum(ious[:, non_crowd], boundary_ious[:, non_crowd])

        return ious

    def computeOks(self, imgId: ImageId, catId: int) -> list[float] | np.ndarray:
        """Compute OKS between ground truth and detection for a given image and
        category.

        Args:
            imgId (ImageId): Image ID.
            catId (int): Category ID.

        Returns:
            np.ndarray: OKS between gt and dt for the given image and category.
        """
        p = self.params
        # dimention here should be Nxm
        # With useCats=0 the evaluator passes catId=-1 and pools every category, as computeIoU does.
        gts = self.gt_dataset.get_instances([imgId], [catId] if p.useCats else p.catIds, bool(p.useCats))[0][0]
        dts = self.dt_dataset.get_instances([imgId], [catId] if p.useCats else p.catIds, bool(p.useCats))[0][0]

        inds = np.argsort([-d["score"] for d in dts], kind="mergesort")
        dts = [dts[i] for i in inds]
        if len(dts) > p.maxDets[-1]:
            dts = dts[0 : p.maxDets[-1]]
        if len(gts) == 0 or len(dts) == 0:
            return []
        ious = np.zeros((len(dts), len(gts)))
        sigmas = p.kpt_oks_sigmas
        vars = (sigmas * 2) ** 2
        # Load each detection once so every ground truth can operate on the
        # same (detections, keypoints) arrays instead of rebuilding them.
        detection_keypoints = np.asarray([dt["keypoints"] for dt in dts])
        xd = detection_keypoints[:, 0::3]
        yd = detection_keypoints[:, 1::3]
        # compute oks between each detection and ground truth object
        for j, gt in enumerate(gts):
            # create bounds for ignore regions(double the gt bbox)
            g = np.array(gt["keypoints"])
            xg = g[0::3]
            yg = g[1::3]
            vg = g[2::3]
            k1 = np.count_nonzero(vg > 0)
            bb = gt["bbox"]
            x0 = bb[0] - bb[2]
            x1 = bb[0] + bb[2] * 2
            y0 = bb[1] - bb[3]
            y1 = bb[1] + bb[3] * 2
            if k1 > 0:
                # Keep the visible-keypoint mask as columns for every
                # detection row so the per-keypoint reduction is unchanged.
                dx = xd - xg
                dy = yd - yg
            else:
                z = np.zeros_like(xd)
                dx = np.max((z, x0 - xd), axis=0) + np.max((z, xd - x1), axis=0)
                dy = np.max((z, y0 - yd), axis=0) + np.max((z, yd - y1), axis=0)

            if self.use_area:
                e = (dx**2 + dy**2) / vars / (gt["area"] + np.spacing(1)) / 2
            else:
                tmparea = gt["bbox"][3] * gt["bbox"][2] * 0.53
                e = (dx**2 + dy**2) / vars / (tmparea + np.spacing(1)) / 2

            if k1 > 0:
                e = e[:, vg > 0]
            # Retain the baseline's one-dimensional reduction order so this
            # vectorized path remains bit-identical to the public evaluator.
            ious[:, j] = [np.sum(row) / row.shape[0] for row in np.exp(-e)]
        return ious

    def evaluateImg(self, imgId, catId, aRng, maxDet):
        """Deprecated. Use COCOeval_faster.evaluateImg instead.

        Args:
            imgId: Image ID.
            catId: Category ID.
            aRng: Area range.
            maxDet: Maximum detections.

        Raises:
            DeprecationWarning: Always.
        """
        raise DeprecationWarning("COCOeval.evaluateImg deprecated! Use COCOeval_faster.evaluateImg instead.")

    def accumulate(self, p=None):
        """Deprecated. Use COCOeval_faster.accumulate instead.

        Args:
            p: Unused.

        Raises:
            DeprecationWarning: Always.
        """
        raise DeprecationWarning("COCOeval.accumulate deprecated! Use COCOeval_faster.accumulate instead.")

    def evaluate(self):
        """Deprecated. Use COCOeval_faster.evaluate instead.

        Raises:
            DeprecationWarning: Always.
        """
        raise DeprecationWarning("COCOeval.evaluate deprecated! Use COCOeval_faster.evaluate instead.")

    def _summarize(
        self,
        ap=1,
        iouThr=None,
        areaRng="all",
        maxDets=100,
        freq_group_idx=None,
        catIds=None,
    ):
        """Summarize evaluation results.

        Args:
            ap (int): 1 for average precision, 0 for average recall.
            iouThr (float, optional): Specific IoU threshold.
            areaRng (str): Area range label.
            maxDets (int): Maximum detections.
            freq_group_idx (int, optional): Frequency group index (for LVIS).
            catIds (list, optional): Category IDs to summarize.

        Returns:
            float: Summary metric.
        """
        p = self.params
        iStr = " {:<18} {} @[ IoU={:<9} | area={:>6s} | maxDets={:>3d} {}] = {:0.3f}"

        freq_str = "catIds={:>3s}".format("all") if self.lvis_style else ""

        titleStr = "Average Precision" if ap == 1 else "Average Recall"
        typeStr = "(AP)" if ap == 1 else "(AR)"
        iouStr = f"{p.iouThrs[0]:0.2f}:{p.iouThrs[-1]:0.2f}" if iouThr is None else f"{iouThr:0.2f}"

        if catIds is not None:
            freq_str = f"catIds=={str(catIds):>3s}"

        if self.lvis_style and (freq_group_idx is not None):
            catIds = self.freq_groups[freq_group_idx]
            freq_str = f"catIds={p.imgCountLbl[freq_group_idx]:>3s}"

        aind = p.areaRngLbl.index(areaRng)
        mind = p.maxDets.index(maxDets)

        if ap == 1:
            # dimension of precision: [TxRxKxAxM]
            s = self.eval["precision"]
            # IoU
            if iouThr is not None:
                t = np.where(iouThr == p.iouThrs)[0]
                s = s[t]
            if catIds is not None:
                s = s[:, :, catIds, aind, mind]
            else:
                s = s[:, :, :, aind, mind]
        else:
            # dimension of recall: [TxKxAxM]
            s = self.eval["recall"]
            if iouThr is not None:
                t = np.where(iouThr == p.iouThrs)[0]
                s = s[t]
            if catIds is not None:
                s = s[:, catIds, aind, mind]
            else:
                s = s[:, :, aind, mind]

        if len(s[s > -1]) == 0:
            mean_s = -1
        else:
            mean_s = np.mean(s[s > -1])
        self.print_function(
            iStr.format(
                titleStr,
                typeStr,
                iouStr,
                areaRng,
                maxDets,
                freq_str,
                mean_s,
            )
        )
        return mean_s

    def summarize(self):
        """Compute and display summary metrics for evaluation results. After
        calling this method, self.all_stats will contain the **full results**
        including all metrics while self.stats contains a subset of the most
        commonly used metrics.

        The summary layout adapts to the configured area ranges and maximum
        detection counts. ``stats`` contains the metrics before the IoU-specific
        recall summaries, while ``all_stats`` contains every generated metric.
        """

        def _summarizeDets():
            """Summarize detection metrics.

            Returns:
                np.ndarray: Array of summary statistics.
            """
            nb_rngs = len(self.params.areaRngLbl) - 1  # exclude 'all'
            num_max_dets = len(self.params.maxDets)
            if self.lvis_style:
                # LVIS consumers historically expect three AR slots even with one maxDets value.
                num_max_dets = max(num_max_dets, 3)
            base_count = 2 * nb_rngs + num_max_dets + 5
            stats = np.zeros((base_count + (3 if self.lvis_style else 0),))

            # Add AP global metrics
            stats[0] = self._summarize(1, maxDets=self.params.maxDets[-1])  # AP_all
            stats[1] = self._summarize(1, iouThr=0.5, maxDets=self.params.maxDets[-1])  # AP_50
            stats[2] = self._summarize(1, iouThr=0.75, maxDets=self.params.maxDets[-1])  # AP_75

            # Add AP metrics for each area range (AP_*label*)
            for idx, label in enumerate(self.params.areaRngLbl[1:]):  # exclude 'all'
                stats[3 + idx] = self._summarize(1, areaRng=label, maxDets=self.params.maxDets[-1])

            # Add lvis style metrics if necessary
            if self.lvis_style:
                stats[base_count] = self._summarize(1, maxDets=self.params.maxDets[-1], freq_group_idx=0)  # APr
                stats[base_count + 1] = self._summarize(1, maxDets=self.params.maxDets[-1], freq_group_idx=1)  # APc
                stats[base_count + 2] = self._summarize(1, maxDets=self.params.maxDets[-1], freq_group_idx=2)  # APf

            # Add AR metrics for every configured maximum detection count.
            ar_start = 3 + nb_rngs
            for idx, max_dets in enumerate(self.params.maxDets):
                stats[ar_start + idx] = self._summarize(0, maxDets=max_dets)

            # Add AR metrics for each area range (AR_*label*)
            ar_area_start = ar_start + num_max_dets
            for idx, label in enumerate(self.params.areaRngLbl[1:]):  # exclude 'all'
                stats[ar_area_start + idx] = self._summarize(0, areaRng=label, maxDets=self.params.maxDets[-1])

            # Add AR at IoU thresholds 0.5 and 0.75
            ar_threshold_start = ar_area_start + nb_rngs
            stats[ar_threshold_start] = self._summarize(0, iouThr=0.5, maxDets=self.params.maxDets[-1])  # AR_50
            stats[ar_threshold_start + 1] = self._summarize(0, iouThr=0.75, maxDets=self.params.maxDets[-1])  # AR_75

            return stats

        def _summarizeKps():
            """Summarize keypoints metrics.

            Returns:
                np.ndarray: Array of summary statistics.
            """
            stats = np.zeros((10,))
            stats[0] = self._summarize(1, maxDets=self.params.maxDets[-1])  # AP_all
            stats[1] = self._summarize(1, maxDets=self.params.maxDets[-1], iouThr=0.5)  # AP_50
            stats[2] = self._summarize(1, maxDets=self.params.maxDets[-1], iouThr=0.75)  # AP_75
            stats[3] = self._summarize(1, maxDets=self.params.maxDets[-1], areaRng="medium")  # AP_medium
            stats[4] = self._summarize(1, maxDets=self.params.maxDets[-1], areaRng="large")  # AP_large
            stats[5] = self._summarize(0, maxDets=self.params.maxDets[-1])  # AR_all
            stats[6] = self._summarize(0, maxDets=self.params.maxDets[-1], iouThr=0.5)  # AR_50
            stats[7] = self._summarize(0, maxDets=self.params.maxDets[-1], iouThr=0.75)  # AR_75
            stats[8] = self._summarize(0, maxDets=self.params.maxDets[-1], areaRng="medium")  # AR_medium
            stats[9] = self._summarize(0, maxDets=self.params.maxDets[-1], areaRng="large")  # AR_large
            return stats

        def _summarizeKps_crowd():
            """Summarize keypoints metrics for crowd setting.

            Returns:
                np.ndarray: Array of summary statistics.
            """
            stats = np.zeros((9,))
            stats[0] = self._summarize(1, maxDets=self.params.maxDets[-1])  # AP_all
            stats[1] = self._summarize(1, maxDets=self.params.maxDets[-1], iouThr=0.5)  # AP_50
            stats[2] = self._summarize(1, maxDets=self.params.maxDets[-1], iouThr=0.75)  # AP_75
            stats[3] = self._summarize(0, maxDets=self.params.maxDets[-1])  # AR_all
            stats[4] = self._summarize(0, maxDets=self.params.maxDets[-1], iouThr=0.5)  # AR_50
            stats[5] = self._summarize(0, maxDets=self.params.maxDets[-1], iouThr=0.75)  # AR_75
            type_result = self.get_type_result(first=0.2, second=0.8)

            p = self.params
            iStr = " {:<18} {} @[ IoU={:<9} | type={:>6s} | maxDets={:>3d} ] = {:0.3f}"
            titleStr = "Average Precision"
            typeStr = "(AP)"
            iouStr = f"{p.iouThrs[0]:0.2f}:{p.iouThrs[-1]:0.2f}"
            self.print_function(iStr.format(titleStr, typeStr, iouStr, "easy", self.params.maxDets[-1], type_result[0]))
            self.print_function(
                iStr.format(titleStr, typeStr, iouStr, "medium", self.params.maxDets[-1], type_result[1])
            )
            self.print_function(iStr.format(titleStr, typeStr, iouStr, "hard", self.params.maxDets[-1], type_result[2]))
            stats[6] = type_result[0]  # AP_easy
            stats[7] = type_result[1]  # AP_medium
            stats[8] = type_result[2]  # AP_hard

            return stats

        if not self.eval:
            raise Exception("Please run accumulate() first")

        iouType = self.params.iouType

        if iouType in set(["segm", "bbox", "boundary"]):
            summarize = _summarizeDets
        elif iouType == "keypoints":
            summarize = _summarizeKps
        elif iouType == "keypoints_crowd":
            summarize = _summarizeKps_crowd
        else:
            raise ValueError(f"iouType must be bbox, segm, boundary or keypoints or keypoints_crowd. Get {iouType}")

        self.all_stats = summarize()
        if iouType in set(["segm", "bbox", "boundary"]):
            num_area_ranges = len(self.params.areaRngLbl) - 1
            num_max_dets = len(self.params.maxDets)
            if self.lvis_style:
                num_max_dets = max(num_max_dets, 3)
            stats_window = 3 + 2 * num_area_ranges + num_max_dets
        else:
            stats_window = 12
        self.stats = self.all_stats[:stats_window]

    def get_type_result(self, first: float = 0.01, second: float = 0.85) -> list:
        """Calculate type results for easy, medium, and hard splits.

        Args:
            first (float): Threshold for 'easy' crowdIndex.
            second (float): Threshold for 'medium' crowdIndex.

        Returns:
            list: List of scores for [easy, medium, hard].
        """
        easy, mid, hard = self.split(self.cocoGt.annotation_file, first, second)
        res = []
        prev_print = self.print_function
        self.print_function = lambda *args, **kwargs: None

        for curr_type in [easy, mid, hard]:
            curr_list = curr_type
            self.params.imgIds = curr_list
            self.evaluate()
            self.accumulate()
            score = self.eval["precision"][:, :, :, 0, :]
            res.append(round(np.mean(score), 4))

        self.print_function = prev_print
        return res

    def split(self, gt_file: str, first: float = 0.01, second: float = 0.85):
        """Split images into easy, medium, hard according to 'crowdIndex'.

        Args:
            gt_file (str): Path to the ground truth file.
            first (float): Threshold for 'easy' crowdIndex.
            second (float): Threshold for 'medium' crowdIndex.

        Returns:
            tuple: Lists of image ids for (easy, medium, hard).
        """
        data = COCO.load_json(gt_file, use_deepcopy=True)
        easy = []
        mid = []
        hard = []
        for item in data["images"]:
            if item["crowdIndex"] < first:
                easy.append(item["id"])
            elif item["crowdIndex"] < second:
                mid.append(item["id"])
            else:
                hard.append(item["id"])
        return easy, mid, hard

    def __str__(self) -> str:
        """
        Returns:
            str: String representation after summarization.
        """
        self.summarize()
        return str(self.__repr__())

    def __repr__(self) -> str:
        """
        Returns:
            str: Representation of the class with author and version info.
        """
        s = self.__class__.__name__ + "() # "
        s += f"__author__='{__author__}'; "
        s += f"__version__='{__version__}';"
        return s


class Params:
    """Params for coco evaluation api."""

    def setDetParams(self, ranges: dict):
        """Set parameters for detection evaluation."""
        self.maxDets = [1, 10, 100]

        self.areaRng = [[0**2, 1e5**2]]
        self.areaRngLbl = ["all"]  # First range is always "all"

        min_area = 1e5**2
        max_area = 0
        for key, val in ranges.items():
            self.areaRng.append(val)
            self.areaRngLbl.append(key)

            # Determine the min and max area to ensure full dimension coverage
            range_i = val
            if range_i[0] < min_area:
                min_area = range_i[0]
            if range_i[1] > max_area:
                max_area = range_i[1]

        if min_area > 0 or max_area < 1e5**2:
            logger.warning("Provided area ranges do not span full range from 0 to 1e5^2.")

    def setKpParams(self):
        """Set parameters for keypoint evaluation."""
        self.maxDets = [20]
        self.areaRng = [
            [0**2, 1e5**2],
            [32**2, 96**2],
            [96**2, 1e5**2],
        ]
        self.areaRngLbl = ["all", "medium", "large"]

        self.kpt_oks_sigmas = (
            np.array([
                0.26,
                0.25,
                0.25,
                0.35,
                0.35,
                0.79,
                0.79,
                0.72,
                0.72,
                0.62,
                0.62,
                1.07,
                1.07,
                0.87,
                0.87,
                0.89,
                0.89,
            ])
            / 10.0
        )

    def __init__(
        self,
        iouType: iouTypeT = "segm",
        kpt_sigmas: list[float] | None = None,
        ranges: dict | None = None,
    ):
        """Initialize Params for COCO evaluation API.

        Args:
            iouType (iouTypeT): Either "segm", "bbox", "boundary", "keypoints", or "keypoints_crowd".
            kpt_sigmas (Optional[List[float]]): List of keypoint sigma values.
            ranges (Optional[dict]): Dictionary defining area ranges with labels as keys and [min, max] as values.
        """
        if ranges is None:
            ranges = {
                "small": [0**2, 32**2],
                "medium": [32**2, 96**2],
                "large": [96**2, 1e5**2],
            }

        self.imgIds = []
        self.catIds = []
        # np.arange causes trouble.  the data point on arange is slightly larger than the true value # noqa: E501
        self.iouThrs = np.linspace(0.5, 0.95, int(np.round((0.95 - 0.5) / 0.05)) + 1, endpoint=True)
        self.recThrs = np.linspace(0.0, 1.00, int(np.round((1.00 - 0.0) / 0.01)) + 1, endpoint=True)
        self.useCats = 1

        if iouType in set(["segm", "bbox", "boundary"]):
            self.setDetParams(ranges)
        elif "keypoints" in iouType:
            self.setKpParams()
            if kpt_sigmas is not None:
                self.kpt_oks_sigmas = np.array(kpt_sigmas)
        else:
            raise TypeError("iouType not supported")

        self.compute_rle = iouType in set(["segm", "boundary"])
        self.compute_boundary = iouType == "boundary"

        self.iouType = iouType

        # We bin categories in three bins based how many images of the training
        # set the category is present in.
        # r: Rare    :  < 10
        # c: Common  : >= 10 and < 100
        # f: Frequent: >= 100
        self.imgCountLbl = ["r", "c", "f"]

    @property
    def useSegm(self) -> int:
        """
        Returns:
            int: 1 if iouType is "segm", else 0.
        """
        return int(self.iouType == "segm")

    @useSegm.setter
    def useSegm(self, value: int):
        """Set segmentation mode and issue deprecation warning.

        Args:
            value (int): 1 for segm, 0 for bbox.
        """
        self.iouType = "segm" if value == 1 else "bbox"
        logger.warning("useSegm is deprecated. Please use iouType (string) instead.")

    @property
    def iou_type(self) -> iouTypeT:
        """
        Returns:
            iouTypeT: IOU type.
        """
        return self.iouType

    @property
    def img_ids(self) -> list:
        """
        Returns:
            list: Image IDs.
        """
        return self.imgIds

    @property
    def cat_ids(self) -> list:
        """
        Returns:
            list: Category IDs.
        """
        return self.catIds

    @property
    def iou_thrs(self) -> np.ndarray:
        """
        Returns:
            np.ndarray: IOU thresholds.
        """
        return self.iouThrs

    @property
    def rec_thrs(self) -> np.ndarray:
        """
        Returns:
            np.ndarray: Recall thresholds.
        """
        return self.recThrs

    @property
    def max_dets(self) -> list:
        """
        Returns:
            list: Maximum number of detections.
        """
        return self.maxDets

    @property
    def area_rng(self) -> list:
        """
        Returns:
            list: Area ranges.
        """
        return self.areaRng

    @property
    def area_rng_lbl(self) -> list:
        """
        Returns:
            list: Area range labels.
        """
        return self.areaRngLbl

    @property
    def use_cats(self) -> int:
        """
        Returns:
            int: Whether to use categories.
        """
        return self.useCats

    @property
    def img_count_lbl(self) -> list:
        """
        Returns:
            list: Image count frequency labels.
        """
        return self.imgCountLbl
