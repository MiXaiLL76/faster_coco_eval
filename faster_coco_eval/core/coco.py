# Original work Copyright (c) Piotr Dollar and Tsung-Yi Lin, 2014.
# Modified work Copyright (c) 2024 MiXaiLL76

import copy
import json
import logging
import os
import pathlib
import time
import warnings
from collections import defaultdict
from collections.abc import Callable

import numpy as np

from faster_coco_eval.core import mask as maskUtils
from faster_coco_eval.version import __author__, __version__

logger = logging.getLogger(__name__)


def _isArrayLike(obj):
    """Check if the object is array-like.

    Args:
        obj (Any): Object to check.

    Returns:
        bool: True if object behaves like an array, False otherwise.
    """
    return hasattr(obj, "__iter__") and hasattr(obj, "__len__")


ImageId = int | float | str


def _image_id(value: ImageId) -> ImageId:
    """Preserve image IDs, converting NumPy scalars to Python numbers."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.float16, np.float32, np.float64)):
        return float(value)
    return value


def _image_id_aliases(images: dict) -> dict[int, str]:
    """Build unambiguous integer aliases for legacy numeric string IDs."""
    aliases = {}
    ambiguous = set()
    for key in images:
        if isinstance(key, str):
            try:
                number = int(key)
            except ValueError:
                continue
            if number in aliases:
                ambiguous.add(number)
            aliases[number] = key
    for number in ambiguous:
        del aliases[number]
    return aliases


def _resolve_image_id(value: ImageId, images: dict, aliases: dict[int, str]) -> ImageId:
    """Prefer exact IDs and fall back to legacy string/integer matching."""
    if type(value) not in (int, float, str):
        value = _image_id(value)
    if value in images:
        return value
    if isinstance(value, str):
        try:
            number = int(value)
        except ValueError:
            return value
        if number in images:
            return number
    if isinstance(value, int):
        return aliases.get(value, value)
    return value


def _normalize_ids(ids: list[int] | int | None) -> list[int]:
    """Return integer IDs as a list and reject unsupported ID values.

    Args:
        ids: One ID, an iterable of IDs, or no IDs.

    Returns:
        Integer IDs in input order.

    Raises:
        TypeError: If an ID is not an integer.
    """
    if ids is None:
        return []

    values = list(ids) if _isArrayLike(ids) and not isinstance(ids, (str, bytes)) else [ids]
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in values):
        raise TypeError("ids must be an int or an iterable of ints")
    return values


class COCO:
    def __init__(
        self,
        annotation_file: str | dict | os.PathLike | pathlib.PosixPath | pathlib.WindowsPath | None = None,
        use_deepcopy: bool = False,
        print_function: Callable = logger.debug,
    ):
        """Constructor of Microsoft COCO helper class.

        Args:
            annotation_file (Optional[Union[str, dict, os.PathLike, pathlib.PosixPath, pathlib.WindowsPath]], optional): Path to annotation file or annotation dict. Defaults to None.
            use_deepcopy (bool, optional): Whether to copy the dict annotations. Defaults to False.
            print_function (Callable, optional): Function to use for printing messages. Defaults to logger.debug.
        """  # noqa: E501
        # load dataset
        self.dataset, self.anns, self.cats, self.imgs = (
            {},
            {},
            {},
            {},
        )
        self.imgToAnns, self.catToImgs = defaultdict(list), defaultdict(list)
        self._image_id_aliases = {}
        self.print_function = print_function
        self.use_deepcopy = use_deepcopy
        self.annotation_file = annotation_file

        if annotation_file is not None:
            self._print_function("loading annotations into memory...")
            tic = time.time()
            if isinstance(annotation_file, (str, os.PathLike, dict, list)):
                self.dataset = COCO.load_json(annotation_file, self.use_deepcopy)
            else:
                raise TypeError(f"type {type(annotation_file)} is not supported")

            assert type(self.dataset) is dict, f"annotation file format {type(self.dataset)} not supported"
            self.print_function(f"Done (t={time.time() - tic:0.2f}s)")
            self.createIndex()

    @property
    def print_function(self) -> Callable:
        """Get the function used for printing/logging messages.

        Returns:
            Callable: Print/log function.
        """
        return self._print_function

    @print_function.setter
    def print_function(self, value: Callable):
        """Set the function used for printing/logging messages.

        Args:
            value (Callable): Function to use for printing messages.
        """
        self._print_function = value

    def createIndex(self):
        """Create index for coco annotation data.

        Creates internal indices for the COCO dataset to enable fast
        lookups. Builds mappings between images, annotations and
        categories.
        """
        tic = time.time()
        # create index
        self.print_function("creating index...")
        anns, cats, imgs = {}, {}, {}
        imgToAnns, catToImgs = defaultdict(list), defaultdict(list)

        if "images" in self.dataset:
            for img in self.dataset["images"]:
                if type(img["id"]) is not int:
                    img["id"] = _image_id(img["id"])

                imgs[img["id"]] = img

        aliases = _image_id_aliases(imgs)
        if "annotations" in self.dataset:
            # Preserve category-less datasets without branching for every normal COCO annotation.
            if "categories" in self.dataset:
                for ann in self.dataset["annotations"]:
                    image_id = ann["image_id"]
                    if type(image_id) is not int or (aliases and image_id not in imgs):
                        image_id = ann["image_id"] = _resolve_image_id(image_id, imgs, aliases)

                    imgToAnns[image_id].append(ann)
                    anns[ann["id"]] = ann
                    catToImgs[ann["category_id"]].append(ann["image_id"])
            else:
                for ann in self.dataset["annotations"]:
                    image_id = ann["image_id"]
                    if type(image_id) is not int or (aliases and image_id not in imgs):
                        image_id = ann["image_id"] = _resolve_image_id(image_id, imgs, aliases)

                    imgToAnns[image_id].append(ann)
                    anns[ann["id"]] = ann

            if 0 in anns:
                warnings.warn(
                    "Found annotation id 0. Annotation ids are used as match "
                    "markers during evaluation, where 0 also means 'unmatched' — "
                    "an annotation with id 0 cannot be distinguished from an "
                    "unmatched one, silently skewing precision/recall. Consider "
                    "using 1-indexed annotation ids.",
                    UserWarning,
                    stacklevel=3,
                )

        if "categories" in self.dataset:
            for cat in self.dataset["categories"]:
                cats[cat["id"]] = cat

        self.print_function("index created!")
        self.print_function(f"Done (t={time.time() - tic:0.2f}s)")

        # create class members
        self.anns = anns
        self.imgToAnns = imgToAnns
        self.catToImgs = catToImgs
        self.imgs = imgs
        self._image_id_aliases = aliases
        self.cats = cats

    def info(self):
        """Print information about the annotation file.

        Prints the info section of the annotation file using the print
        function.
        """
        for key, value in self.dataset["info"].items():
            self.print_function(f"{key}: {value}")

    def _resolve_image_ids(self, ids):
        values = ids if _isArrayLike(ids) and not isinstance(ids, (str, bytes)) else [ids]
        return [_resolve_image_id(value, self.imgs, self._image_id_aliases) for value in values]

    def getAnnIds(
        self,
        imgIds: list[ImageId] | ImageId | None = None,
        catIds: list[int] | None = None,
        areaRng: list[float] | None = None,
        iscrowd: bool | None = None,
    ) -> list[int]:
        """Get ann ids that satisfy given filter conditions.

        Args:
            imgIds (list[ImageId] | ImageId, optional): Get anns for given images. Defaults to None.
            catIds (List[int], optional): Get anns for given categories. Defaults to None.
            areaRng (List[float], optional): Get anns for given area range (e.g. [0, inf]). Defaults to None.
            iscrowd (bool, optional): Get anns for given crowd label (False or True). Defaults to None.

        Returns:
            List[int]: Integer array of ann ids that satisfy the criteria.
        """
        imgIds = [] if imgIds is None else imgIds
        catIds = [] if catIds is None else catIds
        areaRng = [] if areaRng is None else areaRng
        imgIds = set(self._resolve_image_ids(imgIds))
        catIds = set(catIds if _isArrayLike(catIds) else [catIds])

        check_area = len(areaRng) == 2
        check_crowd = iscrowd is not None
        check_cat = len(catIds) > 0
        check_img = len(imgIds) > 0

        if not (check_area or check_crowd or check_cat or check_img):
            anns = self.dataset["annotations"]
        else:
            anns = []

            if check_img:
                for img_id in imgIds:
                    anns.extend(self.img_ann_map[img_id])
            else:
                anns = self.dataset["annotations"]

            if check_cat:
                anns = list(filter(lambda ann: ann["category_id"] in catIds, anns))

            if check_area:
                anns = list(
                    filter(
                        lambda ann: ann["area"] > areaRng[0] and ann["area"] < areaRng[1],
                        anns,
                    )
                )

            if check_crowd:
                anns = list(
                    filter(
                        lambda ann: int(ann.get("iscrowd", 0)) == int(iscrowd),
                        anns,
                    )
                )

        ids = list(map(lambda ann: ann["id"], anns))
        return ids

    def getAnns(
        self,
        imgIds: list[ImageId] | ImageId | None = None,
        catIds: list[int] | None = None,
    ) -> list[dict]:
        """Get annotation objects directly, without a round trip through ids.

        ``loadAnns(getAnnIds(...))`` collects these same dicts, maps them to
        ids, validates every id, then looks each one back up. For evaluation
        sized workloads that round trip costs more than the lookup it performs,
        so this returns the objects the index already holds.

        Selection matches :meth:`getAnnIds` for the same arguments, including
        its image iteration order, so callers observe the same annotation
        sequence.

        Args:
            imgIds (list[ImageId] | ImageId, optional): Get anns for given images. Defaults to None.
            catIds (List[int], optional): Get anns for given categories. Defaults to None.

        Returns:
            List[dict]: Annotation objects satisfying the criteria.

        Examples:
            >>> coco = COCO()
            >>> coco.getAnns(imgIds=[], catIds=[])
            []
        """
        imgIds = [] if imgIds is None else imgIds
        catIds = [] if catIds is None else catIds
        imgIds = set(self._resolve_image_ids(imgIds))
        catIds = set(catIds if _isArrayLike(catIds) else [catIds])

        if not imgIds:
            anns = self.dataset["annotations"]
        else:
            anns = []
            for img_id in imgIds:
                # ``.get`` rather than ``img_ann_map[...]`` so that querying an
                # unknown image id does not grow the underlying defaultdict.
                anns.extend(self.img_ann_map.get(img_id, ()))

        if catIds:
            return [ann for ann in anns if ann["category_id"] in catIds]
        return list(anns)

    def getCatIds(
        self,
        catNms: list[str] | None = None,
        supNms: list[str] | None = None,
        catIds: list[int] | None = None,
    ) -> list[int]:
        """Get category ids that satisfy given filter conditions.

        Args:
            catNms (List[str], optional): Get categories for given cat names. Defaults to None.
            supNms (List[str], optional): Get categories for given supercategory names. Defaults to None.
            catIds (List[int], optional): Get categories for given ids. Defaults to None.

        Returns:
            List[int]: Integer array of cat ids.
        """
        catNms = [] if catNms is None else catNms
        supNms = [] if supNms is None else supNms
        catIds = [] if catIds is None else catIds
        catNms = set(catNms if _isArrayLike(catNms) else [catNms])
        supNms = set(supNms if _isArrayLike(supNms) else [supNms])
        catIds = set(catIds if _isArrayLike(catIds) else [catIds])

        if len(catNms) == len(supNms) == len(catIds) == 0:
            cats = self.dataset["categories"]
        else:
            cats = self.dataset["categories"]

            if len(catNms) > 0:
                cats = list(filter(lambda cat: cat.get("name") in catNms, cats))

            if len(supNms) > 0:
                cats = list(filter(lambda cat: cat.get("supercategory") in supNms, cats))

            if len(catIds) > 0:
                cats = list(filter(lambda cat: cat.get("id") in catIds, cats))

        ids = [cat["id"] for cat in cats]
        return ids

    def getImgIds(
        self, imgIds: list[ImageId] | ImageId | None = None, catIds: list[int] | None = None
    ) -> list[ImageId]:
        """Get image ids that satisfy given filter conditions.

        Args:
            imgIds (list[ImageId] | ImageId, optional): Get images for given ids. Defaults to None.
            catIds (List[int], optional): Get images with all given categories. Defaults to None.

        Returns:
            list[ImageId]: Image IDs.
        """
        imgIds = [] if imgIds is None else imgIds
        catIds = [] if catIds is None else catIds
        imgIds = self._resolve_image_ids(imgIds)
        catIds = catIds if _isArrayLike(catIds) else [catIds]

        if len(imgIds) == len(catIds) == 0:
            ids = self.imgs.keys()
        else:
            ids = set(imgIds)
            for i, catId in enumerate(catIds):
                if i == 0 and len(ids) == 0:
                    ids = set(self.catToImgs[catId])
                else:
                    ids &= set(self.catToImgs[catId])
        return list(ids)

    def loadAnns(self, ids: list[int] | int | None = None) -> list[dict]:
        """Load annotations with the specified ids.

        Args:
            ids (Union[List[int], int], optional): Integer ids specifying annotations. Defaults to None.

        Returns:
            List[dict]: Loaded annotation objects.
        """
        return [self.anns[i] for i in _normalize_ids(ids)]

    def loadCats(self, ids: list[int] | int | None = None) -> list[dict]:
        """Load categories with the specified ids.

        Args:
            ids (Union[List[int], int], optional): Integer ids specifying categories. Defaults to None.

        Returns:
            List[dict]: Loaded category objects.
        """
        return [self.cats[i] for i in _normalize_ids(ids)]

    def loadImgs(self, ids: list[ImageId] | ImageId | None = None) -> list[dict]:
        """Load images with the specified ids.

        Args:
            ids: One image ID, an iterable of image IDs, or None.

        Returns:
            List[dict]: Loaded image objects.
        """
        if ids is None:
            return []
        values = ids if _isArrayLike(ids) and not isinstance(ids, (str, bytes)) else [ids]
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float, str, np.integer, np.floating))
            for value in values
        ):
            raise TypeError("image ids must be integers, floats, or strings")
        return [self.imgs[value] for value in self._resolve_image_ids(values)]

    @staticmethod
    def load_json(
        json_file: str | os.PathLike | pathlib.PosixPath | pathlib.WindowsPath | dict | list,
        use_deepcopy: bool | None = False,
    ) -> dict:
        """Load a json file.

        Args:
            json_file (Union[str, os.PathLike, pathlib.PosixPath, pathlib.WindowsPath, dict, list]): Path to the json file or data dict/list.
            use_deepcopy (Optional[bool], optional): If True, use deep copy. Defaults to False.

        Returns:
            dict: Loaded json data.
        """  # noqa: E501
        if isinstance(json_file, (str, os.PathLike)):
            with open(json_file) as io:
                _data = json.load(io)
        else:
            if use_deepcopy:
                return copy.deepcopy(json_file)
            else:
                return json_file.copy()
        return _data

    def loadRes(
        self,
        resFile: str | os.PathLike | pathlib.PosixPath | pathlib.WindowsPath | dict | list | np.ndarray,
        min_score: float = 0.0,
    ) -> "COCO":
        """Load predictions and return a result API object.

        For list inputs, derived fields such as IDs and areas are added to
        copies of the result dictionaries. Nested values are shared unless
        the COCO object was created with use_deepcopy=True.

        Args:
            resFile (Union[str, os.PathLike, pathlib.PosixPath, pathlib.WindowsPath, dict, list, np.ndarray]): Path to a result file, list of predictions, or NumPy array.
            min_score (float, optional): Minimum score to consider a result. Defaults to 0.0.

        Returns:
            COCO: Result api object.
        """  # noqa: E501
        res = COCO()
        res.dataset["info"] = copy.deepcopy(self.dataset.get("info", {}))
        res.dataset["images"] = [img for img in self.dataset["images"]]

        self.print_function("Loading and preparing results...")
        tic = time.time()
        if isinstance(resFile, (str, os.PathLike, dict, list)):
            anns = COCO.load_json(resFile)
        elif type(resFile) is np.ndarray:
            anns = self.loadNumpyAnnotations(resFile)
        else:
            raise TypeError(f"type {type(resFile)} is not supported")

        assert type(anns) is list, "results in not an array of objects"

        if min_score != 0.0:
            anns = [ann for ann in anns if ann.get("score", 1) >= min_score]

        if not anns:
            # Preserve the source image/category metadata so an empty result is evaluable.
            res.dataset["annotations"] = []
            res.dataset["categories"] = copy.deepcopy(self.dataset.get("categories", []))
            res.createIndex()
            self.print_function(f"Done (t={time.time() - tic:0.2f}s)")
            return res

        if isinstance(resFile, list):
            # load_json copies the list, but the fields added below belong to each result.
            copy_ann = copy.deepcopy if getattr(self, "use_deepcopy", False) else dict.copy
            anns = [copy_ann(ann) for ann in anns]

        for ann in anns:
            image_id = _resolve_image_id(ann["image_id"], self.imgs, self._image_id_aliases)
            assert image_id in self.imgs, "Results do not correspond to current coco set"
            ann["image_id"] = image_id
        if "caption" in anns[0]:
            imgIds = set([img["id"] for img in res.dataset["images"]]) & set([ann["image_id"] for ann in anns])
            res.dataset["images"] = [img for img in res.dataset["images"] if img["id"] in imgIds]
            for index, ann in enumerate(anns):
                ann["id"] = index + 1
        elif "bbox" in anns[0] and not anns[0]["bbox"] == []:
            res.dataset["categories"] = copy.deepcopy(self.dataset["categories"])
            for index, ann in enumerate(anns):
                bb = ann["bbox"]
                x1, x2, y1, y2 = [bb[0], bb[0] + bb[2], bb[1], bb[1] + bb[3]]
                if "segmentation" not in ann:
                    ann["segmentation"] = [[x1, y1, x1, y2, x2, y2, x2, y1]]
                ann["area"] = bb[2] * bb[3]
                ann["id"] = index + 1
                ann["iscrowd"] = 0
        elif "segmentation" in anns[0]:
            res.dataset["categories"] = copy.deepcopy(self.dataset["categories"])
            for index, ann in enumerate(anns):
                # now only support compressed RLE format as segmentation results
                ann["area"] = maskUtils.area(ann["segmentation"])
                if "bbox" not in ann:
                    ann["bbox"] = maskUtils.toBbox(ann["segmentation"])
                ann["id"] = index + 1
                ann["iscrowd"] = 0
        elif "keypoints" in anns[0]:
            res.dataset["categories"] = copy.deepcopy(self.dataset["categories"])
            for index, ann in enumerate(anns):
                s = ann["keypoints"]
                x = s[0::3]
                y = s[1::3]
                x0, x1, y0, y1 = np.min(x), np.max(x), np.min(y), np.max(y)
                ann["area"] = (x1 - x0) * (y1 - y0)
                ann["id"] = index + 1
                ann["bbox"] = [x0, y0, x1 - x0, y1 - y0]
        self.print_function(f"DONE (t={time.time() - tic:0.2f}s)")

        res.dataset["annotations"] = anns
        res.createIndex()
        return res

    def showAnns(self, anns: list[dict], draw_bbox: bool | None = False):
        """Display the specified annotations.

        Args:
            anns (List[dict]): Annotations to display.
            draw_bbox (Optional[bool], optional): Whether to display bbox. Defaults to False.
        """
        if len(anns) == 0:
            return 0

        if "segmentation" in anns[0] or "keypoints" in anns[0]:
            datasetType = "instances"
        elif "caption" in anns[0]:
            datasetType = "captions"
        else:
            raise Exception("datasetType not supported")

        if datasetType == "instances":
            try:
                import matplotlib.pyplot as plt
                from matplotlib.collections import PatchCollection
                from matplotlib.patches import Polygon
            except ImportError:
                message = "Missing dependencies: matplotlib\n"
                message += "Use: pip install matplotlib"
                raise ImportError(message)

            ax = plt.gca()
            ax.set_autoscale_on(False)
            polygons = []
            color = []
            for ann in anns:
                c = (np.random.random((1, 3)) * 0.6 + 0.4).tolist()[0]
                if "segmentation" in ann:
                    if isinstance(ann["segmentation"], list):
                        # polygon
                        for seg in ann["segmentation"]:
                            poly = np.array(seg).reshape((int(len(seg) / 2), 2))
                            polygons.append(Polygon(poly))
                            color.append(c)
                    else:
                        # mask
                        t = self.imgs[ann["image_id"]]
                        if isinstance(ann["segmentation"]["counts"], list):
                            rle = maskUtils.frPyObjects([ann["segmentation"]], t["height"], t["width"])
                        else:
                            rle = [ann["segmentation"]]
                        m = maskUtils.decode(rle)
                        img = np.ones((m.shape[0], m.shape[1], 3))
                        if ann["iscrowd"] == 1:
                            color_mask = np.array([2.0, 166.0, 101.0]) / 255
                        if ann["iscrowd"] == 0:
                            color_mask = np.random.random((1, 3)).tolist()[0]
                        for i in range(3):
                            img[:, :, i] = color_mask[i]
                        ax.imshow(np.dstack((img, m * 0.5)))
                if "keypoints" in ann and isinstance(ann["keypoints"], list):
                    # turn skeleton into zero-based index
                    sks = np.array(self.loadCats(ann["category_id"])[0]["skeleton"]) - 1
                    kp = np.array(ann["keypoints"])
                    x = kp[0::3]
                    y = kp[1::3]
                    v = kp[2::3]
                    for sk in sks:
                        if np.all(v[sk] > 0):
                            plt.plot(x[sk], y[sk], linewidth=3, color=c)
                    plt.plot(
                        x[v > 0], y[v > 0], "o", markersize=8, markerfacecolor=c, markeredgecolor="k", markeredgewidth=2
                    )
                    plt.plot(
                        x[v > 1], y[v > 1], "o", markersize=8, markerfacecolor=c, markeredgecolor=c, markeredgewidth=2
                    )

                if draw_bbox:
                    [bbox_x, bbox_y, bbox_w, bbox_h] = ann["bbox"]
                    poly = [
                        [bbox_x, bbox_y],
                        [bbox_x, bbox_y + bbox_h],
                        [bbox_x + bbox_w, bbox_y + bbox_h],
                        [bbox_x + bbox_w, bbox_y],
                    ]
                    np_poly = np.array(poly).reshape((4, 2))
                    polygons.append(Polygon(np_poly))
                    color.append(c)

            p = PatchCollection(polygons, facecolor=color, linewidths=0, alpha=0.4)
            ax.add_collection(p)
            p = PatchCollection(polygons, facecolor="none", edgecolors=color, linewidths=2)
            ax.add_collection(p)
        elif datasetType == "captions":
            for ann in anns:
                print(ann["caption"])

    def download(self, tarDir=None, imgIds: list[int] | None = None):
        """Warn that image downloading is no longer supported.

        Args:
            tarDir (Any, optional): Target directory. Not used.
            imgIds (list, optional): Image ids. Not used.

        Warns:
            DeprecationWarning: The method is deprecated and does not download images.
        """
        warnings.warn("download deprecated in 1.3.0", DeprecationWarning)

    def loadNumpyAnnotations(self, data: np.ndarray) -> list[dict]:
        """Convert result data from array to anns.

        Args:
            data (np.ndarray): 2d array where each row contains [imageID, x1, y1, w, h, score, class]

        Returns:
            List[dict]: Converted annotations as a list of dicts.
        """
        self.print_function("Converting ndarray to lists...")
        assert type(data) is np.ndarray
        self.print_function(data.shape)
        assert data.shape[1] == 7
        N = data.shape[0]
        ann = []
        for i in range(N):
            if i % 1000000 == 0:
                self.print_function(f"{i}/{N}")
            ann += [
                {
                    "image_id": _image_id(data[i, 0]),
                    "bbox": [data[i, 1], data[i, 2], data[i, 3], data[i, 4]],
                    "score": data[i, 5],
                    "category_id": int(data[i, 6]),
                }
            ]
        return ann

    def annToRLE(self, ann: dict) -> dict:
        """Convert annotation which can be polygons, uncompressed RLE to RLE.

        Args:
            ann (dict): Annotation information.

        Returns:
            dict: Run-length encoding of the annotation.
        """
        t = self.imgs[ann["image_id"]]
        h, w = t["height"], t["width"]
        segm = ann["segmentation"]
        if type(segm) is list:
            # polygon -- a single object might consist of multiple parts
            # we merge all parts into one mask rle code
            rles = maskUtils.frPyObjects(segm, h, w)
            rle = maskUtils.merge(rles)
        elif type(segm["counts"]) is list:
            # uncompressed RLE
            rle = maskUtils.frPyObjects(segm, h, w)
        else:
            # rle
            rle = ann["segmentation"]
        return rle

    def annToMask(self, ann: dict) -> np.ndarray:
        """Convert annotation which can be polygons, uncompressed RLE, or RLE
        to binary mask.

        Args:
            ann (dict): Annotation information.

        Returns:
            np.ndarray: Binary mask of the annotation.
        """
        rle = self.annToRLE(ann)
        mask = maskUtils.decode(rle)
        return mask

    def get_ann_ids(
        self,
        img_ids: list[ImageId] | ImageId | None = None,
        cat_ids: list[int] | None = None,
        area_rng: list[float] | None = None,
        iscrowd: bool | None = None,
    ) -> list[int]:
        """Get ann ids that satisfy given filter conditions.

        Args:
            img_ids (list[ImageId] | ImageId, optional): Get anns for given imgs. Defaults to None.
            cat_ids (List[int], optional): Get anns for given cats. Defaults to None.
            area_rng (List[float], optional): Get anns with area less than this. Defaults to None.
            iscrowd (bool, optional): Get anns for given crowd label. Defaults to None.

        Returns:
            List[int]: Integer array of ann ids.
        """
        return self.getAnnIds(img_ids, cat_ids, area_rng, iscrowd)

    def get_cat_ids(
        self,
        cat_names: list[str] | None = None,
        sup_names: list[str] | None = None,
        cat_ids: list[int] | None = None,
    ) -> list[int]:
        """Get cat ids that satisfy given filter conditions.

        Args:
            cat_names (List[str], optional): Get cats for given names. Defaults to None.
            sup_names (List[str], optional): Get cats for given supercategory names. Defaults to None.
            cat_ids (List[int], optional): Get cats for given ids. Defaults to None.

        Returns:
            List[int]: Integer array of cat ids.
        """
        return self.getCatIds(cat_names, sup_names, cat_ids)

    def get_img_ids(
        self, img_ids: list[ImageId] | ImageId | None = None, cat_ids: list[int] | None = None
    ) -> list[ImageId]:
        """Get img ids that satisfy given filter conditions.

        Args:
            img_ids (list[ImageId] | ImageId, optional): Get imgs for given ids. Defaults to None.
            cat_ids (List[int], optional): Get imgs with all given cats. Defaults to None.

        Returns:
            list[ImageId]: Image IDs.
        """
        return self.getImgIds(img_ids, cat_ids)

    def load_anns(self, ids: list[int]) -> list[dict]:
        """Load anns with the specified ids.

        Args:
            ids (List[int]): Integer ids specifying anns.

        Returns:
            List[dict]: Loaded annotation objects.
        """
        return self.loadAnns(ids)

    def load_cats(self, ids: list[int]) -> list[dict]:
        """Load cats with the specified ids.

        Args:
            ids (List[int]): Integer ids specifying cats.

        Returns:
            List[dict]: Loaded category objects.
        """
        return self.loadCats(ids)

    def load_imgs(self, ids: list[ImageId]) -> list[dict]:
        """Load imgs with the specified ids.

        Args:
            ids (list[ImageId]): Image IDs.

        Returns:
            List[dict]: Loaded image objects.
        """
        return self.loadImgs(ids)

    @property
    def img_ann_map(self) -> dict:
        """Return a mapping from image ids to annotation ids.

        Returns:
            dict: Mapping from image ids to annotation ids.
        """
        return self.imgToAnns

    @img_ann_map.setter
    def img_ann_map(self, value: dict):
        """Set the mapping from image ids to annotation ids.

        Args:
            value (dict): Mapping from image ids to annotation ids.
        """
        self.imgToAnns = value

    @property
    def cat_img_map(self) -> dict:
        """Return a mapping from category ids to image ids.

        Returns:
            dict: Mapping from category ids to image ids.
        """
        return self.catToImgs

    @cat_img_map.setter
    def cat_img_map(self, value: dict):
        """Set the mapping from category ids to image ids.

        Args:
            value (dict): Mapping from category ids to image ids.
        """
        self.catToImgs = value

    def __repr__(self) -> str:
        """String representation for COCO class.

        Returns:
            str: Representation with author and version.
        """
        s = self.__class__.__name__ + "(annotation_file) # "
        s += f"__author__='{__author__}'; "
        s += f"__version__='{__version__}';"
        return s

    def to_dict(self, separate_fn: bool = False) -> dict:
        """Convert to a standard python dictionary.

        Args:
            separate_fn (bool, optional): Whether to separate the fn category. Defaults to False.

        Returns:
            dict: Standard python dictionary containing the COCO data.
        """
        cats = [dict(category) for category in self.cats.values()]
        anns = [dict(annotation) for annotation in self.anns.values()]

        if separate_fn:
            max_category_id = max(cats, key=lambda x: x["id"])["id"]
            fn_cats = [
                dict(
                    category,
                    **{
                        "id": (category["id"] + max_category_id),
                        "name": (category["name"] + "_fn"),
                    },
                )
                for category in cats
            ]

            for ann in anns:
                if ann.get("fn"):
                    ann["category_id"] = ann["category_id"] + max_category_id

            cats += fn_cats

        return {
            "info": {"description": "Created from faster-coco-eval"},
            "images": list(self.imgs.values()),
            "annotations": anns,
            "categories": cats,
        }

    def __iter__(self):
        """Iterate over the annotations.

        Yields:
            Tuple[str, Any]: Key-value pair of the annotation data.
        """
        for key, val in self.to_dict().items():  # noqa: UP028
            yield key, val

    def dump(self, output_file: str | os.PathLike):
        """Dump annotations to a json file.

        Args:
            output_file (Union[str, os.PathLike]): Path to the output json file.
        """
        with open(output_file, "w") as io:
            json.dump(dict(self), io, ensure_ascii=False, indent=4)
