from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import faster_coco_eval.extra.utils as extra_utils
from faster_coco_eval.extra.utils import (
    _check_opencv,
    conver_mask_to_poly,
    convert_ann_rle_to_poly,
    convert_rle_to_poly,
    opencv_available,
)


def test_check_opencv_available():
    """Test _check_opencv when OpenCV is available."""
    if opencv_available:
        # Should not raise an exception
        _check_opencv()
    else:
        # Should raise ImportError
        with pytest.raises(ImportError, match="Missing dependency: opencv-python"):
            _check_opencv()


@pytest.mark.skipif(not opencv_available, reason="OpenCV not available")
def test_conver_mask_to_poly_basic():
    """Test basic mask to polygon conversion."""
    # Create a simple mask with a rectangle
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[30:70, 20:80] = 255
    bbox = [15, 25, 70, 50]

    polygons = conver_mask_to_poly(mask, bbox)

    assert polygons == [[20, 30, 20, 69, 79, 69, 79, 30]]


def test_conver_mask_to_poly_keeps_four_vertex_contour(monkeypatch):
    """Keep a valid rectangle when contour approximation returns four
    vertices."""
    contour = np.array([[[12, 10]], [[12, 49]], [[71, 49]], [[71, 10]]], dtype=np.int32)
    fake_cv2 = SimpleNamespace(
        RETR_TREE=1,
        CHAIN_APPROX_SIMPLE=2,
        findContours=lambda *_: ([contour], None),
    )
    monkeypatch.setattr(extra_utils, "opencv_available", True)
    monkeypatch.setattr(extra_utils, "cv2", fake_cv2)

    polygons = conver_mask_to_poly(np.zeros((100, 100), dtype=np.uint8), [15, 25, 70, 50])

    assert polygons == [[20, 30, 20, 69, 79, 69, 79, 30]]


@pytest.mark.skipif(not opencv_available, reason="OpenCV not available")
def test_conver_mask_to_poly_with_margin():
    """Test mask to polygon conversion with custom margin."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[40:60, 40:60] = 255
    bbox = [35, 35, 30, 30]

    polygons = conver_mask_to_poly(mask, bbox, boxes_margin=0.2)

    assert len(polygons) == 1
    assert set(map(tuple, np.asarray(polygons[0]).reshape(-1, 2))) == {
        (40, 40),
        (40, 59),
        (59, 40),
        (59, 59),
    }


@pytest.mark.skipif(not opencv_available, reason="OpenCV not available")
def test_conver_mask_to_poly_boundary_cases():
    """Test mask to polygon conversion with boundary cases."""
    # Test with bbox extending beyond mask boundaries
    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[10:40, 10:40] = 255

    # Bbox that would extend beyond mask boundaries
    bbox = [0, 0, 60, 60]

    polygons = conver_mask_to_poly(mask, bbox)
    assert len(polygons) == 1
    assert set(map(tuple, np.asarray(polygons[0]).reshape(-1, 2))) == {
        (10, 10),
        (10, 39),
        (39, 10),
        (39, 39),
    }

    # Test with negative coordinates after margin
    bbox = [2, 2, 10, 10]
    polygons = conver_mask_to_poly(mask, bbox, boxes_margin=0.5)
    assert len(polygons) == 1
    assert set(map(tuple, np.asarray(polygons[0]).reshape(-1, 2))) == {
        (10, 10),
        (10, 16),
        (16, 10),
        (16, 16),
    }


@pytest.mark.skipif(not opencv_available, reason="OpenCV not available")
@pytest.mark.parametrize(
    "bbox",
    [
        [20, 30, 60, 40],
        [20.9, 30.9, 58.2, 38.2],
        [19.6, 29.6, 60.8, 40.8],
    ],
)
def test_conver_mask_to_poly_fractional_bbox(bbox):
    """The polygon follows the mask, whatever the fraction of the bbox."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[30:70, 20:80] = 255

    assert conver_mask_to_poly(mask, bbox) == [[20, 30, 20, 69, 79, 69, 79, 30]]


@pytest.mark.skipif(not opencv_available, reason="OpenCV not available")
def test_conver_mask_to_poly_fractional_bbox_keeps_last_row_and_column():
    """A small object has no margin, so the crop must round outwards."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[30:38, 20:28] = 255

    assert conver_mask_to_poly(mask, [20.4, 30.4, 7.4, 7.4]) == [[20, 30, 20, 37, 27, 37, 27, 30]]


@pytest.mark.skipif(not opencv_available, reason="OpenCV not available")
def test_conver_mask_to_poly_empty_mask():
    """Test mask to polygon conversion with empty mask."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    bbox = [10, 10, 50, 50]

    polygons = conver_mask_to_poly(mask, bbox)

    # Should return empty list for empty mask
    assert polygons == []


@pytest.mark.skipif(opencv_available, reason="OpenCV is available")
def test_conver_mask_to_poly_no_opencv():
    """Test that function raises error when OpenCV is not available."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    bbox = [10, 10, 50, 50]

    with pytest.raises(ImportError, match="Missing dependency: opencv-python"):
        conver_mask_to_poly(mask, bbox)


@patch("faster_coco_eval.extra.utils.mask_util.decode")
def test_convert_rle_to_poly(mock_decode):
    """Test RLE to polygon conversion."""
    # Mock the mask_util.decode function
    mock_mask = np.zeros((100, 100), dtype=np.uint8)
    mock_mask[30:70, 20:80] = 1
    mock_decode.return_value = mock_mask

    rle = {"size": [100, 100], "counts": b"some_rle_data"}
    bbox = [15, 25, 70, 50]

    if opencv_available:
        polygons = convert_rle_to_poly(rle, bbox)
        assert polygons == [[20, 30, 20, 69, 79, 69, 79, 30]]
        mock_decode.assert_called_once_with(rle)
    else:
        with pytest.raises(ImportError):
            convert_rle_to_poly(rle, bbox)


def test_convert_ann_rle_to_poly_with_rle():
    """Test annotation conversion when segmentation is RLE."""
    ann = {"segmentation": {"size": [100, 100], "counts": b"some_rle_data"}, "bbox": [10, 10, 50, 50]}

    with patch("faster_coco_eval.extra.utils.convert_rle_to_poly") as mock_convert:
        mock_convert.return_value = [[10, 10, 60, 10, 60, 60, 10, 60]]

        result = convert_ann_rle_to_poly(ann)

        # Should store original RLE in 'counts'
        assert "counts" in result
        assert result["counts"] == {"size": [100, 100], "counts": b"some_rle_data"}

        # Should convert segmentation to polygon
        assert result["segmentation"] == [[10, 10, 60, 10, 60, 60, 10, 60]]

        mock_convert.assert_called_once_with({"size": [100, 100], "counts": b"some_rle_data"}, [10, 10, 50, 50])


def test_convert_ann_rle_to_poly_with_polygon():
    """Test annotation conversion when segmentation is already polygon."""
    ann = {"segmentation": [[10, 10, 60, 10, 60, 60, 10, 60]], "bbox": [10, 10, 50, 50]}

    result = convert_ann_rle_to_poly(ann)

    # Should not change polygon segmentation
    assert result["segmentation"] == [[10, 10, 60, 10, 60, 60, 10, 60]]

    # Should not add 'counts' field
    assert "counts" not in result


def test_convert_ann_rle_to_poly_preserves_other_fields():
    """Test that annotation conversion preserves other fields."""
    ann = {
        "segmentation": [[10, 10, 60, 10, 60, 60, 10, 60]],
        "bbox": [10, 10, 50, 50],
        "area": 2500,
        "id": 123,
        "category_id": 1,
    }

    result = convert_ann_rle_to_poly(ann)

    # Should preserve all other fields
    assert result["bbox"] == [10, 10, 50, 50]
    assert result["area"] == 2500
    assert result["id"] == 123
    assert result["category_id"] == 1
