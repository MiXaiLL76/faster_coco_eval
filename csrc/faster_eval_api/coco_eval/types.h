#pragma once

#include <pybind11/pybind11.h>

#include <cstdint>
#include <vector>

namespace coco_eval {
namespace COCOeval {

// Image or category id. Ids come from Python as ints of up to 64 bits (or as
// integral floats); passing them through double would merge ids above 2**53.
struct ObjectId {
        int64_t value;
};

// Annotation data for a single object instance in an image
struct InstanceAnnotation {
        InstanceAnnotation(uint64_t id, double score, double area,
                           bool is_crowd, bool ignore, bool lvis_mark)
            : id(id),
              score(score),
              area(area),
              is_crowd(is_crowd),
              ignore(ignore),
              lvis_mark(lvis_mark) {}

        uint64_t id;     // annotation id
        double score;    // confidence score
        double area;     // bounding box area
        bool is_crowd;   // crowd annotation
        bool ignore;     // ignore annotation
        bool lvis_mark;  // lvis mark
};

// Data for storing object match annotation results for each
// detection-ground truth pair with corresponding IoU
struct MatchedAnnotation {
        MatchedAnnotation(uint64_t dt_id, uint64_t gt_id, double iou)
            : dt_id(dt_id), gt_id(gt_id), iou(iou) {}

        uint64_t dt_id;
        uint64_t gt_id;
        double iou;
};

}  // namespace COCOeval
}  // namespace coco_eval

namespace pybind11 {
namespace detail {
template <>
struct type_caster<coco_eval::COCOeval::ObjectId> {
        PYBIND11_TYPE_CASTER(coco_eval::COCOeval::ObjectId, const_name("int"));

        bool load(handle src, bool) {
                if (!PyFloat_Check(src.ptr()) && !PyIndex_Check(src.ptr())) {
                        return false;
                }
                object number =
                    reinterpret_steal<object>(PyNumber_Long(src.ptr()));
                if (!number) {
                        PyErr_Clear();
                        return false;
                }
                // Ids from 2**63 up wrap to negative values, so both signed
                // and unsigned 64-bit ids stay distinct.
                value.value = static_cast<int64_t>(
                    PyLong_AsUnsignedLongLongMask(number.ptr()));
                return true;
        }
};
}  // namespace detail
}  // namespace pybind11
