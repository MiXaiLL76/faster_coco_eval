#pragma once

#include <pybind11/pybind11.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

namespace coco_eval {
namespace COCOeval {

// Signed and unsigned integers share an alternative wherever their ranges
// overlap. Strings and fractional floats have separate alternatives.
using ObjectIdValue = std::variant<int64_t, uint64_t, double, std::string>;

struct ObjectId {
        ObjectIdValue value;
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
        using ObjectId = coco_eval::COCOeval::ObjectId;

        PYBIND11_TYPE_CASTER(ObjectId, const_name("int | float | str"));

        bool load(handle src, bool) {
                if (PyUnicode_Check(src.ptr())) {
                        value.value = src.cast<std::string>();
                        return true;
                }

                object number;
                if (PyIndex_Check(src.ptr())) {
                        number = reinterpret_steal<object>(
                            PyNumber_Index(src.ptr()));
                } else if (PyNumber_Check(src.ptr()) &&
                           !PyComplex_Check(src.ptr())) {
                        auto floating = reinterpret_steal<object>(
                            PyNumber_Float(src.ptr()));
                        if (!floating) {
                                PyErr_Clear();
                                return false;
                        }
                        const double as_double =
                            PyFloat_AS_DOUBLE(floating.ptr());
                        if (!std::isfinite(as_double)) return false;
                        if (!PyFloat_Check(src.ptr()) &&
                            PyObject_RichCompareBool(src.ptr(), floating.ptr(),
                                                     Py_EQ) != 1) {
                                PyErr_Clear();
                                return false;
                        }
                        if (std::trunc(as_double) != as_double ||
                            as_double < -std::ldexp(1.0, 63) ||
                            as_double >= std::ldexp(1.0, 64)) {
                                value.value = as_double;
                                return true;
                        }
                        // Follow Python equality for e.g. 42 and 42.0.
                        number = reinterpret_steal<object>(
                            PyLong_FromDouble(as_double));
                }

                if (!number) {
                        PyErr_Clear();
                        return false;
                }

                int overflow = 0;
                const auto signed_id =
                    PyLong_AsLongLongAndOverflow(number.ptr(), &overflow);
                if (overflow == 0) {
                        value.value = static_cast<int64_t>(signed_id);
                        return true;
                }
                if (overflow > 0) {
                        const auto unsigned_id =
                            PyLong_AsUnsignedLongLong(number.ptr());
                        if (!PyErr_Occurred()) {
                                value.value =
                                    static_cast<uint64_t>(unsigned_id);
                                return true;
                        }
                        PyErr_Clear();
                }
                return false;
        }

        static handle cast(const ObjectId& id, return_value_policy policy,
                           handle parent) {
                return std::visit(
                    [&](const auto& value) {
                            return pybind11::cast(value, policy, parent)
                                .release();
                    },
                    id.value);
        }
};
}  // namespace detail
}  // namespace pybind11
