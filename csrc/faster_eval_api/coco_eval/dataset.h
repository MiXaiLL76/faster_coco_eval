#pragma once

#include <pybind11/pybind11.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "types.h"

namespace py = pybind11;

namespace coco_eval {

namespace COCOeval {
template <class T>
inline void hash_combine(std::size_t& seed, const T& v) {
        std::hash<T> hasher;
        seed ^= hasher(v) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
}

using ObjectIdPair = std::pair<ObjectIdValue, ObjectIdValue>;

struct hash_pair {
        std::size_t operator()(const ObjectIdPair& p) const {
                std::size_t h = 0;
                hash_combine(h, p.first);
                hash_combine(h, p.second);
                return h;
        }
};

class LightweightDataset {
       public:
        LightweightDataset() {
                // Reserve initial space to reduce rehashing
                annotation_refs.reserve(8192);
        }

        // A std::mutex member is neither copyable nor movable, which would
        // otherwise delete these implicitly and break the pickle __setstate__
        // factory that returns a dataset by value. Only move *construction* is
        // supported (all pybind needs): move the containers and leave each
        // object with its own fresh mutex; the source is locked so the move
        // cannot race a concurrent reader. Assignment is not supported.
        LightweightDataset(LightweightDataset&& other) noexcept;
        LightweightDataset(const LightweightDataset&) = delete;
        LightweightDataset& operator=(const LightweightDataset&) = delete;
        LightweightDataset& operator=(LightweightDataset&&) = delete;

        // Store reference to annotation instead of copying data
        void append_ref(const ObjectId& img_id, const ObjectId& cat_id,
                        py::object ann_ref);

        // Store a whole annotation sequence in one call, returning the set of
        // (image_id, category_id) tuples encountered. Set skip_dropped to skip
        // annotations carrying a truthy "drop" key.
        py::set append_batch(const py::sequence& annotations,
                             bool skip_dropped);

        // Remove all stored references
        void clean();

        // Get dataset size (number of (img_id, cat_id) pairs with annotations)
        size_t size() const;

        // Get every stored (img_id, cat_id) pair, in no particular order
        std::vector<ObjectIdPair> keys() const;

        // Pickle support: Serialize dataset contents to a tuple
        py::tuple make_tuple() const;

        // Pickle support: Load dataset contents from a tuple
        void load_tuple(py::tuple pickle_data);

        // Get all Python dict annotations for a given image/category pair
        std::vector<py::dict> get(const ObjectId& img_id,
                                  const ObjectId& cat_id);

        // Convert the live Python annotation references to C++ values.
        std::vector<InstanceAnnotation> get_cpp_annotations(
            const ObjectId& img_id, const ObjectId& cat_id) const;

        // Retained for compatibility with callers of the old cache API.
        void clear_cache_entry(const ObjectId&, const ObjectId&) const {}

        // Get all C++ annotation objects for provided img_ids and cat_ids
        std::vector<std::vector<std::vector<InstanceAnnotation>>>
        get_cpp_instances(const std::vector<ObjectId>& img_ids,
                          const std::vector<ObjectId>& cat_ids,
                          const bool& useCats) const;

        // Get all Python dict annotations for provided img_ids and cat_ids
        std::vector<std::vector<std::vector<py::dict>>> get_instances(
            const std::vector<ObjectId>& img_ids,
            const std::vector<ObjectId>& cat_ids, const bool& useCats);

        // Legacy compatibility - same as append_ref but with different
        // signature
        void append(const ObjectId& img_id, const ObjectId& cat_id,
                    const py::dict& ann) {
                append_ref(img_id, cat_id, py::cast<py::object>(ann));
        }

       private:
        using AnnotationRefs =
            std::unordered_map<ObjectIdPair, std::vector<py::object>,
                               hash_pair>;
        // Lightweight storage: only references to Python objects
        AnnotationRefs annotation_refs;

        // Tracks wholesale replacement. Appends are detected by the size of
        // the specific annotation list captured in the snapshot.
        uint64_t replacement_epoch = 0;

        // Helper method to convert py::object to InstanceAnnotation
        InstanceAnnotation parse_py_annotation(const py::object& ann) const;

        // Guards annotation_refs and replacement_epoch. Python
        // conversions and Python reference destruction must occur outside it.
        mutable std::mutex mutex;
};
}  // namespace COCOeval
}  // namespace coco_eval
