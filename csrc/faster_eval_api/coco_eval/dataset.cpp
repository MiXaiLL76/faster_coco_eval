#include <time.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <memory>
#include <numeric>
#include <type_traits>

// clang-format off
#include "cocoeval.h"
#include "dataset.h"
// clang-format on

using namespace pybind11::literals;

namespace coco_eval {

namespace COCOeval {

// Move construction: take the source's containers under its own lock, leaving
// this object with a fresh, unlocked mutex of its own.
LightweightDataset::LightweightDataset(LightweightDataset&& other) noexcept {
        std::lock_guard<std::mutex> guard(other.mutex);
        annotation_refs = std::move(other.annotation_refs);
        cpp_cache = std::move(other.cpp_cache);
        ++other.replacement_epoch;
}

// Store reference to annotation instead of copying data
void LightweightDataset::append_ref(const ObjectId& img_id,
                                    const ObjectId& cat_id,
                                    py::object ann_ref) {
        const ObjectIdPair key{img_id.value, cat_id.value};
        std::lock_guard<std::mutex> guard(mutex);
        annotation_refs[key].emplace_back(std::move(ann_ref));
        cpp_cache.erase(key);
}

// Store a whole annotation sequence in one call.
//
// The per-annotation append_ref binding costs roughly 287ns of pybind dispatch
// per call, which dominates ingest for detection-sized inputs. Looping here
// instead pays that cost once. The returned set of (image_id, category_id)
// tuples is what the caller would otherwise rebuild in a second Python loop.
py::set LightweightDataset::append_batch(const py::sequence& annotations,
                                         bool skip_dropped) {
        py::set pairs;

        const py::str image_key("image_id");
        const py::str category_key("category_id");
        const py::str drop_key("drop");

        for (const py::handle& item : annotations) {
                const py::dict ann = py::reinterpret_borrow<py::dict>(item);

                if (skip_dropped) {
                        // Mirror Python's ``not ann.get("drop", False)``:
                        // truthiness, not a bool cast. Annotations come from
                        // user data, so "drop" may hold any object; casting
                        // would raise where the original loop simply evaluated
                        // it.
                        const py::object drop_obj =
                            ann.contains(drop_key)
                                ? py::reinterpret_borrow<py::object>(
                                      ann[drop_key])
                                : py::none();
                        const int is_true = PyObject_IsTrue(drop_obj.ptr());
                        if (is_true == -1) {
                                throw py::error_already_set();
                        }
                        if (is_true == 1) {
                                continue;
                        }
                }

                const py::object img_obj = ann[image_key];
                const py::object cat_obj = ann[category_key];

                append_ref(img_obj.cast<ObjectId>(), cat_obj.cast<ObjectId>(),
                           py::reinterpret_borrow<py::object>(item));

                // Carry the original id objects, not the narrowed int64 copies,
                // so the caller's pair set stays identical to the Python
                // loop's.
                pairs.add(py::make_tuple(img_obj, cat_obj));
        }

        return pairs;
}

// Remove all stored references and clear cache
void LightweightDataset::clean() {
        AnnotationRefs discarded_annotation_refs;
        CppCache discarded_cpp_cache;
        {
                std::lock_guard<std::mutex> guard(mutex);
                annotation_refs.swap(discarded_annotation_refs);
                cpp_cache.swap(discarded_cpp_cache);
                ++replacement_epoch;
        }
}

// Get dataset size (number of (img_id, cat_id) pairs with annotations)
size_t LightweightDataset::size() const {
        std::lock_guard<std::mutex> guard(mutex);
        return annotation_refs.size();
}

// Serialize dataset contents to a tuple for pickle support
py::tuple LightweightDataset::make_tuple() const {
        AnnotationRefs annotations;
        {
                std::lock_guard<std::mutex> guard(mutex);
                annotations = annotation_refs;
        }

        // Create a list of (img_id, cat_id, annotation_list) tuples
        py::list serialized_data;
        for (const auto& kv : annotations) {
                const auto& key = kv.first;
                const auto& ann_list = kv.second;

                py::list py_ann_list;
                for (const auto& ann : ann_list) {
                        py_ann_list.append(ann);
                }

                serialized_data.append(py::make_tuple(
                    ObjectId{key.first}, ObjectId{key.second}, py_ann_list));
        }

        return py::make_tuple(static_cast<int>(annotations.size()),
                              serialized_data);
}

// Load dataset state from a Python tuple (for unpickling)
void LightweightDataset::load_tuple(py::tuple pickle_data) {
        if (pickle_data.size() != 2)
                throw std::runtime_error(
                    "Invalid state! Tuple must have 2 elements.");

        // Get size and data from tuple
        int expected_size = pickle_data[0].cast<int>();
        py::list serialized_data = pickle_data[1].cast<py::list>();

        AnnotationRefs replacement_annotation_refs;
        replacement_annotation_refs.reserve(expected_size);

        // Reconstruct data from serialized list
        for (auto item : serialized_data) {
                py::tuple entry = item.cast<py::tuple>();
                if (entry.size() != 3) continue;

                py::list ann_list = entry[2].cast<py::list>();

                ObjectIdPair key{entry[0].cast<ObjectId>().value,
                                 entry[1].cast<ObjectId>().value};

                std::vector<py::object> annotations;
                for (auto ann : ann_list) {
                        annotations.emplace_back(
                            py::reinterpret_borrow<py::object>(ann));
                }

                replacement_annotation_refs[key] = std::move(annotations);
        }

        CppCache discarded_cpp_cache;
        {
                std::lock_guard<std::mutex> guard(mutex);
                annotation_refs.swap(replacement_annotation_refs);
                cpp_cache.swap(discarded_cpp_cache);
                ++replacement_epoch;
        }
}

// Get all Python dict annotations for a given image/category pair
std::vector<py::dict> LightweightDataset::get(const ObjectId& img_id,
                                              const ObjectId& cat_id) {
        const ObjectIdPair key(img_id.value, cat_id.value);

        std::vector<py::object> annotations;
        {
                std::lock_guard<std::mutex> guard(mutex);
                auto it = annotation_refs.find(key);
                if (it == annotation_refs.end()) {
                        return {};
                }
                annotations = it->second;
        }

        std::vector<py::dict> result;
        result.reserve(annotations.size());
        for (const auto& py_ann : annotations) {
                result.emplace_back(py_ann.cast<py::dict>());
        }
        return result;
}

namespace {

// Annotation field names, interned once for the process lifetime.
//
// Passing a C string literal to dict::contains or operator[] makes pybind11
// build a fresh Python str for every lookup: allocate, decode UTF-8, hash with
// siphash24 because a new str has no cached hash, then free. That repeated for
// seven fields on every annotation dominated annotation parsing. An interned
// str is built once and carries its hash, so lookups become a plain
// PyDict_GetItem probe.
struct AnnotationKeys {
        PyObject* id;
        PyObject* score;
        PyObject* area;
        PyObject* is_crowd;
        PyObject* iscrowd;
        PyObject* ignore;
        PyObject* lvis_mark;

        AnnotationKeys()
            : id(PyUnicode_InternFromString("id")),
              score(PyUnicode_InternFromString("score")),
              area(PyUnicode_InternFromString("area")),
              is_crowd(PyUnicode_InternFromString("is_crowd")),
              iscrowd(PyUnicode_InternFromString("iscrowd")),
              ignore(PyUnicode_InternFromString("ignore")),
              lvis_mark(PyUnicode_InternFromString("lvis_mark")) {}

        // Owns seven raw PyObject* and defines a destructor: forbid copy and
        // move so an accidental by-value use cannot double Py_XDECREF the
        // interned strings. The single instance is reached via
        // annotation_keys().
        AnnotationKeys(const AnnotationKeys&) = delete;
        AnnotationKeys& operator=(const AnnotationKeys&) = delete;
        AnnotationKeys(AnnotationKeys&&) = delete;
        AnnotationKeys& operator=(AnnotationKeys&&) = delete;

        bool complete() const {
                return id != nullptr && score != nullptr && area != nullptr &&
                       is_crowd != nullptr && iscrowd != nullptr &&
                       ignore != nullptr && lvis_mark != nullptr;
        }

        ~AnnotationKeys() {
                Py_XDECREF(id);
                Py_XDECREF(score);
                Py_XDECREF(area);
                Py_XDECREF(is_crowd);
                Py_XDECREF(iscrowd);
                Py_XDECREF(ignore);
                Py_XDECREF(lvis_mark);
        }
};

// A copy or move would run ~AnnotationKeys twice on the same interned
// PyObject*, double Py_XDECREF them and corrupt interpreter refcounts.
static_assert(!std::is_copy_constructible<AnnotationKeys>::value &&
                  !std::is_move_constructible<AnnotationKeys>::value &&
                  !std::is_copy_assignable<AnnotationKeys>::value &&
                  !std::is_move_assignable<AnnotationKeys>::value,
              "AnnotationKeys must not be copyable or movable");

// Deliberately leaked: interpreter teardown may run static destructors without
// the GIL, and releasing Python objects there is undefined behaviour. The keys
// are needed for as long as the module is usable, so never freeing them costs
// seven small strings and removes the shutdown hazard.
const AnnotationKeys& annotation_keys() {
        static const AnnotationKeys* keys = [] {
                auto* candidate = new AnnotationKeys();
                if (candidate->complete()) {
                        return candidate;
                }

                delete candidate;
                if (PyErr_Occurred()) {
                        throw py::error_already_set();
                }
                throw std::runtime_error("Failed to intern annotation keys.");
        }();
        return *keys;
}

enum class DictLookupStatus { found, missing, error };

// Strong-reference lookup with an explicit absent-versus-error outcome.
//
// Annotation parsing remains best-effort, matching the previous per-field
// exception handling. The status prevents a failed preferred crowd-key lookup
// from being treated as absent and falling back to the legacy spelling.
//
// The PyDict APIs read the underlying dict directly, bypassing dict subclass
// overrides of __getitem__ and __missing__.
struct DictLookup {
        py::object value;
        DictLookupStatus status;
};

inline DictLookup dict_get(const py::dict& mapping, PyObject* key) {
#if PY_VERSION_HEX >= 0x030D0000
        PyObject* value = nullptr;
        const int status = PyDict_GetItemRef(mapping.ptr(), key, &value);
#else
        PyObject* value = PyDict_GetItemWithError(mapping.ptr(), key);
        Py_XINCREF(value);
        const int status = value != nullptr ? 1 : (PyErr_Occurred() ? -1 : 0);
#endif
        if (status == 1) {
                return {py::reinterpret_steal<py::object>(value),
                        DictLookupStatus::found};
        }
        if (status == -1) {
                PyErr_Clear();
                return {py::object(), DictLookupStatus::error};
        }
        return {py::object(), DictLookupStatus::missing};
}

}  // namespace

// Helper method to convert py::object to InstanceAnnotation
InstanceAnnotation LightweightDataset::parse_py_annotation(
    const py::object& ann) const {
        uint64_t id = 0;
        double score = 0.0;
        double area = 0.0;
        bool is_crowd = false;
        bool ignore = false;
        bool lvis_mark = false;

        // Extract values from Python dict with safe type handling
        py::dict ann_dict = ann.cast<py::dict>();
        const AnnotationKeys& keys = annotation_keys();

        // Each field keeps its own try/catch so that one unconvertible value
        // leaves that field at its default without discarding the others.
        if (const DictLookup lookup = dict_get(ann_dict, keys.id);
            lookup.value) {
                try {
                        id = lookup.value.cast<uint64_t>();
                } catch (const std::exception&) {
                }
        }

        if (const DictLookup lookup = dict_get(ann_dict, keys.score);
            lookup.value) {
                try {
                        score = lookup.value.cast<double>();
                } catch (const std::exception&) {
                }
        }

        if (const DictLookup lookup = dict_get(ann_dict, keys.area);
            lookup.value) {
                try {
                        area = lookup.value.cast<double>();
                } catch (const std::exception&) {
                }
        }

        // "is_crowd" wins when present; "iscrowd" is only consulted if the
        // preferred spelling is absent, matching the original else-if.
        DictLookup crowd_lookup = dict_get(ann_dict, keys.is_crowd);
        if (crowd_lookup.status == DictLookupStatus::missing) {
                crowd_lookup = dict_get(ann_dict, keys.iscrowd);
        }
        if (crowd_lookup.value) {
                try {
                        is_crowd = crowd_lookup.value.cast<bool>();
                } catch (const std::exception&) {
                }
        }

        if (const DictLookup lookup = dict_get(ann_dict, keys.ignore);
            lookup.value) {
                try {
                        ignore = lookup.value.cast<bool>();
                } catch (const std::exception&) {
                }
        }

        if (const DictLookup lookup = dict_get(ann_dict, keys.lvis_mark);
            lookup.value) {
                try {
                        lvis_mark = lookup.value.cast<bool>();
                } catch (const std::exception&) {
                }
        }

        // Construct and return the annotation.
        return InstanceAnnotation(id, score, area, is_crowd, ignore, lvis_mark);
}

// Get C++ annotation objects with caching for performance
std::vector<InstanceAnnotation> LightweightDataset::get_cpp_annotations(
    const ObjectId& img_id, const ObjectId& cat_id) const {
        const ObjectIdPair key(img_id.value, cat_id.value);

        constexpr int kMaxAttempts = 8;
        for (int attempt = 1;; ++attempt) {
                std::vector<py::object> annotations;
                uint64_t snapshot_epoch = 0;
                CppCacheEntry cached;
                {
                        std::lock_guard<std::mutex> guard(mutex);
                        auto cache_it = cpp_cache.find(key);
                        if (cache_it != cpp_cache.end()) {
                                cached = cache_it->second;
                        } else {
                                auto annotation_it = annotation_refs.find(key);
                                if (annotation_it == annotation_refs.end()) {
                                        return {};
                                }
                                annotations = annotation_it->second;
                                snapshot_epoch = replacement_epoch;
                        }
                }
                if (cached) {
                        // Clone the payload after releasing the mutex.
                        return *cached;
                }

                std::vector<InstanceAnnotation> parsed_annotations;
                parsed_annotations.reserve(annotations.size());
                for (const auto& annotation : annotations) {
                        parsed_annotations.emplace_back(
                            parse_py_annotation(annotation));
                }

                // Conversion can run arbitrary Python hooks. Only publish its
                // result when no writer has replaced its source annotations.
                {
                        std::lock_guard<std::mutex> guard(mutex);
                        auto cache_it = cpp_cache.find(key);
                        if (cache_it != cpp_cache.end()) {
                                cached = cache_it->second;
                        } else if (snapshot_epoch == replacement_epoch &&
                                   annotation_refs.at(key).size() ==
                                       annotations.size()) {
                                cached = std::make_shared<
                                    const std::vector<InstanceAnnotation>>(
                                    std::move(parsed_annotations));
                                cpp_cache.emplace(key, cached);
                        }
                }
                if (cached) {
                        return *cached;
                }
                if (attempt == kMaxAttempts) {
                        // Return the parsed snapshot without caching it.
                        return parsed_annotations;
                }
        }
}

// Clear cache entry for specific (img_id, cat_id) to free memory
void LightweightDataset::clear_cache_entry(const ObjectId& img_id,
                                           const ObjectId& cat_id) const {
        const ObjectIdPair key(img_id.value, cat_id.value);
        std::lock_guard<std::mutex> guard(mutex);
        cpp_cache.erase(key);
}

// Get all C++ annotation objects for provided img_ids and cat_ids
std::vector<std::vector<std::vector<InstanceAnnotation>>>
LightweightDataset::get_cpp_instances(const std::vector<ObjectId>& img_ids,
                                      const std::vector<ObjectId>& cat_ids,
                                      const bool& useCats) const {
        std::vector<std::vector<std::vector<InstanceAnnotation>>> result;
        result.reserve(img_ids.size());  // Reserve space for image indices

        for (size_t i = 0; i < img_ids.size(); ++i) {
                const ObjectId& img_id = img_ids[i];
                if (useCats) {
                        std::vector<std::vector<InstanceAnnotation>>
                            cat_results;
                        cat_results.reserve(
                            cat_ids.size());  // Reserve space for categories

                        for (size_t j = 0; j < cat_ids.size(); ++j) {
                                const ObjectId& cat_id = cat_ids[j];
                                cat_results.emplace_back(
                                    get_cpp_annotations(img_id, cat_id));
                        }
                        result.emplace_back(std::move(cat_results));
                } else {
                        // Single vector to merge all categories for this image
                        std::vector<InstanceAnnotation> merged;
                        for (size_t j = 0; j < cat_ids.size(); ++j) {
                                const ObjectId& cat_id = cat_ids[j];
                                std::vector<InstanceAnnotation> anns =
                                    get_cpp_annotations(img_id, cat_id);
                                merged.insert(
                                    merged.end(),
                                    std::make_move_iterator(anns.begin()),
                                    std::make_move_iterator(anns.end()));
                        }
                        // Wrap merged vector in an outer vector for consistency
                        result.emplace_back(1, std::move(merged));
                }
        }
        return result;
}

// Get all Python dict annotations for provided img_ids and cat_ids
std::vector<std::vector<std::vector<py::dict>>>
LightweightDataset::get_instances(const std::vector<ObjectId>& img_ids,
                                  const std::vector<ObjectId>& cat_ids,
                                  const bool& useCats) {
        std::vector<std::vector<std::vector<py::dict>>> result;
        result.reserve(img_ids.size());  // Reserve space for images

        for (size_t i = 0; i < img_ids.size(); ++i) {
                const ObjectId& img_id = img_ids[i];

                if (useCats) {
                        std::vector<std::vector<py::dict>> cat_results;
                        cat_results.reserve(
                            cat_ids.size());  // Reserve space for categories

                        for (size_t j = 0; j < cat_ids.size(); ++j) {
                                const ObjectId& cat_id = cat_ids[j];
                                cat_results.emplace_back(get(img_id, cat_id));
                        }
                        result.emplace_back(std::move(cat_results));
                } else {
                        // Single vector to merge all categories for this image
                        std::vector<py::dict> merged;
                        for (size_t j = 0; j < cat_ids.size(); ++j) {
                                const ObjectId& cat_id = cat_ids[j];

                                std::vector<py::dict> anns =
                                    get(img_id, cat_id);
                                merged.insert(
                                    merged.end(),
                                    std::make_move_iterator(anns.begin()),
                                    std::make_move_iterator(anns.end()));
                        }
                        // Wrap merged vector in an outer vector for consistency
                        result.emplace_back(1, std::move(merged));
                }
        }
        return result;
}

}  // namespace COCOeval

}  // namespace coco_eval
