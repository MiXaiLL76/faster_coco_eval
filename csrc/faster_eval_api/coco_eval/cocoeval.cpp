#include <time.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <future>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

// clang-format off
#include "cocoeval.h"
#include "dataset.h"
// clang-format on
using namespace pybind11::literals;

namespace coco_eval {

namespace COCOeval {
template <typename T>
int64_t v_index(const std::vector<T>& v, const T& key) {
        auto itr = std::find(v.begin(), v.end(), key);

        if (itr != v.cend()) {
                return std::distance(v.begin(), itr);
        } else {
                return -1;
        }
}

void ValidateDetectionScore(const double score) {
        if (std::isnan(score)) {
                throw std::invalid_argument(
                    "Detection scores must not be NaN.");
        }
}

// Sort detections from highest score to lowest, such that
// detection_instances[detection_sorted_indices[t]] >=
// detection_instances[detection_sorted_indices[t+1]].  Use stable_sort to match
// original COCO API
void SortInstancesByDetectionScore(
    const std::vector<InstanceAnnotation>& detection_instances,
    std::vector<uint64_t>* detection_sorted_indices) {
        for (const auto& detection : detection_instances) {
                ValidateDetectionScore(detection.score);
        }
        detection_sorted_indices->resize(detection_instances.size());
        std::iota(detection_sorted_indices->begin(),
                  detection_sorted_indices->end(), 0);
        std::stable_sort(detection_sorted_indices->begin(),
                         detection_sorted_indices->end(),
                         [&detection_instances](size_t j1, size_t j2) {
                                 return detection_instances[j1].score >
                                        detection_instances[j2].score;
                         });
}

// Partition the ground truth objects based on whether or not to ignore them
// based on area
void SortInstancesByIgnore(
    const std::array<double, 2>& area_range,
    const std::vector<InstanceAnnotation>& ground_truth_instances,
    std::vector<uint64_t>* ground_truth_sorted_indices,
    std::vector<bool>* ignores) {
        ignores->clear();
        ignores->reserve(ground_truth_instances.size());
        size_t non_ignored_count = 0;
        for (const auto& o : ground_truth_instances) {
                const bool ignore = o.ignore || o.area < area_range[0] ||
                                    o.area > area_range[1];
                ignores->emplace_back(ignore);
                non_ignored_count += !ignore;
        }

        // A boolean key needs only two stable buckets; direct placement avoids
        // comparison sorting while preserving input order inside each bucket.
        ground_truth_sorted_indices->resize(ground_truth_instances.size());
        size_t non_ignored_index = 0;
        size_t ignored_index = non_ignored_count;
        for (size_t index = 0; index < ignores->size(); ++index) {
                const size_t output_index =
                    (*ignores)[index] ? ignored_index++ : non_ignored_index++;
                (*ground_truth_sorted_indices)[output_index] = index;
        }
}

// For each IOU threshold, greedily match each detected instance to a ground
// truth instance (if possible) and store the results. Annotation id 0 remains
// reserved as the unmatched sentinel in the match buffers.
void MatchDetectionsToGroundTruth(
    const std::vector<InstanceAnnotation>& detection_instances,
    const std::vector<uint64_t>& detection_sorted_indices,
    const std::vector<InstanceAnnotation>& ground_truth_instances,
    const std::vector<uint64_t>& ground_truth_sorted_indices,
    const std::vector<bool>& ignores,
    const std::vector<std::vector<double>>& ious,
    const std::vector<double>& iou_thresholds,
    const std::array<double, 2>& area_range, ImageEvaluation* results) {
        // Initialize memory to store return data matches and ignore
        const int num_iou_thresholds = (const int)iou_thresholds.size();
        const int num_ground_truth =
            (const int)ground_truth_sorted_indices.size();
        const int num_detections = (const int)detection_sorted_indices.size();
        // std::vector<uint64_t> ground_truth_matches(
        // num_iou_thresholds * num_ground_truth, 0);
        std::vector<int64_t>& ground_truth_matches =
            results->ground_truth_matches;
        ground_truth_matches.resize(num_iou_thresholds * num_ground_truth, 0);

        std::vector<int64_t>& detection_matches = results->detection_matches;

        std::vector<bool>& detection_ignores = results->detection_ignores;
        std::vector<bool>& ground_truth_ignores = results->ground_truth_ignores;
        detection_matches.resize(num_iou_thresholds * num_detections, 0);
        detection_ignores.resize(num_iou_thresholds * num_detections, false);
        ground_truth_ignores.resize(num_ground_truth);
        for (auto g = 0; g < num_ground_truth; ++g) {
                ground_truth_ignores[g] =
                    ignores[ground_truth_sorted_indices[g]];
        }

        for (auto t = 0; t < num_iou_thresholds; ++t) {
                for (auto d = 0; d < num_detections; ++d) {
                        // information about best match so far (match=-1 ->
                        // unmatched)
                        double best_iou =
                            std::min(iou_thresholds[t], 1 - 1e-10);
                        int match = -1;
                        for (auto g = 0; g < num_ground_truth; ++g) {
                                // if this ground truth instance is already
                                // matched and not a crowd, it cannot be matched
                                // to another detection
                                if (ground_truth_matches[t * num_ground_truth +
                                                         g] > 0 &&
                                    !ground_truth_instances
                                         [ground_truth_sorted_indices[g]]
                                             .is_crowd) {
                                        continue;
                                }

                                // if detected instance matched to a regular
                                // ground truth instance, we can break on the
                                // first ground truth instance tagged as ignore
                                // (because they are sorted by the ignore tag)
                                if (match >= 0 &&
                                    !ground_truth_ignores[match] &&
                                    ground_truth_ignores[g]) {
                                        break;
                                }

                                // if IOU overlap is the best so far, store the
                                // match appropriately
                                if (ious[d][ground_truth_sorted_indices[g]] >=
                                    best_iou) {
                                        best_iou = ious
                                            [d][ground_truth_sorted_indices[g]];
                                        match = g;
                                }
                        }
                        // if match was made, store id of match for both
                        // detection and ground truth
                        if (match >= 0) {
                                detection_ignores[t * num_detections + d] =
                                    ground_truth_ignores[match];
                                detection_matches[t * num_detections + d] =
                                    ground_truth_instances
                                        [ground_truth_sorted_indices[match]]
                                            .id;
                                ground_truth_matches[t * num_ground_truth +
                                                     match] =
                                    detection_instances
                                        [detection_sorted_indices[d]]
                                            .id;

                                results->matched_annotations.push_back(
                                    MatchedAnnotation(
                                        ground_truth_matches
                                            [t * num_ground_truth +
                                             match],  // DT_ID
                                        detection_matches[t * num_detections +
                                                          d],  // GT_ID
                                        best_iou));
                        }

                        // set unmatched detections outside of area range to
                        // ignore
                        const InstanceAnnotation& detection =
                            detection_instances[detection_sorted_indices[d]];
                        detection_ignores[t * num_detections + d] =
                            detection_ignores[t * num_detections + d] ||
                            (detection_matches[t * num_detections + d] == 0 &&
                             (detection.area < area_range[0] ||
                              detection.area > area_range[1] ||
                              detection.lvis_mark));
                }
        }

        // store detection score results
        results->detection_scores.resize(detection_sorted_indices.size());
        for (size_t d = 0; d < detection_sorted_indices.size(); ++d) {
                results->detection_scores[d] =
                    detection_instances[detection_sorted_indices[d]].score;
        }
}

static std::string format_id(const ObjectId& id) {
        std::ostringstream stream;
        std::visit([&](const auto& value) { stream << value; }, id.value);
        return stream.str();
}

// Run tasks [0, num_tasks) on all available cores. The first exception is
// rethrown after every worker has stopped. Tasks must not touch Python objects.
template <typename Task>
void RunTasks(const std::size_t num_tasks, const Task& task) {
        if (num_tasks == 0) {
                return;
        }

        const std::size_t worker_count = std::min<std::size_t>(
            num_tasks, std::max(1u, std::thread::hardware_concurrency()));
        std::exception_ptr first_exception;
        {
                py::gil_scoped_release release;
                if (worker_count == 1) {
                        try {
                                for (std::size_t task_index = 0;
                                     task_index < num_tasks; ++task_index) {
                                        task(task_index);
                                }
                        } catch (...) {
                                first_exception = std::current_exception();
                        }
                } else {
                        std::atomic<std::size_t> next_task{0};
                        auto run_worker = [&]() {
                                while (true) {
                                        const std::size_t task_index =
                                            next_task.fetch_add(1);
                                        if (task_index >= num_tasks) {
                                                return;
                                        }
                                        task(task_index);
                                }
                        };

                        std::vector<std::future<void>> futures;
                        futures.reserve(worker_count);
                        for (std::size_t worker = 0; worker < worker_count;
                             ++worker) {
                                futures.emplace_back(
                                    std::async(std::launch::async, run_worker));
                        }

                        for (auto& future : futures) {
                                try {
                                        future.get();
                                } catch (...) {
                                        if (!first_exception) {
                                                first_exception =
                                                    std::current_exception();
                                        }
                                }
                        }
                }
        }
        if (first_exception) {
                std::rethrow_exception(first_exception);
        }
}

// Evaluate one image/category combination for every area range. The result for
// area range a is written to results[a * area_stride]. cat_id is null when
// categories are merged; i and c only serve to word errors.
void EvaluateImageCategory(
    const std::vector<std::array<double, 2>>& area_ranges, int max_detections,
    const std::vector<double>& iou_thresholds,
    const std::vector<InstanceAnnotation>& ground_truth_instances,
    const std::vector<InstanceAnnotation>& detection_instances,
    const std::vector<std::vector<double>>& category_ious, const int i,
    const int c, const ObjectId& img_id, const ObjectId* cat_id,
    ImageEvaluation* results, const std::size_t area_stride) {
        std::vector<uint64_t> detection_sorted_indices;
        std::vector<uint64_t> ground_truth_sorted_indices;
        std::vector<bool> ignores;

        SortInstancesByDetectionScore(detection_instances,
                                      &detection_sorted_indices);
        if ((int)detection_sorted_indices.size() > max_detections) {
                detection_sorted_indices.resize(max_detections);
        }

        // IoU rows must follow detection_sorted_indices, because the
        // matcher indexes each row by its score-sorted detection slot.
        const std::size_t expected_ground_truth = ground_truth_instances.size();
        const std::size_t expected_detections =
            expected_ground_truth == 0 || detection_sorted_indices.empty()
                ? 0
                : detection_sorted_indices.size();

        if (category_ious.size() != expected_detections) {
                std::ostringstream error;
                error << "image_category_ious[" << i << "][" << c
                      << "] for image id " << format_id(img_id);
                if (cat_id) {
                        error << " and category id " << format_id(*cat_id);
                } else {
                        error << " with merged categories";
                }
                error << " has an invalid detection dimension; "
                         "expected "
                      << expected_detections << ", got " << category_ious.size()
                      << ".";
                throw std::runtime_error(error.str());
        }

        for (std::size_t d = 0; d < category_ious.size(); ++d) {
                if (category_ious[d].size() != expected_ground_truth) {
                        std::ostringstream error;
                        error << "image_category_ious[" << i << "][" << c
                              << "][" << d << "] for image id "
                              << format_id(img_id);
                        if (cat_id) {
                                error << " and category id "
                                      << format_id(*cat_id);
                        } else {
                                error << " with merged categories";
                        }
                        error << " has an invalid ground-truth "
                                 "dimension; expected "
                              << expected_ground_truth << ", got "
                              << category_ious[d].size() << ".";
                        throw std::runtime_error(error.str());
                }
        }

        for (size_t a = 0; a < area_ranges.size(); ++a) {
                SortInstancesByIgnore(area_ranges[a], ground_truth_instances,
                                      &ground_truth_sorted_indices, &ignores);

                MatchDetectionsToGroundTruth(
                    detection_instances, detection_sorted_indices,
                    ground_truth_instances, ground_truth_sorted_indices,
                    ignores, category_ious, iou_thresholds, area_ranges[a],
                    &results[a * area_stride]);
        }
}

std::vector<ImageEvaluation> EvaluateImages(
    const std::vector<std::array<double, 2>>& area_ranges, int max_detections,
    const std::vector<double>& iou_thresholds,
    const ImageCategoryInstances<std::vector<double>>& image_category_ious,
    const LightweightDataset& gt_dataset, const LightweightDataset& dt_dataset,
    const std::vector<ObjectId>& img_ids, const std::vector<ObjectId>& cat_ids,
    bool useCats) {
        const std::size_t num_area_ranges = area_ranges.size();
        const std::size_t num_images = img_ids.size();
        const std::size_t num_categories = useCats ? cat_ids.size() : 1;

        if (image_category_ious.size() != img_ids.size()) {
                std::ostringstream error;
                error
                    << "image_category_ious must contain one entry per image; "
                    << "expected " << img_ids.size() << ", got "
                    << image_category_ious.size() << ".";
                throw std::runtime_error(error.str());
        }

        // Convert Python-backed annotations before evaluation so the matching
        // loop reads only stable C++ values.
        const auto image_category_ground_truth_instances =
            gt_dataset.get_cpp_instances(img_ids, cat_ids, useCats);
        const auto image_category_detection_instances =
            dt_dataset.get_cpp_instances(img_ids, cat_ids, useCats);

        for (std::size_t i = 0; i < num_images; ++i) {
                if (image_category_ious[i].size() != num_categories) {
                        std::ostringstream error;
                        error << "image_category_ious[" << i
                              << "] for image id " << format_id(img_ids[i])
                              << " must contain one entry per evaluated "
                                 "category; expected "
                              << num_categories << ", got "
                              << image_category_ious[i].size() << ".";
                        throw std::runtime_error(error.str());
                }
        }

        std::vector<ImageEvaluation> results_all(num_images * num_area_ranges *
                                                 num_categories);

        RunTasks(num_images * num_categories,
                 [&](const std::size_t task_index) {
                         const std::size_t i = task_index / num_categories;
                         const std::size_t c = task_index % num_categories;
                         EvaluateImageCategory(
                             area_ranges, max_detections, iou_thresholds,
                             image_category_ground_truth_instances[i][c],
                             image_category_detection_instances[i][c],
                             image_category_ious[i][c], static_cast<int>(i),
                             static_cast<int>(c), img_ids[i],
                             useCats ? &cat_ids[c] : nullptr,
                             &results_all[c * num_area_ranges * num_images + i],
                             num_images);
                 });

        return results_all;
}

// Convert a python list to a vector
template <typename T>
std::vector<T> list_to_vec(const py::list& l) {
        const auto n = py::len(l);
        std::vector<T> v(n);
        for (size_t i = 0; i < n; ++i) {
                v[i] = l[i].cast<T>();
        }
        return v;
}

// Helper function to Accumulate()
// Considers the evaluation results applicable to a particular category, area
// range, and max_detections parameter setting, which begin at
// evaluations[evaluation_index].  Extracts a sorted list of length n of all
// applicable detection instances concatenated across all images in the dataset,
// which are represented by the outputs evaluation_indices, detection_scores,
// image_detection_indices, and detection_sorted_indices--all of which are
// length n. evaluation_indices[i] stores the applicable index into
// evaluations[] for instance i, which has detection score detection_score[i],
// and is the image_detection_indices[i]'th of the list of detections
// for the image containing i.  detection_sorted_indices[] defines a sorted
// permutation of the 3 other outputs
int BuildSortedDetectionList(const std::vector<ImageEvaluation>& evaluations,
                             const int64_t evaluation_index,
                             const int64_t num_images, const int max_detections,
                             std::vector<uint64_t>* evaluation_indices,
                             std::vector<double>* detection_scores,
                             std::vector<uint64_t>* detection_sorted_indices,
                             std::vector<uint64_t>* image_detection_indices) {
        if (evaluation_index < 0 || num_images < 0 || max_detections < 0 ||
            static_cast<uint64_t>(evaluation_index) > evaluations.size() ||
            static_cast<uint64_t>(num_images) >
                evaluations.size() - static_cast<uint64_t>(evaluation_index)) {
                throw std::runtime_error(
                    "Evaluation slice is outside the available evaluations.");
        }

        // Extract a list of object instances of the applicable category, area
        // range, and max detections requirements such that they can be sorted
        image_detection_indices->clear();
        evaluation_indices->clear();
        detection_scores->clear();
        image_detection_indices->reserve(num_images * max_detections);
        evaluation_indices->reserve(num_images * max_detections);
        detection_scores->reserve(num_images * max_detections);
        int num_valid_ground_truth = 0;
        for (auto i = 0; i < num_images; ++i) {
                const ImageEvaluation& evaluation =
                    evaluations[evaluation_index + i];

                for (int d = 0; d < (int)evaluation.detection_scores.size() &&
                                d < max_detections;
                     ++d) {  // detected instances
                        evaluation_indices->emplace_back(evaluation_index + i);
                        image_detection_indices->emplace_back(d);
                        detection_scores->emplace_back(
                            evaluation.detection_scores[d]);
                }
                for (auto ground_truth_ignore :
                     evaluation.ground_truth_ignores) {
                        if (!ground_truth_ignore) {
                                ++num_valid_ground_truth;
                        }
                }
        }

        // Sort detections by decreasing score, using stable sort to match
        // python implementation
        detection_sorted_indices->resize(detection_scores->size());
        std::iota(detection_sorted_indices->begin(),
                  detection_sorted_indices->end(), 0);
        for (const auto detection_score : *detection_scores) {
                ValidateDetectionScore(detection_score);
        }
        std::stable_sort(
            detection_sorted_indices->begin(), detection_sorted_indices->end(),
            [&detection_scores](size_t j1, size_t j2) {
                    return (*detection_scores)[j1] > (*detection_scores)[j2];
            });

        return num_valid_ground_truth;
}

// The interpolated AP curve loses false positives below the recall ceiling.
// Keep only the score of each non-ignored detection for the IoU 0.50 sweep.
struct DetectionScores {
        int num_ground_truth = 0;
        std::vector<double> true_positives;
        std::vector<double> false_positives;
};

// Helper function to Accumulate()
// Compute a precision recall curve given a sorted list of detected instances
// encoded in evaluations, evaluation_indices, detection_scores,
// detection_sorted_indices, image_detection_indices (see
// BuildSortedDetectionList()). Using vectors precisions and recalls
// and temporary storage, output the results into precisions_out, recalls_out,
// and scores_out, which are large buffers containing many precion/recall curves
// for all possible parameter settings, with precisions_out_index and
// recalls_out_index defining the applicable indices to store results.
void ComputePrecisionRecallCurve(
    const int64_t precisions_out_index, const int64_t precisions_out_stride,
    const int64_t recalls_out_index,
    const std::vector<double>& recall_thresholds, const int iou_threshold_index,
    const int num_iou_thresholds, const int num_valid_ground_truth,
    const std::vector<ImageEvaluation>& evaluations,
    const std::vector<uint64_t>& evaluation_indices,
    const std::vector<double>& detection_scores,
    const std::vector<uint64_t>& detection_sorted_indices,
    const std::vector<uint64_t>& image_detection_indices,
    std::vector<double>* precisions, std::vector<double>* recalls,
    std::vector<double>* precisions_out, std::vector<double>* scores_out,
    std::vector<double>* recalls_out, DetectionScores* scores_at_50) {
        if (recalls_out_index < 0 ||
            static_cast<uint64_t>(recalls_out_index) >= recalls_out->size()) {
                throw std::runtime_error(
                    "Recall output index is outside the output buffer.");
        }

        // Compute precision/recall for each instance in the sorted list of
        // detections
        if (scores_at_50) {
                scores_at_50->num_ground_truth = num_valid_ground_truth;
        }
        int64_t true_positives_sum = 0, false_positives_sum = 0;
        precisions->clear();
        recalls->clear();
        precisions->reserve(detection_sorted_indices.size());
        recalls->reserve(detection_sorted_indices.size());
        if (evaluations.empty() && !detection_sorted_indices.empty()) {
                throw std::runtime_error(
                    "Detection indices require at least one evaluation.");
        }
        for (auto detection_sorted_index : detection_sorted_indices) {
                if (detection_sorted_index >= evaluation_indices.size() ||
                    detection_sorted_index >= image_detection_indices.size()) {
                        throw std::runtime_error(
                            "Detection index is outside the accumulated "
                            "evaluation inputs.");
                }
                const uint64_t evaluation_index =
                    evaluation_indices[detection_sorted_index];
                if (evaluation_index >= evaluations.size()) {
                        throw std::runtime_error(
                            "Evaluation index is outside the available "
                            "evaluations.");
                }
                const ImageEvaluation& evaluation =
                    evaluations[evaluation_index];
                if (evaluation.detection_matches.size() % num_iou_thresholds !=
                        0 ||
                    evaluation.detection_ignores.size() !=
                        evaluation.detection_matches.size()) {
                        throw std::runtime_error(
                            "Detection result buffers must be rectangular and "
                            "aligned.");
                }
                const auto num_detections =
                    evaluation.detection_matches.size() / num_iou_thresholds;
                if (evaluation.detection_scores.size() != num_detections ||
                    image_detection_indices[detection_sorted_index] >=
                        num_detections) {
                        throw std::runtime_error(
                            "Detection result buffers must be rectangular and "
                            "aligned.");
                }
                const auto detection_index =
                    iou_threshold_index * num_detections +
                    image_detection_indices[detection_sorted_index];
                if (detection_index >= evaluation.detection_matches.size() ||
                    detection_index >= evaluation.detection_ignores.size()) {
                        throw std::runtime_error(
                            "Detection result index is outside its evaluation "
                            "buffers.");
                }
                const int64_t detection_match =
                    evaluation.detection_matches[detection_index];
                const bool detection_ignores =
                    evaluation.detection_ignores[detection_index];
                const auto true_positive =
                    detection_match > 0 && !detection_ignores;
                const auto false_positive =
                    detection_match == 0 && !detection_ignores;
                if (true_positive) {
                        ++true_positives_sum;
                }
                if (false_positive) {
                        ++false_positives_sum;
                }
                if (scores_at_50 && (true_positive || false_positive)) {
                        auto& scores = true_positive
                                           ? scores_at_50->true_positives
                                           : scores_at_50->false_positives;
                        scores.push_back(
                            detection_scores[detection_sorted_index]);
                }

                const double recall = static_cast<double>(true_positives_sum) /
                                      num_valid_ground_truth;
                recalls->emplace_back(recall);
                const int64_t num_valid_detections =
                    true_positives_sum + false_positives_sum;
                const double precision =
                    num_valid_detections > 0
                        ? static_cast<double>(true_positives_sum) /
                              num_valid_detections
                        : 0.0;
                precisions->emplace_back(precision);
        }

        (*recalls_out)[recalls_out_index] =
            !recalls->empty() ? recalls->back() : 0;

        for (int64_t i = static_cast<int64_t>(precisions->size()) - 1; i > 0;
             --i) {
                if ((*precisions)[i] > (*precisions)[i - 1]) {
                        (*precisions)[i - 1] = (*precisions)[i];
                }
        }

        // Sample the per instance precision/recall list at each recall
        // threshold
        for (size_t r = 0; r < recall_thresholds.size(); ++r) {
                // first index in recalls >= recall_thresholds[r]
                std::vector<double>::iterator low = std::lower_bound(
                    recalls->begin(), recalls->end(), recall_thresholds[r]);
                size_t precisions_index = low - recalls->begin();

                const auto results_ind =
                    precisions_out_index + r * precisions_out_stride;
                if (results_ind < 0 ||
                    static_cast<uint64_t>(results_ind) >=
                        precisions_out->size() ||
                    static_cast<uint64_t>(results_ind) >= scores_out->size()) {
                        throw std::runtime_error(
                            "Precision or score output index is outside its "
                            "output buffer.");
                }
                if (precisions_index < precisions->size()) {
                        (*precisions_out)[results_ind] =
                            (*precisions)[precisions_index];
                        (*scores_out)[results_ind] = detection_scores
                            [detection_sorted_indices[precisions_index]];
                } else {
                        (*precisions_out)[results_ind] = 0;
                        (*scores_out)[results_ind] = 0;
                }
        }
}

// Accumulate evaluations stored in category order, then area range order.
// Category c holds one evaluation per area range for each of its
// category_offsets[c + 1] - category_offsets[c] images, in image order. Images
// without any annotation of a category do not affect its curves and may be left
// out. evaluations_size is reported as is, and includes those images.
py::dict AccumulateCategories(const py::object& params,
                              const std::vector<ImageEvaluation>& evaluations,
                              const std::vector<std::size_t>& category_offsets,
                              const std::size_t evaluations_size) {
        const std::vector<double> recall_thresholds =
            list_to_vec<double>(params.attr("recThrs"));
        const std::vector<int> max_detections =
            list_to_vec<int>(params.attr("maxDets"));
        const auto iou_thresholds = list_to_vec<double>(params.attr("iouThrs"));
        const int num_iou_thresholds = static_cast<int>(iou_thresholds.size());
        // Use the first match, as in np.isclose(iouThrs, 0.50).
        const auto iou50 = std::find_if(
            iou_thresholds.begin(), iou_thresholds.end(), [](double value) {
                    return std::abs(value - 0.5) <= 1e-8 + 1e-5 * 0.5;
            });
        const auto iou50_index =
            iou50 == iou_thresholds.end() ? -1 : iou50 - iou_thresholds.begin();
        const int num_recall_thresholds =
            (const int)py::len(params.attr("recThrs"));
        const int num_categories =
            (const int)(params.attr("useCats").cast<int>() == 1
                            ? py::len(params.attr("catIds"))
                            : 1);
        const int num_area_ranges = (const int)py::len(params.attr("areaRng"));
        const int num_max_detections =
            (const int)py::len(params.attr("maxDets"));

        std::vector<DetectionScores> scores_at_50(
            iou50_index < 0 ? 0 : num_categories);
        std::vector<double> precisions_out(
            num_iou_thresholds * num_recall_thresholds * num_categories *
                num_area_ranges * num_max_detections,
            -1);
        std::vector<double> recalls_out(num_iou_thresholds * num_categories *
                                            num_area_ranges *
                                            num_max_detections,
                                        -1);
        std::vector<double> scores_out(
            num_iou_thresholds * num_recall_thresholds * num_categories *
                num_area_ranges * num_max_detections,
            -1);

        // Consider the list of all detected instances in the entire dataset in
        // one large list.  evaluation_indices, detection_scores,
        // image_detection_indices, and detection_sorted_indices all have the
        // same length as this list, such that each entry corresponds to one
        // detected instance
        if (!max_detections.empty()) {
                const int maximum_detections = *std::max_element(
                    max_detections.begin(), max_detections.end());

                const std::size_t task_count =
                    static_cast<std::size_t>(num_categories * num_area_ranges);
                auto accumulate_category_area = [&](const std::size_t
                                                        task_index) {
                        const auto c =
                            static_cast<int>(task_index / num_area_ranges);
                        const auto a =
                            static_cast<int>(task_index % num_area_ranges);
                        // Images are stored contiguously within each
                        // category/area combination.
                        const auto num_category_images = static_cast<int64_t>(
                            category_offsets[c + 1] - category_offsets[c]);
                        const int64_t evaluations_index =
                            static_cast<int64_t>(category_offsets[c]) *
                                num_area_ranges +
                            a * num_category_images;

                        // Every task owns these temporary buffers and disjoint
                        // output slices, so workers cannot race on evaluator
                        // state.
                        std::vector<uint64_t> evaluation_indices;
                        std::vector<double> detection_scores;
                        std::vector<uint64_t> all_detection_sorted_indices;
                        std::vector<uint64_t> filtered_detection_sorted_indices;
                        std::vector<uint64_t> image_detection_indices;
                        std::vector<double> precisions, recalls;

                        const int num_valid_ground_truth =
                            BuildSortedDetectionList(
                                evaluations, evaluations_index,
                                num_category_images, maximum_detections,
                                &evaluation_indices, &detection_scores,
                                &all_detection_sorted_indices,
                                &image_detection_indices);

                        if (num_valid_ground_truth == 0) {
                                return;
                        }

                        for (auto m = 0; m < num_max_detections; ++m) {
                                const std::vector<uint64_t>*
                                    detection_sorted_indices =
                                        &all_detection_sorted_indices;
                                if (max_detections[m] != maximum_detections) {
                                        filtered_detection_sorted_indices
                                            .clear();
                                        filtered_detection_sorted_indices
                                            .reserve(
                                                all_detection_sorted_indices
                                                    .size());
                                        for (const auto index :
                                             all_detection_sorted_indices) {
                                                if (image_detection_indices
                                                        [index] <
                                                    static_cast<uint64_t>(
                                                        max_detections[m])) {
                                                        filtered_detection_sorted_indices
                                                            .push_back(index);
                                                }
                                        }
                                        detection_sorted_indices =
                                            &filtered_detection_sorted_indices;
                                }

                                for (auto t = 0; t < num_iou_thresholds; ++t) {
                                        // recalls_out is a flattened vectors
                                        // representing a num_iou_thresholds X
                                        // num_categories X num_area_ranges X
                                        // num_max_detections matrix
                                        const int64_t recalls_out_index =
                                            t * num_categories *
                                                num_area_ranges *
                                                num_max_detections +
                                            c * num_area_ranges *
                                                num_max_detections +
                                            a * num_max_detections + m;

                                        // precisions_out and scores_out are
                                        // flattened vectors representing a
                                        // num_iou_thresholds X
                                        // num_recall_thresholds X
                                        // num_categories X num_area_ranges X
                                        // num_max_detections matrix
                                        const int64_t precisions_out_stride =
                                            num_categories * num_area_ranges *
                                            num_max_detections;
                                        const int64_t precisions_out_index =
                                            t * num_recall_thresholds *
                                                num_categories *
                                                num_area_ranges *
                                                num_max_detections +
                                            c * num_area_ranges *
                                                num_max_detections +
                                            a * num_max_detections + m;

                                        // Only one area task per category
                                        // writes this slice, at the last
                                        // maxDets limit.
                                        const bool collect_scores =
                                            a == 0 && t == iou50_index &&
                                            m == num_max_detections - 1;
                                        ComputePrecisionRecallCurve(
                                            precisions_out_index,
                                            precisions_out_stride,
                                            recalls_out_index,
                                            recall_thresholds, t,
                                            num_iou_thresholds,
                                            num_valid_ground_truth, evaluations,
                                            evaluation_indices,
                                            detection_scores,
                                            *detection_sorted_indices,
                                            image_detection_indices,
                                            &precisions, &recalls,
                                            &precisions_out, &scores_out,
                                            &recalls_out,
                                            collect_scores ? &scores_at_50[c]
                                                           : nullptr);
                                }
                        }
                };

                RunTasks(task_count, accumulate_category_area);
        }

        time_t rawtime;
        struct tm local_time;
        char buffer[200];
        time(&rawtime);

#ifdef _WIN32
        localtime_s(&local_time, &rawtime);
#else
        localtime_r(&rawtime, &local_time);
#endif
        strftime(buffer, 200, "%Y-%m-%d %H:%M:%S", &local_time);

        std::unordered_map<std::string, double> matched;

        for (const auto& eval : evaluations) {
                for (const auto& matched_annotation :
                     eval.matched_annotations) {
                        std::string key =
                            std::to_string(matched_annotation.dt_id) + "_" +
                            std::to_string(matched_annotation.gt_id);

                        if (matched.find(key) != matched.end()) {
                                if (matched[key] < matched_annotation.iou) {
                                        matched[key] = matched_annotation.iou;
                                }
                        } else {
                                matched[key] = matched_annotation.iou;
                        }
                }
        }

        std::vector<int64_t> counts = {num_iou_thresholds,
                                       num_recall_thresholds, num_categories,
                                       num_area_ranges, num_max_detections};

        std::vector<int64_t> recall_counts = {num_iou_thresholds,
                                              num_categories, num_area_ranges,
                                              num_max_detections};
        std::vector<int64_t> matches_shape = {
            num_iou_thresholds * num_area_ranges, -1};

        py::list raw_scores;
        for (const auto& scores : scores_at_50) {
                const auto& tp = scores.true_positives;
                const auto& fp = scores.false_positives;
                raw_scores.append(py::make_tuple(
                    scores.num_ground_truth, py::array(tp.size(), tp.data()),
                    py::array(fp.size(), fp.data())));
        }

        return py::dict(
            "params"_a = params, "counts"_a = counts,
            "date"_a = py::str(buffer),
            "_scores_at_50"_a = py::make_tuple(iou50_index, raw_scores),

            "matched"_a = matched,

            // precision and scores are num_iou_thresholds X
            // num_recall_thresholds X num_categories X num_area_ranges X
            // num_max_detections
            "precision"_a =
                py::array(precisions_out.size(), precisions_out.data())
                    .reshape(counts),
            "scores"_a =
                py::array(scores_out.size(), scores_out.data()).reshape(counts),

            // recall is num_iou_thresholds X num_categories X num_area_ranges X
            // num_max_detections
            "recall"_a = py::array(recalls_out.size(), recalls_out.data())
                             .reshape(recall_counts),
            "evaluations_size"_a = evaluations_size);
}

py::dict Accumulate(const py::object& params,
                    const std::vector<ImageEvaluation>& evaluations) {
        const std::size_t num_categories =
            params.attr("useCats").cast<int>() == 1
                ? py::len(params.attr("catIds"))
                : 1;
        const std::size_t num_images = py::len(params.attr("imgIds"));

        std::vector<std::size_t> category_offsets(num_categories + 1);
        for (std::size_t c = 0; c <= num_categories; ++c) {
                category_offsets[c] = c * num_images;
        }
        return AccumulateCategories(params, evaluations, category_offsets,
                                    evaluations.size());
}

py::dict EvaluateAccumulate(const py::object& params, const py::dict& ious,
                            const LightweightDataset& gt_dataset,
                            const LightweightDataset& dt_dataset,
                            const std::vector<ObjectId>& img_ids,
                            const std::vector<ObjectId>& cat_ids,
                            bool useCats) {
        const std::vector<int> max_detections =
            list_to_vec<int>(params.attr("maxDets"));
        const std::vector<std::array<double, 2>> area_ranges =
            list_to_vec<std::array<double, 2>>(params.attr("areaRng"));
        const std::vector<double> iou_thresholds =
            list_to_vec<double>(params.attr("iouThrs"));

        const std::size_t num_area_ranges = area_ranges.size();
        const std::size_t num_categories = useCats ? cat_ids.size() : 1;

        // Large-vocabulary datasets annotate few categories in each image, so
        // visit only the image/category pairs that hold something instead of
        // allocating results for every combination. Keys are (category index,
        // image index), which iterates in the order AccumulateCategories()
        // reads.
        std::map<std::pair<std::size_t, std::size_t>,
                 std::vector<std::vector<double>>>
            pair_ious;
        {
                std::unordered_map<ObjectIdValue, std::size_t> image_indices;
                std::unordered_map<ObjectIdValue, std::size_t> category_indices;
                for (std::size_t i = 0; i < img_ids.size(); ++i) {
                        image_indices.emplace(img_ids[i].value, i);
                }
                for (std::size_t c = 0; c < cat_ids.size(); ++c) {
                        // Merged categories share index 0.
                        category_indices.emplace(cat_ids[c].value,
                                                 useCats ? c : 0);
                }

                for (const LightweightDataset* dataset :
                     {&gt_dataset, &dt_dataset}) {
                        for (const auto& key : dataset->keys()) {
                                const auto image =
                                    image_indices.find(key.first);
                                const auto category =
                                    category_indices.find(key.second);
                                if (image != image_indices.end() &&
                                    category != category_indices.end()) {
                                        pair_ious.try_emplace(
                                            {category->second, image->second});
                                }
                        }
                }

                for (const auto& item : ious) {
                        const auto key = item.first.cast<py::tuple>();
                        const auto image =
                            image_indices.find(key[0].cast<ObjectId>().value);
                        const auto category_id = key[1].cast<ObjectId>();
                        const auto category =
                            category_indices.find(category_id.value);
                        if (image == image_indices.end() ||
                            (useCats && category == category_indices.end())) {
                                throw std::runtime_error(
                                    "ious contains an image or category that "
                                    "is not evaluated.");
                        }
                        pair_ious[{useCats ? category->second : 0,
                                   image->second}] =
                            item.second
                                .cast<std::vector<std::vector<double>>>();
                }
        }

        std::vector<std::size_t> category_offsets(num_categories + 1, 0);
        for (const auto& pair : pair_ious) {
                ++category_offsets[pair.first.first + 1];
        }
        std::partial_sum(category_offsets.begin(), category_offsets.end(),
                         category_offsets.begin());

        std::vector<ImageEvaluation> evaluations(pair_ious.size() *
                                                 num_area_ranges);
        {
                // Convert Python-backed annotations before evaluation so the
                // matching loop reads only stable C++ values.
                struct PairInstances {
                        std::size_t category;
                        std::size_t image;
                        std::vector<InstanceAnnotation> ground_truth;
                        std::vector<InstanceAnnotation> detections;
                        const std::vector<std::vector<double>>* ious;
                };
                const auto load_instances =
                    [&](const LightweightDataset& dataset, const std::size_t i,
                        const std::size_t c) {
                            return useCats
                                       ? dataset.get_cpp_annotations(img_ids[i],
                                                                     cat_ids[c])
                                       : dataset
                                             .get_cpp_instances({img_ids[i]},
                                                                cat_ids, false)
                                             .front()
                                             .front();
                    };
                std::vector<PairInstances> pairs;
                pairs.reserve(pair_ious.size());
                for (const auto& pair : pair_ious) {
                        const auto [c, i] = pair.first;
                        pairs.push_back({c, i, load_instances(gt_dataset, i, c),
                                         load_instances(dt_dataset, i, c),
                                         &pair.second});
                }

                RunTasks(pairs.size(), [&](const std::size_t task_index) {
                        const PairInstances& pair = pairs[task_index];
                        const std::size_t first_pair =
                            category_offsets[pair.category];
                        EvaluateImageCategory(
                            area_ranges, max_detections.back(), iou_thresholds,
                            pair.ground_truth, pair.detections, *pair.ious,
                            static_cast<int>(pair.image),
                            static_cast<int>(pair.category),
                            img_ids[pair.image],
                            useCats ? &cat_ids[pair.category] : nullptr,
                            &evaluations[first_pair * num_area_ranges +
                                         task_index - first_pair],
                            category_offsets[pair.category + 1] - first_pair);
                });
        }
        pair_ious.clear();

        return AccumulateCategories(
            params, evaluations, category_offsets,
            img_ids.size() * num_area_ranges * num_categories);
}

// Computes the Area Under Curve (AUC) for precision-recall.
// Uses the trapezoidal rule by accumulating area increments for each recall
// step with corresponding precision. Ensures that precision is monotonically
// non-increasing. Arguments:
//   recall_list: vector of recall values (must be sorted in increasing order)
//   precision_list: vector of precision values (same size as recall_list)
long double calc_auc(const std::vector<long double>& recall_list,
                     const std::vector<long double>& precision_list) {
        // Make a copy of precision_list to enforce monotonicity.
        std::vector<long double> mpre = precision_list;

        // Ensure precision is monotonically non-increasing, right to left.
        for (size_t i = mpre.size(); i-- > 1;)  // i from size-1 down to 1
        {
                mpre[i - 1] = std::max(mpre[i - 1], mpre[i]);
        }

        long double result = 0;

        // Calculate area under the curve using the modified precision.
        for (size_t i = 1; i < recall_list.size(); ++i) {
                if (recall_list[i - 1] != recall_list[i]) {
                        result +=
                            (recall_list[i] - recall_list[i - 1]) * mpre[i];
                }
        }

        return result;
}

}  // namespace COCOeval

}  // namespace coco_eval
