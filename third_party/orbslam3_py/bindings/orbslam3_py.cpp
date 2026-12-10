// Python bindings for the patched ORB-SLAM3 (monocular, or RGB-D with Sensor.RGBD). See README.md.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include <opencv2/core/core.hpp>

#include "Atlas.h"
#include "CullStats.h"
#include "KeyFrame.h"
#include "KeyFrameDatabase.h"
#include "LocalMapping.h"
#include "Map.h"
#include "Converter.h"
#include "ConstrainedBA.h"
#include "Consistency.h"
#include "MapPoint.h"
#include "ORBmatcher.h"
#include "Optimizer.h"
#include "Sim3Solver.h"
#include "System.h"
#include "Tracking.h"

namespace py = pybind11;
using namespace ORB_SLAM3;

namespace
{

const char* state_name(int s)
{
    switch (s) {
        case Tracking::SYSTEM_NOT_READY: return "SYSTEM_NOT_READY";
        case Tracking::NO_IMAGES_YET: return "NO_IMAGES_YET";
        case Tracking::NOT_INITIALIZED: return "NOT_INITIALIZED";
        case Tracking::OK: return "OK";
        case Tracking::RECENTLY_LOST: return "RECENTLY_LOST";
        case Tracking::LOST: return "LOST";
        case Tracking::OK_KLT: return "OK_KLT";
    }
    return "UNKNOWN";
}

// ".osa" is appended by ORB-SLAM3; accept either spelling.
std::string atlas_prefix(std::string path)
{
    const std::string ext = ".osa";
    if (path.size() > ext.size() && path.compare(path.size() - ext.size(), ext.size(), ext) == 0)
        path.erase(path.size() - ext.size());
    return path;
}

class Slam
{
public:
    Slam(std::string vocabulary, std::string settings, std::string load_atlas,
         System::eSensor sensor)
        : vocabulary_(std::move(vocabulary)), settings_(std::move(settings)), sensor_(sensor)
    {
        start(atlas_prefix(std::move(load_atlas)));
    }

    ~Slam() { stop(); }

    // Returns the camera pose Tcw (4x4) when the frame is tracked (state OK), else None.
    py::object track_monocular(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> image,
                               double timestamp)
    {
        require();
        py::buffer_info b = image.request();
        int type;
        if (b.ndim == 2)
            type = CV_8UC1;
        else if (b.ndim == 3 && b.shape[2] == 3)
            type = CV_8UC3;
        else
            throw std::invalid_argument("image must be HxW or HxWx3 uint8");
        cv::Mat im(static_cast<int>(b.shape[0]), static_cast<int>(b.shape[1]), type, b.ptr);
        Sophus::SE3f tcw;
        {
            py::gil_scoped_release release;
            tcw = system_->TrackMonocular(im, timestamp);
        }
        last_pose_ = tcw;
        if (system_->GetTrackingState() != Tracking::OK)
            return py::none();
        return matrix(tcw);
    }

    // Sensor.RGBD only: like track_monocular, with the depth image (HxW float32, metres; 0 where
    // unknown; the settings' DepthMapFactor is applied to it).
    py::object track_rgbd(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> image,
                          py::array_t<float, py::array::c_style | py::array::forcecast> depth,
                          double timestamp)
    {
        require();
        if (sensor_ != System::RGBD)
            throw std::runtime_error("track_rgbd needs a system made with Sensor.RGBD");
        py::buffer_info b = image.request(), d = depth.request();
        if (b.ndim != 3 || b.shape[2] != 3)
            throw std::invalid_argument("image must be HxWx3 uint8");
        if (d.ndim != 2 || d.shape[0] != b.shape[0] || d.shape[1] != b.shape[1])
            throw std::invalid_argument("depth must be HxW float32, the image's size");
        cv::Mat im(static_cast<int>(b.shape[0]), static_cast<int>(b.shape[1]), CV_8UC3, b.ptr);
        cv::Mat dm(static_cast<int>(d.shape[0]), static_cast<int>(d.shape[1]), CV_32FC1, d.ptr);
        Sophus::SE3f tcw;
        {
            py::gil_scoped_release release;
            tcw = system_->TrackRGBD(im, dm, timestamp);
        }
        last_pose_ = tcw;
        if (system_->GetTrackingState() != Tracking::OK)
            return py::none();
        return matrix(tcw);
    }

    // What TrackMonocular returned for the last frame, whatever the state (4x4 Tcw).
    py::array get_frame_pose()
    {
        require();
        return matrix(last_pose_);
    }

    // "keypoints": every keypoint ORB extracted from the last frame (whatever its state).
    // Tracking.LogGeometry: pixel positions (N,2) of the last frame's points matched before the
    // local-map search ("pre"), matched and inlier at the end ("tracked"), and the local-map points
    // projected into the frame and searched ("cand", with "cand_matched" 0/1).
    py::dict tracking_geometry()
    {
        require();
        const Tracking::Geometry& g = system_->GetTracker()->mGeom;
        auto pts = [](const std::vector<cv::Point2f>& v) {
            py::array_t<float> a({static_cast<py::ssize_t>(v.size()), static_cast<py::ssize_t>(2)});
            auto r = a.mutable_unchecked<2>();
            for (size_t i = 0; i < v.size(); ++i) {
                r(i, 0) = v[i].x;
                r(i, 1) = v[i].y;
            }
            return a;
        };
        py::dict d;
        d["pre"] = pts(g.pre);
        d["tracked"] = pts(g.tracked);
        d["cand"] = pts(g.cand);
        py::array_t<unsigned char> m(static_cast<py::ssize_t>(g.candMatched.size()));
        std::copy(g.candMatched.begin(), g.candMatched.end(), m.mutable_data());
        d["cand_matched"] = m;
        std::vector<cv::Point2f> keys;
        for (const cv::KeyPoint& k : system_->GetTrackedKeyPointsUn())
            keys.push_back(k.pt);
        d["keypoints"] = pts(keys);
        return d;
    }

    // The last relocalisation attempt: "frame" (the frame's id, -1 before the first attempt: a new value
    // is a new attempt), "kfs" and "maps" of its candidate keyframes, the most PnP "inliers", "good"
    // (the most inliers of a pose optimisation), "accepted" and the "map" it landed in.
    py::dict last_relocalization()
    {
        require();
        const Tracking::Reloc& r = system_->GetTracker()->mReloc;
        py::dict d;
        d["frame"] = r.frame;
        d["kfs"] = r.kfs;
        d["maps"] = r.maps;
        d["inliers"] = r.inliers;
        d["good"] = r.good;
        d["accepted"] = r.accepted;
        d["map"] = r.map;
        return d;
    }

    // (distinct keyframes, BoW entries) in the keyframe database.
    std::pair<size_t, size_t> keyframe_db_stats()
    {
        require();
        size_t keyframes = 0, entries = 0;
        system_->GetKeyFrameDatabase()->Stats(keyframes, entries);
        return {keyframes, entries};
    }

    std::string tracking_state()
    {
        require();
        return state_name(system_->GetTrackingState());
    }

    void activate_localization_mode() { require(); system_->ActivateLocalizationMode(); }
    void deactivate_localization_mode() { require(); system_->DeactivateLocalizationMode(); }
    void change_dataset() { require(); system_->ChangeDataset(); }

    bool is_local_mapping_idle()
    {
        require();
        return system_->GetLocalMapper()->IsIdle();
    }

    // Loop closing is idle: no keyframe waits for it, and local mapping is not stopped (it is while a
    // loop or a merge is being corrected).
    bool is_loop_closing_idle()
    {
        require();
        return !system_->GetLoopCloser()->HasPendingKeyFrames() && !system_->GetLocalMapper()->isStopped();
    }

    bool is_running_gba()
    {
        require();
        return system_->GetLoopCloser()->isRunningGBA();
    }

    std::vector<std::tuple<unsigned long, int, int>> list_maps()
    {
        require();
        std::vector<std::tuple<unsigned long, int, int>> out;
        for (Map* m : system_->GetAtlas()->GetAllMaps())
            out.emplace_back(m->GetId(), static_cast<int>(m->GetAllKeyFrames().size()),
                             static_cast<int>(m->GetAllMapPoints().size()));
        return out;
    }

    long current_map_id()
    {
        require();
        Map* m = system_->GetAtlas()->GetCurrentMap();
        return m ? static_cast<long>(m->GetId()) : -1;
    }

    // Only call while local mapping is idle and no frame is being tracked.
    void set_active_map(unsigned long id)
    {
        require();
        for (Map* m : system_->GetAtlas()->GetAllMaps())
            if (m->GetId() == id) {
                system_->GetAtlas()->ChangeMap(m);
                return;
            }
        throw std::out_of_range("no map with id " + std::to_string(id));
    }

    // (map_ids [N] int64, timestamps [N] float64, Tcw [N,4,4] float32), bad keyframes skipped.
    py::tuple get_all_keyframes()
    {
        require();
        std::vector<long> ids;
        std::vector<double> ts;
        std::vector<float> poses;
        for (Map* m : system_->GetAtlas()->GetAllMaps())
            for (KeyFrame* kf : m->GetAllKeyFrames()) {
                if (!kf || kf->isBad())
                    continue;
                ids.push_back(static_cast<long>(m->GetId()));
                ts.push_back(kf->mTimeStamp);
                const Eigen::Matrix4f t = kf->GetPose().matrix();
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c)
                        poses.push_back(t(r, c));
            }
        const py::ssize_t n = static_cast<py::ssize_t>(ids.size());
        return py::make_tuple(to_array(ids, {n}), to_array(ts, {n}), to_array(poses, {n, 4, 4}));
    }

    // (map_ids [N] int64, xyz [N,3] float32), bad points skipped.
    py::tuple get_all_map_points()
    {
        require();
        std::vector<long> ids;
        std::vector<float> xyz;
        for (Map* m : system_->GetAtlas()->GetAllMaps())
            for (MapPoint* p : m->GetAllMapPoints()) {
                if (!p || p->isBad())
                    continue;
                const Eigen::Vector3f w = p->GetWorldPos();
                ids.push_back(static_cast<long>(m->GetId()));
                xyz.insert(xyz.end(), {w(0), w(1), w(2)});
            }
        const py::ssize_t n = static_cast<py::ssize_t>(ids.size());
        return py::make_tuple(to_array(ids, {n}), to_array(xyz, {n, 3}));
    }

    // (timestamps [N] float64, map_ids [N] int64, Tcw [N,4,4] float32) of every frame tracked so far,
    // as SaveTrajectory computes it: the relative pose to its reference keyframe composed with that
    // keyframe's current pose (a culled keyframe is replaced by its nearest live ancestor). Frames
    // lost, or whose reference is gone, are skipped. Call while local mapping is idle.
    py::tuple get_trajectory()
    {
        require();
        Tracking* t = system_->GetTracker();
        std::vector<double> ts;
        std::vector<long> ids;
        std::vector<float> poses;
        auto ref = t->mlpReferences.begin();
        auto time = t->mlFrameTimes.begin();
        auto lost = t->mlbLost.begin();
        for (auto rel = t->mlRelativeFramePoses.begin(); rel != t->mlRelativeFramePoses.end();
             ++rel, ++ref, ++time, ++lost) {
            KeyFrame* kf = *ref;
            if (*lost || !kf)
                continue;
            Sophus::SE3f trw;
            while (kf && kf->isBad()) {
                trw = trw * kf->mTcp;
                kf = kf->GetParent();
            }
            if (!kf)
                continue;
            const Eigen::Matrix4f m = ((*rel) * trw * kf->GetPose()).matrix();
            ts.push_back(*time);
            ids.push_back(static_cast<long>(kf->GetMap()->GetId()));
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    poses.push_back(m(r, c));
        }
        const py::ssize_t n = static_cast<py::ssize_t>(ts.size());
        return py::make_tuple(to_array(ts, {n}), to_array(ids, {n}), to_array(poses, {n, 4, 4}));
    }

    // Global bundle adjustment of the current map (all keyframes and points, the origin keyframe
    // fixed); the optimised poses and points are applied. Call while local mapping is idle.
    void global_ba(int iterations)
    {
        require();
        Map* m = system_->GetAtlas()->GetCurrentMap();
        if (!m || !m->GetOriginKF())
            throw std::runtime_error("no current map");
        Optimizer::GlobalBundleAdjustemnt(m, iterations, nullptr, m->GetOriginKF()->mnId);
    }

    // A global bundle adjustment of the map of the earliest keyframe (the spawn map), with prior
    // edges added to the reprojection edges; every keyframe and point is free and the result is
    // applied. ``priors`` (a type is on if its key is there, angles in radians):
    //   "planarity": {"height", "pitch", "roll"} (sigmas),
    //   "heading": {"sigma", "times": keyframe timestamps [N] float64, "huber"?},
    //   "odometry": {"from": [M] float64, "to": [M] float64 (timestamps), "z": [M,3] (ahead, left, yaw),
    //                "sigma": [M,3]}.
    // Returns the edge types' costs before and after (sum of squared whitened errors, the same under the
    // robust kernels, the median, the edge count, the reprojection edges behind their camera),
    // the vertical axis, the median height, the axis offset and the iterations done.
    py::dict constrained_global_ba(const py::dict& priors, int iterations)
    {
        require();
        Map* m = nullptr;
        double first = 0.0;
        for (Map* candidate : system_->GetAtlas()->GetAllMaps())
            for (KeyFrame* kf : candidate->GetAllKeyFrames())
                if (kf && !kf->isBad() && (!m || kf->mTimeStamp < first)) {
                    m = candidate;
                    first = kf->mTimeStamp;
                }
        if (!m)
            throw std::runtime_error("no keyframes");
        ConstraintPriors p;
        if (priors.contains("planarity")) {
            py::dict d = priors["planarity"];
            p.planarity = true;
            p.sigma_height = d["height"].cast<double>();
            p.sigma_pitch = d["pitch"].cast<double>();
            p.sigma_roll = d["roll"].cast<double>();
        }
        if (priors.contains("heading")) {
            py::dict d = priors["heading"];
            p.heading = true;
            p.sigma_heading = d["sigma"].cast<double>();
            if (d.contains("huber"))
                p.heading_huber = d["huber"].cast<double>();
            p.heading_times = d["times"].cast<std::vector<double>>();
        }
        if (priors.contains("odometry")) {
            py::dict d = priors["odometry"];
            p.odometry = true;
            p.odometry_from = d["from"].cast<std::vector<double>>();
            p.odometry_to = d["to"].cast<std::vector<double>>();
            auto z = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(d["z"]);
            auto s = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(d["sigma"]);
            const size_t n = p.odometry_from.size();
            if (!z || !s || z.size() != static_cast<py::ssize_t>(3 * n) || s.size() != static_cast<py::ssize_t>(3 * n) ||
                p.odometry_to.size() != n)
                throw std::runtime_error("odometry: from, to, z and sigma must be [M], [M], [M,3], [M,3]");
            for (size_t i = 0; i < n; ++i) {
                p.odometry_z.emplace_back(z.data()[3 * i], z.data()[3 * i + 1], z.data()[3 * i + 2]);
                p.odometry_sigma.emplace_back(s.data()[3 * i], s.data()[3 * i + 1], s.data()[3 * i + 2]);
            }
        }
        ConstrainedBAResult r;
        {
            py::gil_scoped_release release;
            r = ConstrainedBundleAdjustment(m, iterations, p);
        }
        auto cost_dict = [](const EdgeCost& c) {
            py::dict d;
            d["chi2"] = c.chi2;
            d["robust"] = c.robust;
            d["median"] = c.median;
            d["count"] = c.count;
            d["behind"] = c.behind;
            return d;
        };
        const char* names[EDGE_TYPES] = {"reprojection", "planarity", "heading", "odometry"};
        py::dict before, after;
        for (int t = 0; t < EDGE_TYPES; ++t) {
            before[names[t]] = cost_dict(r.before[t]);
            after[names[t]] = cost_dict(r.after[t]);
        }
        py::dict out;
        out["before"] = before;
        out["after"] = after;
        out["down"] = py::make_tuple(r.down.x(), r.down.y(), r.down.z());
        out["height"] = r.height;
        out["heading_offset"] = r.heading_offset;
        out["keyframes"] = r.keyframes;
        out["points"] = r.points;
        out["iterations"] = r.iterations;
        out["trace"] = r.trace;
        return out;
    }

    // The consistency score of every map with keyframes: [(map id, keyframes, points, observations,
    // observations behind their camera, median squared whitened reprojection error)].
    py::list consistency()
    {
        require();
        py::list out;
        for (Map* m : system_->GetAtlas()->GetAllMaps()) {
            if (!m || m->GetAllKeyFrames().empty())
                continue;
            const MapScore s = ConsistencyScore(m);
            out.append(py::make_tuple(s.id, s.keyframes, s.points, s.edges, s.behind, s.median));
        }
        return out;
    }

    // The covisibility and loop graph of every map: (keyframe ids [N] int64, timestamps [N] float64,
    // covisibility edges [E,3] int64 (id a < id b, shared points), loop and merge edges [L,2] int64).
    py::tuple get_graph()
    {
        require();
        std::vector<long> ids, cov, loops;
        std::vector<double> ts;
        for (Map* m : system_->GetAtlas()->GetAllMaps())
            for (KeyFrame* kf : m->GetAllKeyFrames()) {
                if (!kf || kf->isBad())
                    continue;
                ids.push_back(static_cast<long>(kf->mnId));
                ts.push_back(kf->mTimeStamp);
                for (KeyFrame* o : kf->GetConnectedKeyFrames())
                    if (o && !o->isBad() && o->mnId > kf->mnId)
                        cov.insert(cov.end(), {static_cast<long>(kf->mnId), static_cast<long>(o->mnId),
                                               static_cast<long>(kf->GetWeight(o))});
                std::set<KeyFrame*> edges = kf->GetLoopEdges();
                for (KeyFrame* o : kf->GetMergeEdges())
                    edges.insert(o);
                for (KeyFrame* o : edges)
                    if (o && !o->isBad() && o->mnId > kf->mnId)
                        loops.insert(loops.end(), {static_cast<long>(kf->mnId), static_cast<long>(o->mnId)});
            }
        const py::ssize_t n = static_cast<py::ssize_t>(ids.size());
        return py::make_tuple(to_array(ids, {n}), to_array(ts, {n}),
                              to_array(cov, {static_cast<py::ssize_t>(cov.size() / 3), 3}),
                              to_array(loops, {static_cast<py::ssize_t>(loops.size() / 2), 2}));
    }

    // The map points two keyframes (by id) both observe, per pair of ``a`` and ``b``.
    std::vector<int> shared_points(const std::vector<long>& a, const std::vector<long>& b)
    {
        require();
        std::map<long, KeyFrame*> by_id;
        for (Map* m : system_->GetAtlas()->GetAllMaps())
            for (KeyFrame* kf : m->GetAllKeyFrames())
                if (kf && !kf->isBad())
                    by_id[static_cast<long>(kf->mnId)] = kf;
        std::vector<int> out(a.size(), 0);
        for (size_t k = 0; k < a.size(); ++k) {
            auto ia = by_id.find(a[k]), ib = by_id.find(b[k]);
            if (ia == by_id.end() || ib == by_id.end())
                continue;
            const std::set<MapPoint*> pa = ia->second->GetMapPoints(), pb = ib->second->GetMapPoints();
            for (MapPoint* p : pa)
                out[k] += p && !p->isBad() && pb.count(p);
        }
        return out;
    }

    // Offline loop closing of the current map (local mapping idle, nothing being tracked).
    // For every keyframe the keyframe database proposes ``candidates`` keyframes over the whole
    // map (its covisible neighbours and the keyframes within ``min_gap`` ids excluded); a candidate pair at least ``min_gap`` keyframe ids
    // apart is verified by SearchByBoW (``min_bow`` matches) and a 3D-3D RANSAC of the matched map
    // points (SE(3), fixed scale) with ``min_inliers`` inliers. A verified pair is accepted when it
    // has ``high_inliers``, or another verified pair within ``near_ids`` ids on both ends implies a
    // world correction within ``agree_m`` and ``agree_deg`` of its own. The accepted pairs are
    // loop edges of OptimizeEssentialGraphLoops, then duplicate map points of the two ends'
    // windows are fused, then a global bundle adjustment (``ba_iterations``).
    py::dict offline_loop_closing(int candidates, int min_gap, int min_bow, int min_inliers,
                                  int high_inliers, int near_ids, double agree_m, double agree_deg,
                                  int window, int ba_iterations)
    {
        require();
        Map* map = system_->GetAtlas()->GetCurrentMap();
        if (!map || !map->GetOriginKF())
            throw std::runtime_error("no current map");
        std::vector<KeyFrame*> kfs;
        for (KeyFrame* kf : map->GetAllKeyFrames())
            if (kf && !kf->isBad())
                kfs.push_back(kf);
        std::sort(kfs.begin(), kfs.end(), [](KeyFrame* a, KeyFrame* b) { return a->mnId < b->mnId; });

        struct Verified {
            KeyFrame* i;       // the later keyframe
            KeyFrame* j;       // the earlier one
            Sophus::SE3f Tij;  // camera-j coordinates into camera-i coordinates
            int inliers;
            Sophus::SE3f correction;  // the world correction of i this loop implies
        };
        std::vector<Verified> verified;
        std::set<std::pair<long, long>> tested;
        long n_candidates = 0, n_bow = 0, n_raw = 0, n_gap = 0, n_other_map = 0;
        ORBmatcher matcher(0.75, true);

        for (KeyFrame* pKF : kfs) {
            std::vector<KeyFrame*> loop_candidates;
            system_->GetKeyFrameDatabase()->DetectOfflineCandidates(pKF, loop_candidates, candidates,
                                                                    min_gap, 0.5f);
            for (KeyFrame* cand : loop_candidates) {
                ++n_raw;
                if (!cand || cand->isBad() || cand->GetMap() != map) {
                    ++n_other_map;
                    continue;
                }
                if (std::labs(static_cast<long>(cand->mnId) - static_cast<long>(pKF->mnId)) < min_gap) {
                    ++n_gap;
                    continue;
                }
                const long lo = std::min(pKF->mnId, cand->mnId), hi = std::max(pKF->mnId, cand->mnId);
                if (!tested.insert({lo, hi}).second)
                    continue;
                ++n_candidates;
                std::vector<MapPoint*> matches;
                if (matcher.SearchByBoW(pKF, cand, matches) < min_bow)
                    continue;
                ++n_bow;
                Sim3Solver solver(pKF, cand, matches, true);
                solver.SetRansacParameters(0.99, min_inliers, 300);
                bool no_more = false, converged = false;
                std::vector<bool> inlier_flags;
                int inliers = 0;
                Eigen::Matrix4f T12 = Eigen::Matrix4f::Identity();
                while (!converged && !no_more)
                    T12 = solver.iterate(20, no_more, inlier_flags, inliers, converged);
                if (!converged)
                    continue;
                // T12 takes the coordinates of the second keyframe (cand) into the first's (pKF)
                Sophus::SE3f T(Eigen::Quaternionf(Eigen::Matrix3f(T12.block<3, 3>(0, 0))),
                               Eigen::Vector3f(T12.block<3, 1>(0, 3)));
                Verified v;
                if (pKF->mnId > cand->mnId) {
                    v = {pKF, cand, T, inliers, Sophus::SE3f()};
                } else {
                    v = {cand, pKF, T.inverse(), inliers, Sophus::SE3f()};
                }
                // i's pose by the loop: Twc_i = Twc_j * Tij^-1
                const Sophus::SE3f Twc_i_pred = v.j->GetPoseInverse() * v.Tij.inverse();
                v.correction = Twc_i_pred * v.i->GetPose();
                verified.push_back(v);
            }
        }

        const double agree_rad = agree_deg * M_PI / 180.0;
        std::vector<char> accept(verified.size(), 0);
        long n_high = 0;
        for (size_t a = 0; a < verified.size(); ++a) {
            if (verified[a].inliers >= high_inliers) {
                accept[a] = 1;
                ++n_high;
                continue;
            }
            for (size_t b = 0; b < verified.size() && !accept[a]; ++b) {
                if (a == b)
                    continue;
                if (std::labs(static_cast<long>(verified[a].i->mnId) - static_cast<long>(verified[b].i->mnId)) > near_ids ||
                    std::labs(static_cast<long>(verified[a].j->mnId) - static_cast<long>(verified[b].j->mnId)) > near_ids)
                    continue;
                const Sophus::SE3f d = verified[a].correction.inverse() * verified[b].correction;
                if (d.translation().norm() <= agree_m && d.so3().log().norm() <= agree_rad)
                    accept[a] = 1;
            }
        }

        std::vector<std::tuple<KeyFrame*, KeyFrame*, g2o::Sim3>> loops;
        std::vector<long> accepted_pairs;
        std::vector<double> accepted_correction;
        for (size_t a = 0; a < verified.size(); ++a) {
            if (!accept[a])
                continue;
            const Verified& v = verified[a];
            const Sophus::SE3f Sji = v.Tij.inverse();  // camera-i coordinates into camera-j
            const Eigen::Matrix3d R = Sji.rotationMatrix().cast<double>();
            loops.emplace_back(v.i, v.j, g2o::Sim3(R, Sji.translation().cast<double>(), 1.0));
            accepted_pairs.insert(accepted_pairs.end(), {static_cast<long>(v.i->mnId),
                                                         static_cast<long>(v.j->mnId), v.inliers});
            accepted_correction.push_back(v.correction.translation().norm());
            accepted_correction.push_back(v.correction.so3().log().norm() * 180.0 / M_PI);
        }

        long n_fused = 0;
        if (!loops.empty()) {
            Optimizer::OptimizeEssentialGraphLoops(map, loops, true);
            ORBmatcher fuser(0.8);
            auto neighbourhood = [&](KeyFrame* kf) {
                std::vector<KeyFrame*> w{kf};
                for (KeyFrame* o : kf->GetBestCovisibilityKeyFrames(window))
                    if (o && !o->isBad())
                        w.push_back(o);
                return w;
            };
            auto points_of = [&](const std::vector<KeyFrame*>& w) {
                std::set<MapPoint*> seen;
                std::vector<MapPoint*> out;
                for (KeyFrame* kf : w)
                    for (MapPoint* p : kf->GetMapPointMatches())
                        if (p && !p->isBad() && seen.insert(p).second)
                            out.push_back(p);
                return out;
            };
            auto fuse = [&](const std::vector<KeyFrame*>& into, const std::vector<MapPoint*>& points) {
                for (KeyFrame* kf : into) {
                    if (kf->isBad())
                        continue;
                    const Sophus::SE3d Tcw = kf->GetPose().cast<double>();
                    g2o::Sim3 g(Tcw.unit_quaternion(), Tcw.translation(), 1.0);
                    Sophus::Sim3f Scw = Converter::toSophus(g);
                    std::vector<MapPoint*> replace(points.size(), static_cast<MapPoint*>(nullptr));
                    fuser.Fuse(kf, Scw, points, 4, replace);
                    unique_lock<mutex> lock(map->mMutexMapUpdate);
                    for (size_t k = 0; k < points.size(); ++k)
                        if (replace[k] && !replace[k]->isBad() && !points[k]->isBad()) {
                            replace[k]->Replace(points[k]);
                            ++n_fused;
                        }
                }
            };
            for (const auto& loop : loops) {
                const std::vector<KeyFrame*> wi = neighbourhood(std::get<0>(loop));
                const std::vector<KeyFrame*> wj = neighbourhood(std::get<1>(loop));
                fuse(wi, points_of(wj));
                fuse(wj, points_of(wi));
                for (KeyFrame* kf : wi)
                    if (!kf->isBad())
                        kf->UpdateConnections();
                for (KeyFrame* kf : wj)
                    if (!kf->isBad())
                        kf->UpdateConnections();
            }
            for (const auto& loop : loops) {
                std::get<0>(loop)->AddLoopEdge(std::get<1>(loop));
                std::get<1>(loop)->AddLoopEdge(std::get<0>(loop));
            }
            Optimizer::GlobalBundleAdjustemnt(map, ba_iterations, nullptr, map->GetOriginKF()->mnId);
        }

        py::dict out;
        out["database_loop_candidates"] = n_raw;
        out["skipped_other_map"] = n_other_map;
        out["skipped_gap"] = n_gap;
        out["candidates"] = n_candidates;
        out["bow_ok"] = n_bow;
        out["verified"] = static_cast<long>(verified.size());
        out["accepted"] = static_cast<long>(loops.size());
        out["accepted_by_inliers"] = n_high;
        out["fused_points"] = n_fused;
        const py::ssize_t n = static_cast<py::ssize_t>(loops.size());
        out["accepted_pairs"] = to_array(accepted_pairs, {n, 3});
        out["accepted_correction"] = to_array(accepted_correction, {n, 2});
        return out;
    }

    // Writes <path>.osa. Call while local mapping is idle.
    void save_atlas(const std::string& path)
    {
        require();
        if (!system_->SaveAtlasTo(atlas_prefix(path)))
            throw std::runtime_error("could not save atlas to " + path);
    }

    // Replaces the running system by one started from <path>.osa (settings and vocabulary as before).
    void load_atlas(const std::string& path)
    {
        require();
        const std::string prefix = atlas_prefix(path);
        stop();
        start(prefix);
    }

    void shutdown() { stop(); }

private:
    void start(const std::string& load_atlas)
    {
        py::gil_scoped_release release;
        system_.reset(new System(vocabulary_, settings_, sensor_, false, 0, std::string(), load_atlas));
    }

    void stop()
    {
        if (system_) {
            py::gil_scoped_release release;
            system_->Shutdown();
            // ORB-SLAM3 never frees its components; the worker threads are finished by now.
            system_.reset();
        }
    }

    void require()
    {
        if (!system_)
            throw std::runtime_error("system is shut down");
    }

    static py::array matrix(const Sophus::SE3f& t)
    {
        const Eigen::Matrix4f m = t.matrix();
        py::array_t<float> a({4, 4});
        auto r = a.mutable_unchecked<2>();
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                r(i, j) = m(i, j);
        return a;
    }

    template <typename T>
    static py::array to_array(const std::vector<T>& v, std::vector<py::ssize_t> shape)
    {
        py::array_t<T> a(shape);
        std::copy(v.begin(), v.end(), a.mutable_data());
        return a;
    }

    std::string vocabulary_, settings_;
    System::eSensor sensor_;
    std::unique_ptr<System> system_;
    Sophus::SE3f last_pose_;
};

py::dict cull_counters()
{
    CullStats& s = CullStats::get();
    py::dict d;
    d["map_point_culling"] = s.mapPointCulling.load();
    d["keyframe_culling"] = s.keyFrameCulling.load();
    d["created"] = s.created.load();
    d["sim3_rejected"] = s.sim3Rejected.load();
    d["sim3_skipped"] = s.sim3Skipped.load();
    d["local_ba"] = s.localBA.load();
    d["global_ba"] = s.globalBA.load();
    d["loop_closure"] = s.loopClosures.load();
    d["merge"] = s.merges.load();
    return d;
}

void reset_cull_counters()
{
    CullStats& s = CullStats::get();
    s.mapPointCulling = 0;
    s.keyFrameCulling = 0;
    s.created = 0;
    s.sim3Rejected = 0;
    s.sim3Skipped = 0;
    s.localBA = 0;
    s.globalBA = 0;
    s.loopClosures = 0;
    s.merges = 0;
}

}  // namespace

PYBIND11_MODULE(orbslam3_py, m)
{
    m.doc() = "Patched ORB-SLAM3 (monocular): multi-map atlas load, relocalisation into any map, culling counters";

    py::enum_<System::eSensor>(m, "Sensor")
        .value("MONOCULAR", System::MONOCULAR)
        .value("RGBD", System::RGBD);

    py::class_<Slam>(m, "System")
        .def(py::init<std::string, std::string, std::string, System::eSensor>(),
             py::arg("vocabulary"), py::arg("settings"), py::arg("load_atlas") = "",
             py::arg("sensor") = System::MONOCULAR)
        .def("track_monocular", &Slam::track_monocular, py::arg("image"), py::arg("timestamp"))
        .def("track_rgbd", &Slam::track_rgbd, py::arg("image"), py::arg("depth"),
             py::arg("timestamp"))
        .def("tracking_state", &Slam::tracking_state)
        .def("tracking_geometry", &Slam::tracking_geometry)
        .def("get_frame_pose", &Slam::get_frame_pose)
        .def("keyframe_db_stats", &Slam::keyframe_db_stats)
        .def("last_relocalization", &Slam::last_relocalization)
        .def("activate_localization_mode", &Slam::activate_localization_mode)
        .def("deactivate_localization_mode", &Slam::deactivate_localization_mode)
        .def("change_dataset", &Slam::change_dataset)
        .def("is_local_mapping_idle", &Slam::is_local_mapping_idle)
        .def("is_loop_closing_idle", &Slam::is_loop_closing_idle)
        .def("is_running_gba", &Slam::is_running_gba)
        .def("list_maps", &Slam::list_maps)
        .def("current_map_id", &Slam::current_map_id)
        .def("set_active_map", &Slam::set_active_map, py::arg("map_id"))
        .def("get_all_keyframes", &Slam::get_all_keyframes)
        .def("get_all_map_points", &Slam::get_all_map_points)
        .def("get_trajectory", &Slam::get_trajectory)
        .def("get_graph", &Slam::get_graph)
        .def("shared_points", &Slam::shared_points, py::arg("a"), py::arg("b"))
        .def("offline_loop_closing", &Slam::offline_loop_closing, py::arg("candidates") = 10,
             py::arg("min_gap") = 30, py::arg("min_bow") = 30, py::arg("min_inliers") = 25,
             py::arg("high_inliers") = 60, py::arg("near_ids") = 15, py::arg("agree_m") = 0.3,
             py::arg("agree_deg") = 6.0, py::arg("window") = 5, py::arg("ba_iterations") = 20)
        .def("consistency", &Slam::consistency)
        .def("global_ba", &Slam::global_ba, py::arg("iterations") = 10)
        .def("constrained_global_ba", &Slam::constrained_global_ba, py::arg("priors"),
             py::arg("iterations") = 20)
        .def("save_atlas", &Slam::save_atlas, py::arg("path"))
        .def("load_atlas", &Slam::load_atlas, py::arg("path"))
        .def("shutdown", &Slam::shutdown);

    m.def("cull_counters", &cull_counters,
          "map_point_culling / keyframe_culling: MapPoints set bad by LocalMapping::MapPointCulling / "
          "KeyFrameCulling; created: MapPoints added to a map. Process-wide, cumulative.");
    m.def("reset_cull_counters", &reset_cull_counters);
}
