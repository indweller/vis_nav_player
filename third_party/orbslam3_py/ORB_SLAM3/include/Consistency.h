// Read-only consistency score of a map (reprojection chi2 of its observations) and the event log of
// loop closures, merges and global BAs that uses it (to $ORB_SIM3_LOG; not part of upstream ORB-SLAM3).
#ifndef ORB_SLAM3_CONSISTENCY_H
#define ORB_SLAM3_CONSISTENCY_H

#include <map>
#include <memory>
#include <set>
#include <string>

#include <Eigen/Core>
#include <unistd.h>
#include "Thirdparty/Sophus/sophus/geometry.hpp"

namespace ORB_SLAM3
{

class Atlas;
class KeyFrame;
class LocalMapping;
class Map;
class MapPoint;

struct MapScore
{
    long id = -1;
    size_t keyframes = 0, points = 0;
    size_t edges = 0;   // observations: one per (map point, keyframe) of the map
    size_t behind = 0;  // observations whose point is not in front of the keyframe's camera
    double median = 0.0;  // median squared whitened reprojection error (3 residuals: stereo, 2: mono)
};

// The score of ``map``; with ``group``, also the one of the observations of the keyframes in it
// (``in``), ``out`` being those of the others.
MapScore ConsistencyScore(Map* map, const std::set<KeyFrame*>* group = nullptr, MapScore* in = nullptr,
                          MapScore* out = nullptr);

// Poses and positions of every map of the atlas at one moment.
struct Snapshot
{
    std::map<KeyFrame*, std::pair<Sophus::SE3f, long>> keyframes;  // Tcw, map id
    std::map<MapPoint*, std::pair<Eigen::Vector3f, long>> points;  // position, map id
};

// Whether $ORB_SIM3_LOG is set: the events below do nothing otherwise.
bool EventLogEnabled();

// Waits for local mapping to be stopped (stopping it if nobody asked to) and releases it again
// on destruction only if it was stopped here.
class MappingPause
{
public:
    explicit MappingPause(LocalMapping* mapper);
    ~MappingPause();
    bool mine() const { return mine_; }

private:
    LocalMapping* mapper_;
    bool mine_ = false;
};

// Logs "cons <event>_begin": the score of every map and ``detail``; returns the snapshot for end.
std::shared_ptr<Snapshot> EventBegin(Atlas* atlas, const std::string& event, const std::string& detail);
// Logs "cons <event>_end" (the same, and what moved since the snapshot ``before``).
void EventEnd(Atlas* atlas, const std::string& event, const std::string& detail,
              const std::shared_ptr<Snapshot>& before);

}  // namespace ORB_SLAM3

#endif
