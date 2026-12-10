// A global bundle adjustment of one map with planarity, heading and odometry priors added to the
// reprojection edges (a post-pass on a loaded atlas; not part of upstream ORB-SLAM3).
#ifndef ORB_SLAM3_CONSTRAINEDBA_H
#define ORB_SLAM3_CONSTRAINEDBA_H

#include <vector>

#include <Eigen/Core>

namespace ORB_SLAM3
{

class Map;

// Keyframes are named by their timestamps (a keyframe that is not in the map is ignored).
// Angles are radians, lengths metres. Each prior type is on only if its flag is set.
struct ConstraintPriors
{
    // Unary, per keyframe: camera height above the map's median (constant) and pitch and roll
    // against the map's vertical axis (the mean of the cameras' down vectors), both zero.
    bool planarity = false;
    double sigma_height = 0.01, sigma_pitch = 0.0174533, sigma_roll = 0.0174533;

    // Unary, per keyframe in ``heading_times``: the yaw about the vertical axis pulled to the
    // nearest multiple of 90 degrees from an axis offset, the circular mean (period 90 degrees) of
    // those keyframes' yaws. Huber kernel (``heading_huber``, in sigmas).
    bool heading = false;
    double sigma_heading = 0.0349066, heading_huber = 1.0;
    std::vector<double> heading_times;

    // Binary, ``odometry_from[i]`` to ``odometry_to[i]``: the planar pose (ahead, left, yaw
    // counter-clockwise) of the second camera in the first's frame, ``odometry_z[i]``, with the
    // standard deviations ``odometry_sigma[i]`` of its three components.
    bool odometry = false;
    std::vector<double> odometry_from, odometry_to;
    std::vector<Eigen::Vector3d> odometry_z, odometry_sigma;
};

enum EdgeType { REPROJECTION = 0, PLANARITY, HEADING, ODOMETRY, EDGE_TYPES };

struct EdgeCost
{
    double chi2 = 0.0;    // the sum of the edges' squared whitened errors, without the robust kernel
    double robust = 0.0;  // the same under the edges' robust kernels (what is minimised, times 1)
    double median = 0.0;  // the median edge's squared whitened error
    size_t count = 0;
    size_t behind = 0;    // reprojection edges whose point is not in front of the camera
};

struct ConstrainedBAResult
{
    EdgeCost before[EDGE_TYPES], after[EDGE_TYPES];
    Eigen::Vector3d down = Eigen::Vector3d::Zero();  // the map's vertical axis, pointing down
    double height = 0.0;                             // the median camera height
    double heading_offset = 0.0;                     // the axis offset, radians
    size_t keyframes = 0, points = 0;
    int iterations = 0;
    std::vector<double> trace;  // the robust chi2 of the whole graph after each iteration
};

// Optimises every keyframe and map point of ``map`` (none fixed) and applies the result.
ConstrainedBAResult ConstrainedBundleAdjustment(Map* map, int iterations, const ConstraintPriors& priors);

}  // namespace ORB_SLAM3

#endif
