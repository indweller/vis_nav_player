#include "ConstrainedBA.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>

#include "KeyFrame.h"
#include "Map.h"
#include "MapPoint.h"
#include "OptimizableTypes.h"
#include "Thirdparty/g2o/g2o/core/base_binary_edge.h"
#include "Thirdparty/g2o/g2o/core/base_unary_edge.h"
#include "Thirdparty/g2o/g2o/core/block_solver.h"
#include "Thirdparty/g2o/g2o/core/optimization_algorithm_levenberg.h"
#include "Thirdparty/g2o/g2o/core/robust_kernel_impl.h"
#include "Thirdparty/g2o/g2o/core/sparse_optimizer.h"
#include "Thirdparty/g2o/g2o/solvers/linear_solver_eigen.h"
#include "Thirdparty/g2o/g2o/types/types_six_dof_expmap.h"

namespace ORB_SLAM3
{

namespace
{

const double QUARTER_TURN = M_PI / 2;

// The angle in [-45, 45] degrees that ``a`` is from the nearest multiple of 90.
double wrap_quarter(double a) { return a - QUARTER_TURN * std::round(a / QUARTER_TURN); }

double wrap_pi(double a) { return a - 2 * M_PI * std::round(a / (2 * M_PI)); }

// The horizontal frame of the map's vertical axis: the yaw of a camera is the angle of its
// optical axis in the plane spanned by ``a`` (the world z axis's horizontal part) and ``b``
// (-x of a level camera, so the yaw is counter-clockwise as orbslam_nav/frames.py has it).
struct Level
{
    Eigen::Vector3d down, a, b;

    explicit Level(const Eigen::Vector3d& d) : down(d)
    {
        a = Eigen::Vector3d::UnitZ() - d.z() * d;
        a.normalize();
        b = a.cross(d);
    }

    double yaw(const Eigen::Matrix3d& rcw) const
    {
        const Eigen::Vector3d ahead = rcw.row(2).transpose();
        return std::atan2(ahead.dot(b), ahead.dot(a));
    }
};

class EdgePlanarity : public g2o::BaseUnaryEdge<3, Eigen::Vector3d, g2o::VertexSE3Expmap>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    bool read(std::istream&) { return false; }
    bool write(std::ostream&) const { return false; }

    void computeError()
    {
        const g2o::SE3Quat& t = static_cast<const g2o::VertexSE3Expmap*>(_vertices[0])->estimate();
        const Eigen::Matrix3d r = t.rotation().toRotationMatrix();
        const Eigen::Vector3d centre = -r.transpose() * t.translation();
        // The camera's optical axis (pitch) and its x axis (roll) are level when they have no
        // component along the vertical.
        _error << -centre.dot(down) - height, std::asin(std::max(-1.0, std::min(1.0, r.row(2).dot(down)))),
            std::asin(std::max(-1.0, std::min(1.0, r.row(0).dot(down))));
    }

    Eigen::Vector3d down;
    double height = 0.0;
};

class EdgeHeading : public g2o::BaseUnaryEdge<1, double, g2o::VertexSE3Expmap>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    bool read(std::istream&) { return false; }
    bool write(std::ostream&) const { return false; }

    void computeError()
    {
        const g2o::SE3Quat& t = static_cast<const g2o::VertexSE3Expmap*>(_vertices[0])->estimate();
        _error[0] = wrap_quarter(level->yaw(t.rotation().toRotationMatrix()) - offset);
    }

    const Level* level = nullptr;
    double offset = 0.0;
};

class EdgeOdometry : public g2o::BaseBinaryEdge<3, Eigen::Vector3d, g2o::VertexSE3Expmap, g2o::VertexSE3Expmap>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    bool read(std::istream&) { return false; }
    bool write(std::ostream&) const { return false; }

    void computeError()
    {
        const g2o::SE3Quat& a = static_cast<const g2o::VertexSE3Expmap*>(_vertices[0])->estimate();
        const g2o::SE3Quat& b = static_cast<const g2o::VertexSE3Expmap*>(_vertices[1])->estimate();
        const g2o::SE3Quat rel = a * b.inverse();  // the second camera in the first's frame
        const Eigen::Vector3d ahead = rel.rotation().toRotationMatrix().col(2);
        const Eigen::Vector3d planar(rel.translation().z(), -rel.translation().x(), std::atan2(-ahead.x(), ahead.z()));
        _error = planar - _measurement;
        _error[2] = wrap_pi(_error[2]);
    }
};

template <class Edge>
void add_cost(EdgeCost& cost, const std::vector<Edge*>& edges, std::vector<double>& all)
{
    for (Edge* e : edges) {
        e->computeError();
        const double chi2 = e->chi2();
        cost.chi2 += chi2;
        if (e->robustKernel()) {
            Eigen::Vector3d rho;
            e->robustKernel()->robustify(chi2, rho);
            cost.robust += rho[0];
        } else
            cost.robust += chi2;
        all.push_back(chi2);
    }
    cost.count += edges.size();
}

template <class Edge>
size_t count_behind(const std::vector<Edge*>& edges)
{
    size_t n = 0;
    for (Edge* e : edges)
        n += !e->isDepthPositive();
    return n;
}

}  // namespace

ConstrainedBAResult ConstrainedBundleAdjustment(Map* pMap, int nIterations, const ConstraintPriors& priors)
{
    ConstrainedBAResult out;
    std::vector<KeyFrame*> vpKFs;
    std::map<double, KeyFrame*> byTime;
    for (KeyFrame* pKF : pMap->GetAllKeyFrames())
        if (pKF && !pKF->isBad()) {
            vpKFs.push_back(pKF);
            byTime[pKF->mTimeStamp] = pKF;
        }
    std::vector<MapPoint*> vpMP;
    for (MapPoint* pMP : pMap->GetAllMapPoints())
        if (pMP && !pMP->isBad())
            vpMP.push_back(pMP);
    if (vpKFs.empty())
        return out;

    // The map's vertical axis and median camera height.
    Eigen::Vector3d down = Eigen::Vector3d::Zero();
    for (KeyFrame* pKF : vpKFs)
        down += pKF->GetPose().rotationMatrix().cast<double>().row(1).transpose();
    down.normalize();
    const Level level(down);
    std::vector<double> heights;
    for (KeyFrame* pKF : vpKFs)
        heights.push_back(-pKF->GetCameraCenter().cast<double>().dot(down));
    std::nth_element(heights.begin(), heights.begin() + heights.size() / 2, heights.end());
    out.down = down;
    out.height = heights[heights.size() / 2];

    std::vector<KeyFrame*> headingKFs;
    for (double t : priors.heading_times) {
        auto it = byTime.find(t);
        if (it != byTime.end())
            headingKFs.push_back(it->second);
    }
    double offset = 0.0;
    if (priors.heading && !headingKFs.empty()) {
        double s = 0.0, c = 0.0;
        for (KeyFrame* pKF : headingKFs) {
            const double y = level.yaw(pKF->GetPose().rotationMatrix().cast<double>());
            s += std::sin(4 * y);
            c += std::cos(4 * y);
        }
        offset = std::atan2(s, c) / 4;
    }
    out.heading_offset = offset;

    g2o::SparseOptimizer optimizer;
    auto* linearSolver = new g2o::LinearSolverEigen<g2o::BlockSolver_6_3::PoseMatrixType>();
    auto* solver_ptr = new g2o::BlockSolver_6_3(linearSolver);
    optimizer.setAlgorithm(new g2o::OptimizationAlgorithmLevenberg(solver_ptr));
    optimizer.setVerbose(false);

    long unsigned int maxKFid = 0;
    for (KeyFrame* pKF : vpKFs) {
        auto* vSE3 = new g2o::VertexSE3Expmap();
        const Sophus::SE3<float> Tcw = pKF->GetPose();
        vSE3->setEstimate(g2o::SE3Quat(Tcw.unit_quaternion().cast<double>(), Tcw.translation().cast<double>()));
        vSE3->setId(pKF->mnId);
        optimizer.addVertex(vSE3);
        maxKFid = std::max(maxKFid, pKF->mnId);
    }

    const float thHuber2D = sqrt(5.99);
    const float thHuber3D = sqrt(7.815);
    std::vector<ORB_SLAM3::EdgeSE3ProjectXYZ*> monoEdges;
    std::vector<g2o::EdgeStereoSE3ProjectXYZ*> stereoEdges;
    std::vector<MapPoint*> included;
    for (MapPoint* pMP : vpMP) {
        auto* vPoint = new g2o::VertexSBAPointXYZ();
        vPoint->setEstimate(pMP->GetWorldPos().cast<double>());
        const int id = pMP->mnId + maxKFid + 1;
        vPoint->setId(id);
        vPoint->setMarginalized(true);
        optimizer.addVertex(vPoint);
        int nEdges = 0;
        for (const auto& obs : pMP->GetObservations()) {
            KeyFrame* pKF = obs.first;
            if (pKF->isBad() || pKF->mnId > maxKFid || !optimizer.vertex(pKF->mnId))
                continue;
            const int leftIndex = std::get<0>(obs.second);
            if (leftIndex == -1)
                continue;
            const cv::KeyPoint& kpUn = pKF->mvKeysUn[leftIndex];
            const float invSigma2 = pKF->mvInvLevelSigma2[kpUn.octave];
            if (pKF->mvuRight[leftIndex] < 0) {
                auto* e = new ORB_SLAM3::EdgeSE3ProjectXYZ();
                e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
                e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKF->mnId)));
                e->setMeasurement(Eigen::Vector2d(kpUn.pt.x, kpUn.pt.y));
                e->setInformation(Eigen::Matrix2d::Identity() * invSigma2);
                auto* rk = new g2o::RobustKernelHuber;
                e->setRobustKernel(rk);
                rk->setDelta(thHuber2D);
                e->pCamera = pKF->mpCamera;
                optimizer.addEdge(e);
                monoEdges.push_back(e);
            } else {
                auto* e = new g2o::EdgeStereoSE3ProjectXYZ();
                e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
                e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKF->mnId)));
                e->setMeasurement(Eigen::Vector3d(kpUn.pt.x, kpUn.pt.y, pKF->mvuRight[leftIndex]));
                e->setInformation(Eigen::Matrix3d::Identity() * invSigma2);
                auto* rk = new g2o::RobustKernelHuber;
                e->setRobustKernel(rk);
                rk->setDelta(thHuber3D);
                e->fx = pKF->fx;
                e->fy = pKF->fy;
                e->cx = pKF->cx;
                e->cy = pKF->cy;
                e->bf = pKF->mbf;
                optimizer.addEdge(e);
                stereoEdges.push_back(e);
            }
            ++nEdges;
        }
        if (nEdges == 0)
            optimizer.removeVertex(vPoint);
        else
            included.push_back(pMP);
    }

    std::vector<EdgePlanarity*> planarEdges;
    if (priors.planarity)
        for (KeyFrame* pKF : vpKFs) {
            auto* e = new EdgePlanarity();
            e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKF->mnId)));
            e->setMeasurement(Eigen::Vector3d::Zero());
            e->down = down;
            e->height = out.height;
            Eigen::Matrix3d info = Eigen::Matrix3d::Zero();
            info.diagonal() << 1 / (priors.sigma_height * priors.sigma_height),
                1 / (priors.sigma_pitch * priors.sigma_pitch), 1 / (priors.sigma_roll * priors.sigma_roll);
            e->setInformation(info);
            optimizer.addEdge(e);
            planarEdges.push_back(e);
        }

    std::vector<EdgeHeading*> headingEdges;
    if (priors.heading)
        for (KeyFrame* pKF : headingKFs) {
            auto* e = new EdgeHeading();
            e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKF->mnId)));
            e->setMeasurement(0.0);
            e->level = &level;
            e->offset = offset;
            e->setInformation(Eigen::Matrix<double, 1, 1>::Constant(1 / (priors.sigma_heading * priors.sigma_heading)));
            auto* rk = new g2o::RobustKernelHuber;
            e->setRobustKernel(rk);
            rk->setDelta(priors.heading_huber);
            optimizer.addEdge(e);
            headingEdges.push_back(e);
        }

    std::vector<EdgeOdometry*> odometryEdges;
    if (priors.odometry)
        for (size_t i = 0; i < priors.odometry_from.size(); ++i) {
            auto a = byTime.find(priors.odometry_from[i]), b = byTime.find(priors.odometry_to[i]);
            if (a == byTime.end() || b == byTime.end())
                continue;
            auto* e = new EdgeOdometry();
            e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(a->second->mnId)));
            e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(b->second->mnId)));
            e->setMeasurement(priors.odometry_z[i]);
            Eigen::Matrix3d info = Eigen::Matrix3d::Zero();
            info.diagonal() = priors.odometry_sigma[i].cwiseProduct(priors.odometry_sigma[i]).cwiseInverse();
            e->setInformation(info);
            optimizer.addEdge(e);
            odometryEdges.push_back(e);
        }

    auto costs = [&](EdgeCost* cost) {
        std::vector<double> all[EDGE_TYPES];
        add_cost(cost[REPROJECTION], monoEdges, all[REPROJECTION]);
        add_cost(cost[REPROJECTION], stereoEdges, all[REPROJECTION]);
        add_cost(cost[PLANARITY], planarEdges, all[PLANARITY]);
        add_cost(cost[HEADING], headingEdges, all[HEADING]);
        add_cost(cost[ODOMETRY], odometryEdges, all[ODOMETRY]);
        cost[REPROJECTION].behind = count_behind(monoEdges) + count_behind(stereoEdges);
        for (int t = 0; t < EDGE_TYPES; ++t)
            if (!all[t].empty()) {
                std::nth_element(all[t].begin(), all[t].begin() + all[t].size() / 2, all[t].end());
                cost[t].median = all[t][all[t].size() / 2];
            }
    };
    optimizer.setComputeBatchStatistics(true);
    optimizer.initializeOptimization();
    costs(out.before);
    out.iterations = optimizer.optimize(nIterations);
    for (const g2o::G2OBatchStatistics& s : optimizer.batchStatistics())
        out.trace.push_back(s.chi2);
    costs(out.after);

    for (KeyFrame* pKF : vpKFs) {
        const g2o::SE3Quat t = static_cast<g2o::VertexSE3Expmap*>(optimizer.vertex(pKF->mnId))->estimate();
        pKF->SetPose(Sophus::SE3f(t.rotation().cast<float>(), t.translation().cast<float>()));
    }
    for (MapPoint* pMP : included) {
        auto* v = static_cast<g2o::VertexSBAPointXYZ*>(optimizer.vertex(pMP->mnId + maxKFid + 1));
        pMP->SetWorldPos(v->estimate().cast<float>());
        pMP->UpdateNormalAndDepth();
    }
    out.keyframes = vpKFs.size();
    out.points = included.size();
    return out;
}

}  // namespace ORB_SLAM3
