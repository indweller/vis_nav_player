#include "Consistency.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <vector>

#include "Atlas.h"
#include "Converter.h"
#include "KeyFrame.h"
#include "LocalMapping.h"
#include "Map.h"
#include "MapPoint.h"

namespace ORB_SLAM3
{

namespace
{

struct Tally
{
    std::vector<double> chi2;
    size_t behind = 0;

    void fill(MapScore& s) const
    {
        s.edges = chi2.size();
        s.behind = behind;
        if (chi2.empty())
            return;
        std::vector<double> copy = chi2;
        std::nth_element(copy.begin(), copy.begin() + copy.size() / 2, copy.end());
        s.median = copy[copy.size() / 2];
    }
};

// Runs of consecutive values of the sorted ``ids``, "a-b,c,d-e", at most ``limit`` runs.
std::string runs(const std::vector<long>& ids, size_t limit = 12)
{
    std::ostringstream out;
    size_t count = 0;
    for (size_t i = 0; i < ids.size();) {
        size_t j = i;
        while (j + 1 < ids.size() && ids[j + 1] == ids[j] + 1)
            ++j;
        if (count == limit) {
            out << ",...";
            break;
        }
        out << (count++ ? "," : "") << ids[i];
        if (j > i)
            out << "-" << ids[j];
        i = j + 1;
    }
    return out.str();
}

}  // namespace

MapScore ConsistencyScore(Map* map, const std::set<KeyFrame*>* group, MapScore* in, MapScore* out)
{
    MapScore score;
    score.id = static_cast<long>(map->GetId());
    Tally all, inside, outside;
    for (KeyFrame* kf : map->GetAllKeyFrames())
        score.keyframes += kf && !kf->isBad();
    for (MapPoint* mp : map->GetAllMapPoints()) {
        if (!mp || mp->isBad())
            continue;
        ++score.points;
        const Eigen::Vector3f xw = mp->GetWorldPos();
        for (const auto& obs : mp->GetObservations()) {
            KeyFrame* kf = obs.first;
            const int left = std::get<0>(obs.second);
            if (!kf || kf->isBad() || left < 0 || kf->GetMap() != map)
                continue;
            const Sophus::SE3f tcw = kf->GetPose();
            const Eigen::Vector3f pc = tcw * xw;
            const cv::KeyPoint& kp = kf->mvKeysUn[left];
            const double w = kf->mvInvLevelSigma2[kp.octave];
            Tally& side = group ? (group->count(kf) ? inside : outside) : all;
            if (pc.z() <= 0.f) {
                ++all.behind;
                if (group)
                    ++side.behind;
            }
            const double iz = 1.0 / pc.z();
            const double u = kf->fx * pc.x() * iz + kf->cx, v = kf->fy * pc.y() * iz + kf->cy;
            double chi2 = (kp.pt.x - u) * (kp.pt.x - u) + (kp.pt.y - v) * (kp.pt.y - v);
            const float ur = kf->mvuRight[left];
            if (ur >= 0.f) {
                const double eur = ur - (u - kf->mbf * iz);
                chi2 += eur * eur;
            }
            chi2 *= w;
            all.chi2.push_back(chi2);
            if (group)
                side.chi2.push_back(chi2);
        }
    }
    all.fill(score);
    if (group) {
        MapScore a, b;
        inside.fill(a);
        outside.fill(b);
        if (in)
            *in = a;
        if (out)
            *out = b;
    }
    return score;
}

bool EventLogEnabled() { return std::getenv("ORB_SIM3_LOG") != nullptr; }

MappingPause::MappingPause(LocalMapping* mapper) : mapper_(mapper)
{
    if (!mapper_->isStopped() && !mapper_->stopRequested()) {
        mapper_->RequestStop();
        mine_ = true;
    }
    while (!mapper_->isStopped() && !mapper_->isFinished())
        usleep(1000);
}

MappingPause::~MappingPause()
{
    if (mine_)
        mapper_->Release();
}

namespace
{

std::string scores(Atlas* atlas)
{
    std::ostringstream out;
    for (Map* m : atlas->GetAllMaps()) {
        if (!m || m->GetAllKeyFrames().empty())
            continue;
        const MapScore s = ConsistencyScore(m);
        char buf[160];
        std::snprintf(buf, sizeof buf, " | map %ld kfs=%zu mps=%zu edges=%zu median=%.3f behind=%zu", s.id,
                      s.keyframes, s.points, s.edges, s.median, s.behind);
        out << buf;
    }
    return out.str();
}

}  // namespace

std::shared_ptr<Snapshot> EventBegin(Atlas* atlas, const std::string& event, const std::string& detail)
{
    if (!EventLogEnabled())
        return nullptr;
    auto snap = std::make_shared<Snapshot>();
    for (Map* m : atlas->GetAllMaps()) {
        if (!m)
            continue;
        const long id = static_cast<long>(m->GetId());
        for (KeyFrame* kf : m->GetAllKeyFrames())
            if (kf && !kf->isBad())
                snap->keyframes[kf] = {kf->GetPose(), id};
        for (MapPoint* mp : m->GetAllMapPoints())
            if (mp && !mp->isBad())
                snap->points[mp] = {mp->GetWorldPos(), id};
    }
    Converter::LogEvent("cons " + event + "_begin " + detail + scores(atlas));
    return snap;
}

void EventEnd(Atlas* atlas, const std::string& event, const std::string& detail,
              const std::shared_ptr<Snapshot>& before)
{
    if (!EventLogEnabled() || !before)
        return;
    std::vector<long> movedKF, remappedKF, movedMP, remappedMP;
    std::set<KeyFrame*> touched;
    std::vector<double> kfShift, mpShift;
    double firstTime = 1e300, lastTime = -1e300;
    size_t created = 0, removed = 0;
    std::set<KeyFrame*> nowKF;
    for (Map* m : atlas->GetAllMaps()) {
        if (!m)
            continue;
        const long id = static_cast<long>(m->GetId());
        for (KeyFrame* kf : m->GetAllKeyFrames()) {
            if (!kf || kf->isBad())
                continue;
            nowKF.insert(kf);
            auto it = before->keyframes.find(kf);
            if (it == before->keyframes.end()) {
                ++created;
                continue;
            }
            const Sophus::SE3f rel = kf->GetPose() * it->second.first.inverse();
            const double shift = rel.translation().norm(), turn = rel.so3().log().norm();
            const bool remapped = it->second.second != id;
            if (shift > 1e-4 || turn > 1e-4 || remapped) {
                movedKF.push_back(static_cast<long>(kf->mnId));
                kfShift.push_back(shift);
                touched.insert(kf);
                firstTime = std::min(firstTime, kf->mTimeStamp);
                lastTime = std::max(lastTime, kf->mTimeStamp);
            }
            if (remapped)
                remappedKF.push_back(static_cast<long>(kf->mnId));
        }
        for (MapPoint* mp : m->GetAllMapPoints()) {
            if (!mp || mp->isBad())
                continue;
            auto it = before->points.find(mp);
            if (it == before->points.end())
                continue;
            const double shift = (mp->GetWorldPos() - it->second.first).norm();
            const bool remapped = it->second.second != id;
            if (shift > 1e-4 || remapped) {
                movedMP.push_back(static_cast<long>(mp->mnId));
                mpShift.push_back(shift);
            }
            if (remapped)
                remappedMP.push_back(static_cast<long>(mp->mnId));
        }
    }
    for (const auto& kv : before->keyframes)
        removed += !nowKF.count(kv.first);
    std::sort(movedKF.begin(), movedKF.end());
    std::sort(movedMP.begin(), movedMP.end());
    std::sort(remappedKF.begin(), remappedKF.end());
    auto stat = [](std::vector<double> v, double q) {
        if (v.empty())
            return 0.0;
        std::sort(v.begin(), v.end());
        return v[static_cast<size_t>(q * (v.size() - 1))];
    };
    std::ostringstream line;
    line << "cons " << event << "_end " << detail << scores(atlas);
    char buf[400];
    std::snprintf(buf, sizeof buf,
                  " | touched kfs=%zu (median %.4f max %.4f m, t=%.3f..%.3f, remapped %zu, created %zu, removed %zu)"
                  " mps=%zu (median %.4f max %.4f m, remapped %zu)",
                  movedKF.size(), stat(kfShift, 0.5), stat(kfShift, 1.0), movedKF.empty() ? 0.0 : firstTime,
                  movedKF.empty() ? 0.0 : lastTime, remappedKF.size(), created, removed, movedMP.size(),
                  stat(mpShift, 0.5), stat(mpShift, 1.0), remappedMP.size());
    line << buf << " kf_ids=" << runs(movedKF) << " mp_ids=" << runs(movedMP);
    // The touched keyframes' observations against the others', on the map holding most of them.
    if (!touched.empty())
        for (Map* m : atlas->GetAllMaps()) {
            if (!m || m->GetAllKeyFrames().empty())
                continue;
            MapScore in, out;
            ConsistencyScore(m, &touched, &in, &out);
            if (in.edges)
                line << " | map " << m->GetId() << " touched-kfs median=" << in.median << " behind=" << in.behind
                     << " untouched-kfs median=" << out.median << " behind=" << out.behind;
        }
    Converter::LogEvent(line.str());
}

}  // namespace ORB_SLAM3
