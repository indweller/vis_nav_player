// Added to ORB-SLAM3 v1.0: process-wide counters, read from the Python bindings.
#ifndef CULLSTATS_H
#define CULLSTATS_H

#include <atomic>

namespace ORB_SLAM3
{

struct CullStats
{
    enum Cause { NONE, MAP_POINT_CULLING, KEYFRAME_CULLING };

    std::atomic<long> mapPointCulling{0};  // MapPoints set bad by LocalMapping::MapPointCulling
    std::atomic<long> keyFrameCulling{0};  // MapPoints set bad while LocalMapping::KeyFrameCulling runs
    std::atomic<long> created{0};          // MapPoints added to a map (Atlas::AddMapPoint)
    std::atomic<long> sim3Skipped{0};      // corrections/merges/matches skipped for an invalid Sim3
    std::atomic<long> sim3Rejected{0};     // Sim3Solver samples rejected for a non-finite rotation
    std::atomic<long> localBA{0};          // LocalMapping::Run local bundle adjustments (one per keyframe)
    std::atomic<long> globalBA{0};         // global bundle adjustments started by loop closing
    std::atomic<long> loopClosures{0};     // LoopClosing::CorrectLoop calls
    std::atomic<long> merges{0};           // LoopClosing::MergeLocal / MergeLocal2 calls

    static CullStats& get()
    {
        static CullStats s;
        return s;
    }

    // Which culling routine the calling thread is in, so MapPoint::SetBadFlag can attribute it.
    static Cause& cause()
    {
        static thread_local Cause c = NONE;
        return c;
    }

    struct Scope
    {
        Cause previous;
        explicit Scope(Cause c) : previous(cause()) { cause() = c; }
        ~Scope() { cause() = previous; }
    };
};

}

#endif
