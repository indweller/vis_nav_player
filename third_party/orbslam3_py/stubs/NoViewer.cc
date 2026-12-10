// Viewer and MapDrawer without Pangolin: System is always built with bUseViewer = false, so none of
// this draws anything. These definitions only satisfy the linker (they replace Viewer.cc/MapDrawer.cc).
#include "FrameDrawer.h"
#include "MapDrawer.h"
#include "Settings.h"
#include "Viewer.h"

namespace ORB_SLAM3
{

MapDrawer::MapDrawer(Atlas* pAtlas, const string &, Settings*) : mpAtlas(pAtlas) {}
void MapDrawer::newParameterLoader(Settings*) {}
bool MapDrawer::ParseViewerParamFile(cv::FileStorage &) { return true; }
void MapDrawer::DrawMapPoints() {}
void MapDrawer::DrawKeyFrames(const bool, const bool, const bool, const bool) {}
void MapDrawer::DrawCurrentCamera(pangolin::OpenGlMatrix &) {}
void MapDrawer::SetCurrentCameraPose(const Sophus::SE3f &Tcw)
{
    std::unique_lock<std::mutex> lock(mMutexCamera);
    mCameraPose = Tcw.inverse();
}
void MapDrawer::SetReferenceKeyFrame(KeyFrame*) {}
void MapDrawer::GetCurrentOpenGLCameraMatrix(pangolin::OpenGlMatrix &, pangolin::OpenGlMatrix &) {}

Viewer::Viewer(System*, FrameDrawer*, MapDrawer*, Tracking*, const string &, Settings*)
    : both(false), mbFinishRequested(false), mbFinished(true), mbStopped(false), mbStopRequested(false),
      mbStopTrack(false) {}
void Viewer::newParameterLoader(Settings*) {}
bool Viewer::ParseViewerParamFile(cv::FileStorage &) { return true; }
void Viewer::Run() {}
void Viewer::RequestFinish() {}
void Viewer::RequestStop() {}
bool Viewer::isFinished() { return true; }
bool Viewer::isStopped() { return true; }
bool Viewer::isStepByStep() { return false; }
void Viewer::Release() {}
bool Viewer::Stop() { return false; }
bool Viewer::CheckFinish() { return true; }
void Viewer::SetFinish() {}

}
