// Stand-in for <pangolin/pangolin.h>: ORB-SLAM3 only needs these declarations to compile when no
// viewer is built. The real Viewer and MapDrawer are replaced by stubs/NoViewer.cc.
#pragma once

typedef unsigned char GLubyte;

namespace pangolin
{
struct OpenGlMatrix
{
    double m[16];
};
}
