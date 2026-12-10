cmake_minimum_required(VERSION 3.18)
project(orbslam3_py LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-deprecated-declarations")

# Dependencies: Eigen3, OpenCV 4, Boost.Serialization and OpenSSL from the system (or from
# CMAKE_PREFIX_PATH). Pangolin is not used: stubs/ replaces Viewer and MapDrawer.
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs features2d calib3d flann)
find_package(Boost REQUIRED COMPONENTS serialization)
find_package(OpenSSL REQUIRED)
find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
                OUTPUT_VARIABLE PYBIND11_CMAKE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
                COMMAND_ERROR_IS_FATAL ANY)
find_package(pybind11 CONFIG REQUIRED PATHS ${PYBIND11_CMAKE_DIR} NO_DEFAULT_PATH)

set(ORB ${CMAKE_CURRENT_SOURCE_DIR}/ORB_SLAM3)
add_subdirectory(${ORB}/Thirdparty/DBoW2 ${CMAKE_BINARY_DIR}/DBoW2)
add_subdirectory(${ORB}/Thirdparty/g2o ${CMAKE_BINARY_DIR}/g2o)

set(ORB_SOURCES
  System Tracking LocalMapping LoopClosing ORBextractor ORBmatcher FrameDrawer Converter
  MapPoint KeyFrame Atlas Map Optimizer Frame KeyFrameDatabase Sim3Solver ImuTypes G2oTypes
  GeometricTools TwoViewReconstruction Config Settings ConstrainedBA Consistency)
list(TRANSFORM ORB_SOURCES PREPEND ${ORB}/src/)
list(TRANSFORM ORB_SOURCES APPEND .cc)
list(APPEND ORB_SOURCES
  ${ORB}/src/CameraModels/Pinhole.cpp ${ORB}/src/CameraModels/KannalaBrandt8.cpp
  ${ORB}/src/OptimizableTypes.cpp ${ORB}/src/MLPnPsolver.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/stubs/NoViewer.cc)

set(ORB_INCLUDES
  ${CMAKE_CURRENT_SOURCE_DIR}/stubs ${ORB} ${ORB}/include ${ORB}/include/CameraModels
  ${ORB}/Thirdparty/Sophus)

add_library(orbslam3_core STATIC ${ORB_SOURCES})
target_include_directories(orbslam3_core PUBLIC ${ORB_INCLUDES})
target_link_libraries(orbslam3_core PUBLIC DBoW2 g2o Eigen3::Eigen ${OpenCV_LIBS}
                      Boost::serialization OpenSSL::Crypto)

pybind11_add_module(orbslam3_py bindings/orbslam3_py.cpp)
target_link_libraries(orbslam3_py PRIVATE orbslam3_core)
# The shared libraries (OpenCV, Boost, OpenSSL) stay where they were found: keep their directories
# in the module's RPATH so it loads without LD_LIBRARY_PATH.
set_target_properties(orbslam3_py PROPERTIES BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH_USE_LINK_PATH ON)
install(TARGETS orbslam3_py LIBRARY DESTINATION .)
