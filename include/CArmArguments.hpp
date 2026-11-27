#pragma once
#include <cctype>
#include <regex>
#include <string>

#include "OPENCL/ArgumentsCLSettings.hpp"
#include "OPENCL/OpenCLManager.hpp"
#include "PROG/Arguments.hpp"
#include "rawop.h"

namespace KCT::util {

class CArmArguments : public ArgumentsCLSettings
{
public:
    // Dimensions
    CLI::Option_group* og_geometry = nullptr;
    uint32_t volumeSizeX = 256;
    uint32_t volumeSizeY = 256;
    uint32_t volumeSizeZ = 199;
    uint32_t projectionSizeX = 616;
    uint32_t projectionSizeY = 480;
    uint32_t projectionSizeZ = 248;
    // Discretization
    double voxelSizeX = 1.0;
    double voxelSizeY = 1.0;
    double voxelSizeZ = 1.0;
    double volumeCenterX = 0.0;
    double volumeCenterY = 0.0;
    double volumeCenterZ = 0.0;
    double pixelSizeX = 0.616;
    double pixelSizeY = 0.616;

    // Basis specification
    bool useLegendrePolynomials = false;
    bool useChebyshevPolynomials = false;
    bool useFourierBasis = false;
    std::string engineerBasis = "";
    // Basis and timings
    uint32_t basisSize = 7;
    float pause_size = 1171;
    float frame_time = 16.8;
    float start_offset = 0.0, end_offset = 0.0;

    // Settings
    uint32_t maxIterationCount = 40;
    double stoppingRelativeError = 0.00025;
    uint32_t maxIterationPDHG = 40;
    double stoppingRelativePDHG = 0.00025;
    uint32_t reportKthIteration = 0;

    // Projector settings
    bool useCVPProjector = false;
    bool useExactScaling = true;
    bool useCosScaling = false;
    bool useNoScaling = false;
    bool useBarrierCalls = false;
    bool useElevationCorrection = false;
    // barrierArraySize is in ArgumentsCLSettings
    bool useCenterVoxelProjector = false;
    bool useSiddonProjector = false;
    uint32_t probesPerEdge = 1;
    bool useTTProjector = false;

    // Backprojector settings
    bool backprojectorNoScaling = false;
    bool backprojectorFBPScaling = false;
    bool backprojectorNaturalScaling = false;
    bool backprojectorKaczmarzScaling = false;

    // OpenCL settings and parsePlatformString() are in ArgumentsCLSettings

protected:
    CArmArguments(int argc, char* argv[], std::string appName);

    void addGeometryGroup();
    void addVolumeSizeArgs(bool includeSizez = true);
    void addVoxelSizeArgs();
    void addVolumeCenterArgs();
    void addProjectionSizeArgs();
    void addPixelSizeArgs();

    void addBasisGroup();
    void addBasisSpecificationArgs(bool includeBasisSize = true);

    void addSettingsArgs();

    // Projector setup
    void addProjectorSettingsGroups();
    void addCuttingVoxelProjectorArgs(bool includeNoScaling = false);
    void addTTProjectorArgs();
    void addSiddonProjectorArgs();
    void addCenterVoxelProjectorArgs();
    void addProjectorArgs();
    void addBackprojectorScalingArgs();

    CLI::Option_group* og_basis = nullptr;
    CLI::Option_group* og_projectorsettings = nullptr;
    CLI::Option_group* og_projectortypesettings = nullptr;

    CLI::Option* opt_cl_localarraysize = nullptr;
};
} // namespace KCT::util
