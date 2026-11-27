#pragma once
#include <string>

#include "OPENCL/ArgumentsCLSettings.hpp"
#include "PROG/Arguments.hpp"

namespace KCT::util {

/**
 * Arguments of the 2D parallel beam programs kct-pb2d-*.
 *
 * The volume slices correspond 1:1 to the detector rows and the 1x4 projection matrices are
 * evaluated at the row index r = --z-level2d-origin + slab-from + (slab-size - 1) / 2, see
 * https://kulvait.github.io/KCT_doc/posts/working-with-kct-cbct-6-parallel-beam-geometry-2d.html
 * There is no voxel size or volume center in z. Every program adds only the options it uses by
 * the add*Args() methods.
 */
class ArgumentsPBCT2D : public ArgumentsCLSettings
{
public:
    // Geometry, sizes in z are derived from the slab
    uint32_t volumeSizeX = 256;
    uint32_t volumeSizeY = 256;
    uint32_t volumeSizeZ = 0;
    uint32_t projectionSizeX = 0;
    uint32_t projectionSizeY = 0;
    uint32_t projectionSizeZ = 0;
    double voxelSizeX = 1.0;
    double voxelSizeY = 1.0;
    double volumeCenterX = 0.0;
    double volumeCenterY = 0.0;
    double zLevel2DOrigin = 0.0;
    uint32_t slabFrom = 0;
    uint32_t slabSize = 0;

    // Projector
    bool useCVPProjector = false;
    bool useSiddonProjector = false;
    uint32_t probesPerEdge = 1;
    bool useBarrierCalls = false;

    // Backprojector scaling
    bool backprojectorNoScaling = false;
    bool backprojectorFBPScaling = false;
    bool backprojectorNaturalScaling = false;
    bool backprojectorKaczmarzScaling = false;

    // Iterative methods
    uint32_t maxIterationCount = 40;
    double stoppingRelativeError = 0.00025;
    uint32_t maxIterationPDHG = 40;
    double stoppingRelativePDHG = 0.00025;
    uint32_t reportKthIteration = 0;

protected:
    ArgumentsPBCT2D(int argc, char* argv[], std::string appName);

    void addGeometryGroup();
    /// --projection-sizex, required when there is no input projection file to take it from
    void addProjectionSizeArgs();
    /// --volume-sizex, --volume-sizey of the reconstructed volume
    void addVolumeSizeArgs();
    void addVoxelSizeArgs();
    void addVolumeCenterArgs();
    /**
     * --z-level2d-origin, --slab-from, --slab-size.
     *
     * @param slabRows What the slab selects, e.g. "slices of the input volume".
     */
    void addSlabArgs(const std::string& slabRows);
    void addProjectorSettingsGroups();
    /// --cvp, --siddon (not implemented), --probes-per-edge, --barrier, --local-array-size
    void addProjectorArgs();
    void addBackprojectorScalingArgs();
    void addIterationArgs();

    /**
     * Resolve the slab within rowCount rows, slab-size 0 means up to the last row.
     *
     * @return 0 on success, -1 when the slab does not fit.
     */
    int resolveSlab(uint32_t rowCount, const std::string& rowsName);
    /**
     * Check that the selected projector is implemented and parse the OpenCL platform. When the
     * barrier calls are used, LOCALARRAYSIZE is set from the local memory of the device, unless
     * given by --local-array-size, and checked to fit.
     *
     * @param barrierImplemented Whether the program implements barrier calls.
     *
     * @return 0 on success, -1 otherwise.
     */
    int resolveProjectorAndPlatform(bool barrierImplemented);

    CLI::Option_group* og_geometry = nullptr;
    CLI::Option_group* og_projectorsettings = nullptr;
    CLI::Option_group* og_projectortypesettings = nullptr;
};
} // namespace KCT::util
