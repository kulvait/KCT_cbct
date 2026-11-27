#include "PROG/ArgumentsPBCT2D.hpp"

namespace KCT::util {

ArgumentsPBCT2D::ArgumentsPBCT2D(int argc, char** argv, std::string appName)
    : Arguments(argc, argv, appName)
    , ArgumentsCLSettings(argc, argv, appName)
{
}

void ArgumentsPBCT2D::addGeometryGroup()
{
    if(og_geometry == nullptr)
    {
        og_geometry = cliApp->add_option_group(
            "Geometry specification", "Specification of the dimensions of the CT geometry.");
    }
}

void ArgumentsPBCT2D::addProjectionSizeArgs()
{
    addGeometryGroup();
    og_geometry
        ->add_option("--projection-sizex", projectionSizeX,
                     "X dimension of detector in pixel count, the number of detector rows is the "
                     "slab size.")
        ->required()
        ->check(CLI::Range(1u, 4294967295u));
}

void ArgumentsPBCT2D::addVolumeSizeArgs()
{
    addGeometryGroup();
    CLI::Option* vx = og_geometry->add_option(
        "--volume-sizex", volumeSizeX,
        io::xprintf("X dimension of volume as voxel count, defaults to %d.", volumeSizeX));
    CLI::Option* vy = og_geometry->add_option(
        "--volume-sizey", volumeSizeY,
        io::xprintf("Y dimension of volume as voxel count, defaults to %d.", volumeSizeY));
    vx->needs(vy);
    vy->needs(vx);
}

void ArgumentsPBCT2D::addVoxelSizeArgs()
{
    addGeometryGroup();
    CLI::Option* vox
        = og_geometry
              ->add_option("--voxel-sizex", voxelSizeX,
                           io::xprintf("X spacing of voxels in mm, defaults to %0.2f.", voxelSizeX))
              ->check(CLI::PositiveNumber & CLI::Range(0.0, 10000.00));
    CLI::Option* voy
        = og_geometry
              ->add_option("--voxel-sizey", voxelSizeY,
                           io::xprintf("Y spacing of voxels in mm, defaults to %0.2f.", voxelSizeY))
              ->check(CLI::PositiveNumber & CLI::Range(0.0, 10000.00));
    vox->needs(voy);
    voy->needs(vox);
}

void ArgumentsPBCT2D::addVolumeCenterArgs()
{
    addGeometryGroup();
    CLI::Option* vox
        = og_geometry
              ->add_option("--volume-centerx", volumeCenterX,
                           io::xprintf("X coordinate of the volume center in mm, defaults to %0.2f.",
                                       volumeCenterX))
              ->check(CLI::Range(-10000.0, 10000.0));
    CLI::Option* voy
        = og_geometry
              ->add_option("--volume-centery", volumeCenterY,
                           io::xprintf("Y coordinate of the volume center in mm, defaults to %0.2f.",
                                       volumeCenterY))
              ->check(CLI::Range(-10000.0, 10000.0));
    vox->needs(voy);
    voy->needs(vox);
}

void ArgumentsPBCT2D::addSlabArgs(const std::string& slabRows)
{
    addGeometryGroup();
    og_geometry->add_option(
        "--z-level2d-origin", zLevel2DOrigin,
        "Detector row index r of the first row of the processed data within the detector the "
        "projection matrices describe. The matrices are evaluated at the center row of the slab "
        "r = zLevel2DOrigin + slabFrom + (slabSize - 1) / 2. Matters only for projection matrices "
        "with nonzero third component, i.e. skewed rotation axis, defaults to 0.");
    og_geometry->add_option(
        "--slab-from", slabFrom,
        io::xprintf("First of the %s to process, defaults to 0.", slabRows.c_str()));
    og_geometry->add_option(
        "--slab-size", slabSize,
        io::xprintf("Number of the %s to process, 0 means up to the last one, defaults to 0.",
                    slabRows.c_str()));
}

void ArgumentsPBCT2D::addProjectorSettingsGroups()
{
    addSettingsGroup();
    if(og_projectorsettings == nullptr)
    {
        og_projectorsettings = og_settings->add_option_group(
            "Projector settings", "Configuration of projectors and backprojectors.");
    }
    if(og_projectortypesettings == nullptr)
    {
        og_projectortypesettings
            = og_projectorsettings->add_option_group("Projector type", "Select projector type.");
        og_projectortypesettings->require_option(1);
    }
}

void ArgumentsPBCT2D::addProjectorArgs()
{
    addProjectorSettingsGroups();
    CLI::Option* optCVP
        = og_projectortypesettings->add_flag("--cvp", useCVPProjector, "Use cutting voxel projector.");
    CLI::Option* optSiddon = og_projectortypesettings->add_flag(
        "--siddon", useSiddonProjector,
        "Use Siddon ray tracing projector, not yet implemented for 2D parallel beam geometry.");
    og_projectorsettings
        ->add_option("--probes-per-edge", probesPerEdge,
                     io::xprintf("Number of probes in each pixel edge in Siddon raycaster, "
                                 "complexity scales with the square of this number, defaults to %d.",
                                 probesPerEdge))
        ->check(CLI::Range(1, 1000))
        ->needs(optSiddon);
    CLI::Option* optBarrier
        = og_projectorsettings
              ->add_flag("--barrier,!--no-barrier", useBarrierCalls,
                         io::xprintf("Use barrier calls for CVP, defaults to %s.",
                                     useBarrierCalls ? "true" : "false"))
              ->needs(optCVP);
    og_projectorsettings
        ->add_option("--local-array-size", barrierArraySize,
                     "Size of LOCALARRAYSIZE for barrier calls, defaults to the size fitting the "
                     "local memory of the device.")
        ->check(CLI::PositiveNumber)
        ->needs(optBarrier);
}

void ArgumentsPBCT2D::addBackprojectorScalingArgs()
{
    addProjectorSettingsGroups();
    CLI::Option_group* op_bpx = og_projectorsettings->add_option_group(
        "Backprojector scaling",
        "Scaling method for backprojection output, which can modify A^T output.");
    op_bpx->add_flag("--backprojector-no-scaling", backprojectorNoScaling,
                     "No scaling applied to A^T, defaults scaling.");
    op_bpx->add_flag("--backprojector-fbp-scaling", backprojectorFBPScaling,
                     "Perform fbp scaling of backprojected values, which is normally used when "
                     "performing FBP. If true scaling factor of pi/pdimz is used");
    op_bpx->add_flag("--backprojector-natural-scaling", backprojectorNaturalScaling,
                     "Perform natural scaling of backprojected values, which is close to "
                     "backsmearing process. Vector b is divided by 1/A(1) and this vector is "
                     "backprojected with scaling factor 1/pdimz.");
    op_bpx->add_flag("--backprojector-kaczmarz-scaling", backprojectorKaczmarzScaling,
                     "Perform kaczmarz scaling of backprojected values, which means divide b by "
                     "diag(A A^T) and then apply A^T operator scaled by 1/pdimz.");
    op_bpx->require_option(0, 1);
}

void ArgumentsPBCT2D::addIterationArgs()
{
    addSettingsGroup();
    og_settings
        ->add_option("--report-kth-intermediate", reportKthIteration,
                     io::xprintf("Report each k-th iteration 0 for no reports, defaults to %d.",
                                 reportKthIteration))
        ->check(CLI::Range(0, 100));
    og_settings
        ->add_option(
            "--max-iterations", maxIterationCount,
            io::xprintf("Maximum number of iterations, defaults to %d.", maxIterationCount))
        ->check(CLI::Range(1, 65535));
    og_settings
        ->add_option("--stopping-relative-error", stoppingRelativeError,
                     io::xprintf("Stopping relative error of ||Ax-b||/||b||, defaults to %f.",
                                 stoppingRelativeError))
        ->check(CLI::Range(0.0, 1.0));
    og_settings
        ->add_option(
            "--max-iterations-pdhg", maxIterationPDHG,
            io::xprintf("Maximum number of PDHG iterations, defaults to %d.", maxIterationPDHG))
        ->check(CLI::Range(1, 65535));
    og_settings
        ->add_option(
            "--stopping-relative-error-pdhg", stoppingRelativePDHG,
            io::xprintf("Stopping relative error of PDHG, defaults to %f.", stoppingRelativePDHG))
        ->check(CLI::Range(0.0, 1.0));
}

int ArgumentsPBCT2D::resolveSlab(uint32_t rowCount, const std::string& rowsName)
{
    if(slabFrom >= rowCount)
    {
        LOGE << io::xprintf("Slab start --slab-from %d is out of the %d %s.", slabFrom, rowCount,
                            rowsName.c_str());
        return -1;
    }
    if(slabSize == 0)
    {
        slabSize = rowCount - slabFrom;
    }
    if(static_cast<uint64_t>(slabFrom) + slabSize > rowCount)
    {
        LOGE << io::xprintf("Slab of %d %s from %d does not fit to the %d %s.", slabSize,
                            rowsName.c_str(), slabFrom, rowCount, rowsName.c_str());
        return -1;
    }
    return 0;
}

int ArgumentsPBCT2D::resolveProjectorAndPlatform(bool barrierImplemented)
{
    if(useSiddonProjector)
    {
        LOGE << "Siddon projector (--siddon) is not yet implemented for 2D parallel beam geometry.";
        return -1;
    }
    if(useBarrierCalls && !barrierImplemented)
    {
        LOGE << "Barrier calls (--barrier) are not yet implemented in this program.";
        return -1;
    }
    bool barrierAdjustSize = useBarrierCalls && barrierArraySize == -1;
    uint64_t localMemSize = parsePlatformString();
    if(barrierAdjustSize)
    {
        barrierArraySize = static_cast<int>(localMemSize) / 4 - 16; // 9 is sufficient, alignment
        LOGI << io::xprintf("Setting LOCALARRAYSIZE=%d for optimal performance.", barrierArraySize);
    }
    if(useBarrierCalls && barrierArraySize > static_cast<int>(localMemSize) / 4 - 9)
    {
        LOGE << io::xprintf("Array of size %d can not be allocated on given device, maximum is %d!",
                            barrierArraySize, static_cast<int>(localMemSize) / 4 - 9);
        return -1;
    }
    return 0;
}

} // namespace KCT::util
