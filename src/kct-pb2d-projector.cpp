// Logging
#include "PLOG/PlogSetup.h"

// External libraries
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <ctype.h>
#include <iostream>
#include <regex>
#include <string>
#include <unistd.h>

// External libraries
#include "CLI/CLI.hpp" //Command line parser
#include "gitversion/version.h"

// Internal libraries
#include "PROG/ArgumentsPBCT2D.hpp"
#include "DEN/DenAsyncFrame2DWritter.hpp"
#include "DEN/DenFileInfo.hpp"
#include "DEN/DenFrame2DReader.hpp"
#include "DEN/DenGeometry2DParallelReader.hpp"
#include "DEN/DenSupportedType.hpp"
#include "GEOMETRY/Geometry2DParallel.hpp"
#include "GEOMETRY/Geometry2DParallelI.hpp"
#include "PROG/ArgumentsForce.hpp"
#include "PROG/ArgumentsFramespec.hpp"
#include "PROG/Program.hpp"
#include "PartialParallelBeam2DProjector.hpp"
#include "SMA/BufferedSparseMatrixFloatWritter.hpp"

using namespace KCT;
using namespace KCT::util;

/**Arguments parsed by the main function.
 */
class Args : public ArgumentsPBCT2D, public ArgumentsFramespec, public ArgumentsForce
{
public:
    Args(int argc, char** argv, std::string programName)
        : Arguments(argc, argv, programName)
        , ArgumentsPBCT2D(argc, argv, programName)
        , ArgumentsFramespec(argc, argv, programName)
        , ArgumentsForce(argc, argv, programName){};
    int preParse() { return 0; };
    int postParse();
    void defineArguments();
    uint64_t totalVolumeSize;
    uint64_t totalProjectionSize;
    // For 0 set it to 2147483648;
    // Negative means do not use partial projector implementation
    int64_t partialProjectorBytesize = -1;
    std::string inputVolume;
    std::string inputProjectionMatrices;
    std::string outputProjection;
    std::string rightHandSide = "";
};

/**Argument parsing
 *
 * @param argc
 * @param argv[]
 *
 * @return Returns 0 on success and nonzero for some error.
 */
void Args::defineArguments()
{
    std::string optstr;
    cliApp->add_option("input_volume", inputVolume, "Volume to project FLOAT32 [sizex, sizey, sizez]")->required()->check(CLI::ExistingFile);
    cliApp
        ->add_option("input_projection_matrices", inputProjectionMatrices,
                     "Projection matrices of 2D parallel ray geometry, FLOAT64 DEN file with the "
                     "dimensions [4,1,dimz] or [4,2,dimz], where only the first row is used.")
        ->required()
        ->check(CLI::ExistingFile);
    cliApp->add_option("output_projection", outputProjection, "Output projection FLOAT32 [projection-sizex, slab-size, frames]")->required();
    optstr = io::xprintf("If this parameter is negative, no partitioning is to be performed. "
                         "If it is zero, partial projection implementation with default bytesize of the arrays "
                         "will be used, if it is positive, the parameter is interpretted as a maximal size of "
                         "the memory block on the host device [defaults to %ld].",
                         partialProjectorBytesize);
    cliApp->add_option("--partial-projection-bytesize", partialProjectorBytesize, optstr);
    cliApp->add_option("--right-hand-side", rightHandSide,
                       "If the parameter is specified, then we also compute the norm of the right hand "
                       "side from the projected vector. FLOAT32 file of the dimensions of the output projection.")
        ->check(CLI::ExistingFile);
    addForceArgs();
    addFramespecArgs();
    addProjectorArgs();
    addProjectionSizeArgs();
    addSlabArgs("slices of the input volume");
    addVoxelSizeArgs();
    addVolumeCenterArgs();
    addCLSettingsArgs();
    addProjectorLocalNDRangeArgs();
    addRelaxedArg();
}

int Args::postParse()
{
    std::string ERR;
    if(!force)
    {
        if(io::pathExists(outputProjection))
        {
            ERR = "Error: output file already exists, use --force to force overwrite.";
            LOGE << ERR;
            return -1;
        }
    }
    // How many projection matrices is there in total
    io::DenFileInfo pmi(inputProjectionMatrices);
    // Number of projections equals the size of the frames vector
    fillFramesVector(pmi.dimz());
    projectionSizeZ = frames.size();
    io::DenFileInfo inf(inputVolume);
    io::DenSupportedType t = inf.getElementType();
    if(t != io::DenSupportedType::FLOAT32)
    {
        ERR = io::xprintf("This program supports FLOAT32 volumes only but the supplied "
                          "volume file %s is of type %s",
                          inputVolume.c_str(), io::DenSupportedTypeToString(t).c_str());
        LOGE << ERR;
        return -1;
    }
    if(resolveSlab(inf.dimz(), "slices of the input volume") != 0)
    {
        return -1;
    }
    volumeSizeX = inf.dimx();
    volumeSizeY = inf.dimy();
    volumeSizeZ = slabSize;
    projectionSizeY = slabSize;
    totalVolumeSize = uint64_t(volumeSizeX) * uint64_t(volumeSizeY) * uint64_t(volumeSizeZ);
    totalProjectionSize = uint64_t(projectionSizeX) * uint64_t(projectionSizeY) * uint64_t(projectionSizeZ);
    if(totalVolumeSize > INT_MAX)
    {
        LOGW << io::xprintf("Volume size %lu is bigger than INT_MAX=%lu.", totalVolumeSize, INT_MAX);
    }
    if(totalProjectionSize > INT_MAX)
    {
        LOGW << io::xprintf("Total projection size %lu is bigger than INT_MAX=%lu.", totalProjectionSize, INT_MAX);
    }
    if(!rightHandSide.empty())
    {
        io::DenFileInfo rhs(rightHandSide);
        if(rhs.dimx() != projectionSizeX || rhs.dimy() != projectionSizeY || rhs.dimz() != projectionSizeZ
           || rhs.getElementType() != io::DenSupportedType::FLOAT32)
        {
            ERR = io::xprintf("The right hand side %s shall be FLOAT32 of the dimensions (%d, %d, %d) "
                              "of the output projection.",
                              rightHandSide.c_str(), projectionSizeX, projectionSizeY, projectionSizeZ);
            LOGE << ERR;
            return -1;
        }
    }
    bool barrierImplemented = false; // Partial projector does not implement barrier calls
    return resolveProjectorAndPlatform(barrierImplemented);
}

int main(int argc, char* argv[])
{
    using namespace KCT::util;
    Program PRG(argc, argv);
    std::string prgInfo = "OpenCL implementation of the PBCVP 2D and other projectors for parallel rays geometry.";
    if(version::MODIFIED_SINCE_COMMIT == true)
    {
        prgInfo = io::xprintf("%s Dirty commit %s", prgInfo.c_str(), version::GIT_COMMIT_ID);
    } else
    {
        prgInfo = io::xprintf("%s Git commit %s", prgInfo.c_str(), version::GIT_COMMIT_ID);
    }
    Args ARG(argc, argv, prgInfo);
    bool helpOnError = false;
    int parseResult = ARG.parse(helpOnError);
    if(parseResult > 0)
    {
        return 0; // Exited sucesfully, help message printed
    } else if(parseResult != 0)
    {
        return -1; // Exited somehow wrong
    }
    PRG.startLog(true);
    std::string xpath = PRG.getRunTimeInfo().getExecutableDirectoryPath();
    std::shared_ptr<io::DenGeometry2DParallelReader> geometryReader = std::make_shared<io::DenGeometry2DParallelReader>(ARG.inputProjectionMatrices);
    std::vector<std::shared_ptr<geometry::Geometry2DParallelI>> geometryVector;
    std::shared_ptr<geometry::Geometry2DParallelI> geometry;
    for(uint32_t i = 0; i != ARG.frames.size(); i++)
    {
        uint32_t k = ARG.frames[i];
        geometry = std::make_shared<geometry::Geometry2DParallel>(geometryReader->readGeometry(k));
        geometryVector.emplace_back(geometry);
    }
    cl::NDRange projectorLocalNDRange = cl::NDRange(ARG.projectorLocalNDRange[0], ARG.projectorLocalNDRange[1], ARG.projectorLocalNDRange[2]);
    cl::NDRange backprojectorLocalNDRange
        = cl::NDRange(ARG.backprojectorLocalNDRange[0], ARG.backprojectorLocalNDRange[1], ARG.backprojectorLocalNDRange[2]);

    // Construct projector and initialize OpenCL
    uint64_t partialProjectionBytesize = 0;
    if(ARG.partialProjectorBytesize < 0)
    {
        partialProjectionBytesize = std::max(ARG.totalProjectionSize, ARG.totalVolumeSize) * sizeof(float);
    } else if(ARG.partialProjectorBytesize == 0)
    {
        partialProjectionBytesize = 2147483648; // 256*1024*1024*8
    } else
    {
        partialProjectionBytesize = ARG.partialProjectorBytesize;
    }
    PartialParallelBeam2DProjector PBCVP(ARG.projectionSizeX, ARG.projectionSizeY, ARG.projectionSizeZ, ARG.volumeSizeX, ARG.volumeSizeY,
                                         ARG.volumeSizeZ, ARG.CLitemsPerWorkgroup, partialProjectionBytesize);
    // PBCVP.initializeAllAlgorithms();
    // Siddon and barrier calls are rejected in postParse
    PBCVP.getCTOperator()->initializeCVPProjector(ARG.useBarrierCalls, ARG.barrierArraySize);
    int ecd = PBCVP.getCTOperator()->initializeOpenCL(ARG.CLplatformID, &ARG.CLdeviceIDs[0], ARG.CLdeviceIDs.size(), xpath, ARG.CLdebug,
                                                      ARG.CLrelaxed, projectorLocalNDRange, backprojectorLocalNDRange);
    if(ecd < 0)
    {
        std::string ERR = io::xprintf("Could not initialize OpenCL platform %d.", ARG.CLplatformID);
        KCTERR(ERR);
    }
    // Operator indexes slices from the start of the slab
    double zLevel2DOriginSlab = ARG.zLevel2DOrigin + static_cast<double>(ARG.slabFrom);
    PBCVP.getCTOperator()->problemSetup(geometryVector, zLevel2DOriginSlab, ARG.voxelSizeX, ARG.voxelSizeY, ARG.volumeCenterX, ARG.volumeCenterY);
    float* volume = new float[ARG.totalVolumeSize];
    float* projection = new float[ARG.totalProjectionSize];
    float* projection_rhs = nullptr;
    LOGI << io::xprintf("Partial projector partialProjectorBytesize=%ld, allocated arrays with "
                        "totalVolumeSize=%lu totalProjectionSize=%lu",
                        ARG.partialProjectorBytesize, ARG.totalVolumeSize, ARG.totalProjectionSize);
    io::DenFileInfo inputVolumeInfo(ARG.inputVolume);
    bool readxmajorvolume = true;
    bool readxmajorprojection = false;
    LOGI << io::xprintf("Reading input volume into array of the size %lu", ARG.totalVolumeSize);
    inputVolumeInfo.readIntoArray<float>(volume, readxmajorvolume, 0, 0, 0, 0, ARG.slabFrom, ARG.slabSize);
    if(!ARG.rightHandSide.empty())
    {
        LOGD << io::xprintf(io::xprintf("Initialize RHS by file %s.", ARG.rightHandSide.c_str()));
        projection_rhs = new float[ARG.totalProjectionSize];
        io::DenFileInfo rhsInfo(ARG.rightHandSide);
        rhsInfo.readIntoArray<float>(projection_rhs, readxmajorprojection);
        PBCVP.project_print_discrepancy(volume, projection, projection_rhs);
    } else
    {
        PBCVP.project_partial(volume, projection);
    }
    bool projectionxmajor = false;
    bool writexmajor = true;
    io::DenFileInfo::create3DDenFileFromArray(projection, projectionxmajor, ARG.outputProjection, io::DenSupportedType::FLOAT32, ARG.projectionSizeX,
                                              ARG.projectionSizeY, ARG.projectionSizeZ, writexmajor);
    delete[] volume;
    delete[] projection;
    if(projection_rhs != nullptr)
    {
        delete[] projection_rhs;
    }
    PRG.endLog(true);
}
