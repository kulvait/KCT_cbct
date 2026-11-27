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
#include "ctpl_stl.h" //Threadpool
#include "gitversion/version.h"

// Reconstructors
#include "CGLSPBCT2DReconstructor.hpp"

// Internal libraries
#include "BackprojectorScalingMethod.hpp"
#include "PROG/ArgumentsPBCT2D.hpp"
#include "DEN/DenFileInfo.hpp"
#include "DEN/DenFrame2DReader.hpp"
#include "DEN/DenGeometry2DParallelReader.hpp"
#include "DEN/DenSupportedType.hpp"
#include "GEOMETRY/Geometry2DParallel.hpp"
#include "GEOMETRY/Geometry2DParallelI.hpp"
#include "PROG/ArgumentsForce.hpp"
#include "PROG/KCTException.hpp"
#include "PROG/Program.hpp"

using namespace KCT;
using namespace KCT::util;
using namespace KCT::io;

/**Arguments parsed by the main function.
 */
class Args : public ArgumentsPBCT2D, public ArgumentsForce
{
public:
    Args(int argc, char** argv, std::string programName)
        : Arguments(argc, argv, programName)
        , ArgumentsPBCT2D(argc, argv, programName)
        , ArgumentsForce(argc, argv, programName){};
    int preParse() { return 0; };
    int postParse();
    void defineArguments();
    uint64_t totalProjectionSize;
    uint64_t projectionFrameSize;
    uint64_t totalVolumeSize;
    std::string outputVolume;
    std::string inputProjectionMatrices;
    std::string inputProjections;
    bool verbose = true;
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
    cliApp
        ->add_option("input_projections", inputProjections,
                     "Input projections encoded in FLOAT32 file with the dimensions "
                     "[projection-size-x, projection-size-y, dimz]")
        ->required()
        ->check(CLI::ExistingFile);
    cliApp
        ->add_option("input_projection_matrices", inputProjectionMatrices,
                     "Projection matrices of 2D parallel ray geometry, FLOAT64 DEN file with the "
                     "dimensions [4,1,dimz] or [4,2,dimz], where only the first row is used.")
        ->required()
        ->check(CLI::ExistingFile);
    cliApp->add_option("output_volume", outputVolume, "Output volume FLOAT32 [volume-sizex, volume-sizey, slab-size]")->required();
    addForceArgs();
    optstr = io::xprintf("Verbose print. [defaults to %s]", verbose ? "true" : "false");
    cliApp->add_flag("--verbose,!--no-verbose", verbose, optstr);
    // Reconstruction geometry
    addVolumeSizeArgs();
    addSlabArgs("detector rows of the input projections");
    addVoxelSizeArgs();
    addVolumeCenterArgs();
    // Program flow parameters
    addCLSettingsArgs();
    addProjectorLocalNDRangeArgs();
    addBackprojectorLocalNDRangeArgs();
    addRelaxedArg();
    addProjectorArgs();
    addBackprojectorScalingArgs();
}

int Args::postParse()
{
    std::string ERR;
    int e = handleFileExistence(outputVolume, force, force);
    if(e != 0)
    {
        return e;
    }
    // How many projection matrices is there in total
    io::DenFileInfo pmi(inputProjectionMatrices);
    io::DenFileInfo inf(inputProjections);
    if(pmi.dimz() != inf.dimz())
    {
        ERR = io::xprintf("Incompatible number of %d projections with %d projection matrices", inf.dimz(), pmi.dimz());
        LOGE << ERR;
        return -1;
    }
    projectionSizeX = inf.dimx();
    projectionSizeY = inf.dimy();
    projectionSizeZ = inf.dimz();
    if(resolveSlab(projectionSizeY, "detector rows of the input projections") != 0)
    {
        return -1;
    }
    volumeSizeZ = slabSize;
    totalVolumeSize = uint64_t(volumeSizeX) * uint64_t(volumeSizeY) * uint64_t(slabSize);
    projectionFrameSize = static_cast<uint64_t>(projectionSizeX) * static_cast<uint64_t>(slabSize);
    totalProjectionSize = uint64_t(projectionSizeX) * uint64_t(slabSize) * uint64_t(projectionSizeZ);
    LOGD << io::xprintf("Projection (x,y,z) = (%d, %d, %d), totalProjectionSize=%lu", projectionSizeX, projectionSizeY, projectionSizeZ,
                        totalProjectionSize);
    if(totalVolumeSize > INT_MAX)
    {
        ERR = "Implement indexing by uint64_t matrix dimension overflow of voxels count.";
        LOGE << ERR;
        return 1;
    }
    // End parsing arguments
    if(totalProjectionSize > INT_MAX)
    {
        ERR = io::xprintf("Implement indexing by uint64_t matrix dimension overflow of projection "
                          "pixels count.");
        LOGE << ERR;
        return -1;
    }
    io::DenSupportedType t = inf.getElementType();
    if(t != io::DenSupportedType::FLOAT32)
    {
        ERR = io::xprintf("This program supports FLOAT32 projections only but the supplied "
                          "projection file %s is "
                          "of type %s",
                          inputProjections.c_str(), io::DenSupportedTypeToString(t).c_str());
        LOGE << ERR;
        return -1;
    }
    bool barrierImplemented = true;
    return resolveProjectorAndPlatform(barrierImplemented);
}

int main(int argc, char* argv[])
{
    try
    {
        Program PRG(argc, argv);
        std::string prgInfo = "OpenCL implementation 3D parallel beam CT reconstruction operator.";
        if(version::MODIFIED_SINCE_COMMIT == true)
        {
            prgInfo = io::xprintf("%s Dirty commit %s", prgInfo.c_str(), version::GIT_COMMIT_ID);
        } else
        {
            prgInfo = io::xprintf("%s Git commit %s", prgInfo.c_str(), version::GIT_COMMIT_ID);
        }
        Args ARG(argc, argv, prgInfo);
        // Argument parsing
        bool helpOnError = false;
        int parseResult = ARG.parse(helpOnError);
        if(parseResult > 0)
        {
            return 0; // Exited sucesfully, help message printed
        } else if(parseResult != 0)
        {
            return -1; // Exited somehow wrong
        }
        LOGI << prgInfo;
        PRG.startLog(true);
        std::string xpath = PRG.getRunTimeInfo().getExecutableDirectoryPath();
        std::shared_ptr<io::DenGeometry2DParallelReader> geometryReader
            = std::make_shared<io::DenGeometry2DParallelReader>(ARG.inputProjectionMatrices);
        std::vector<std::shared_ptr<geometry::Geometry2DParallelI>> geometryVector;
        std::shared_ptr<geometry::Geometry2DParallelI> geometry;
        for(std::size_t k = 0; k != geometryReader->count(); k++)
        {
            geometry = std::make_shared<geometry::Geometry2DParallel>(geometryReader->readGeometry(k));
            geometryVector.emplace_back(geometry);
        }
        cl::NDRange projectorLocalNDRange = cl::NDRange(ARG.projectorLocalNDRange[0], ARG.projectorLocalNDRange[1], ARG.projectorLocalNDRange[2]);
        cl::NDRange backprojectorLocalNDRange
            = cl::NDRange(ARG.backprojectorLocalNDRange[0], ARG.backprojectorLocalNDRange[1], ARG.backprojectorLocalNDRange[2]);
        float* projection = new float[ARG.totalProjectionSize];
        io::DenFileInfo inputProjectionInfo(ARG.inputProjections);
        bool readxmajorprojection = false;
        inputProjectionInfo.readIntoArray<float>(projection, readxmajorprojection, 0, 0, ARG.slabFrom, ARG.slabSize);
        float* volume = new float[ARG.totalVolumeSize];
        std::string startPath;
        startPath = io::getParent(ARG.outputVolume);
        std::string bname = io::getBasename(ARG.outputVolume);
        bname = bname.substr(0, bname.find_last_of("."));
        startPath = io::xprintf("%s/%s_", startPath.c_str(), bname.c_str());
        LOGI << io::xprintf("startpath=%s", startPath.c_str());
        std::shared_ptr<CGLSPBCT2DReconstructor> cgls = std::make_shared<CGLSPBCT2DReconstructor>(
            ARG.projectionSizeX, ARG.slabSize, ARG.projectionSizeZ, ARG.volumeSizeX, ARG.volumeSizeY, ARG.slabSize, ARG.CLitemsPerWorkgroup);
        cgls->setReportingParameters(ARG.verbose, ARG.reportKthIteration, startPath);
        // testing
        //    io::readBytesFrom("/tmp/X.den", 6, (uint8_t*)volume, ARG.totalVolumeSize *
        //       4);
        // Siddon is rejected in postParse
        cgls->initializeCVPProjector(ARG.useBarrierCalls, ARG.barrierArraySize);
        int ecd = cgls->initializeOpenCL(ARG.CLplatformID, &ARG.CLdeviceIDs[0], ARG.CLdeviceIDs.size(), xpath, ARG.CLdebug, ARG.CLrelaxed,
                                         projectorLocalNDRange, backprojectorLocalNDRange);
        if(ecd < 0)
        {
            std::string ERR = io::xprintf("Could not initialize OpenCL platform %d.", ARG.CLplatformID);
            LOGE << ERR;
            KCTERR(ERR);
        }
        bool X0initialized = false;
        double Z_LEVEL2D = ARG.zLevel2DOrigin + static_cast<double>(ARG.slabFrom) + 0.5 * (static_cast<double>(ARG.slabSize) - 1.0);
        cgls->problemSetup(geometryVector, Z_LEVEL2D, ARG.voxelSizeX, ARG.voxelSizeY, ARG.volumeCenterX, ARG.volumeCenterY);
        ecd = cgls->initializeVectors(projection, volume, X0initialized);
        if(ecd != 0)
        {
            std::string ERR = io::xprintf("OpenCL buffers initialization failed.");
            LOGE << ERR;
            KCTERR(ERR);
        }
        BackprojectorScalingMethod backprojectorScalingType = BackprojectorScalingMethod::NoScaling;
        if(ARG.backprojectorFBPScaling)
        {
            backprojectorScalingType = BackprojectorScalingMethod::FBPScaling;
        }
        if(ARG.backprojectorNaturalScaling)
        {
            backprojectorScalingType = BackprojectorScalingMethod::NaturalScaling;
        }
        if(ARG.backprojectorKaczmarzScaling)
        {
            backprojectorScalingType = BackprojectorScalingMethod::KaczmarzScaling;
        }
        cgls->simpleBackprojection(backprojectorScalingType);
        bool volumexmajor = true;
        bool writexmajor = true;
        io::DenFileInfo::create3DDenFileFromArray(volume, volumexmajor, ARG.outputVolume, io::DenSupportedType::FLOAT32, ARG.volumeSizeX,
                                                  ARG.volumeSizeY, ARG.slabSize, writexmajor);
        delete[] volume;
        delete[] projection;
        PRG.endLog(true);
    } catch(KCTException& ex)
    {
        std::cerr << io::xprintf_red("%s", ex.what()) << std::endl;
        return 1;
    }
}
