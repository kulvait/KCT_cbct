#pragma once

// Logging
#include "PLOG/PlogSetup.h"

// External libraries
#include <CL/cl.hpp>
#include <chrono>
#include <ctime>
#include <iostream>

// Internal libraries
#include "AlgorithmsBarrierBuffers.hpp"
#include "BufferedFrame2D.hpp"
#include "DEN/DenAsyncFrame2DWritter.hpp"
#include "DEN/DenProjectionMatrixReader.hpp"
#include "GEOMETRY/Geometry2DParallelI.hpp"
#include "GradientType.hpp"
#include "Kniha.hpp"
#include "MATRIX/LightProjectionMatrix.hpp"
#include "MATRIX/ProjectionMatrix.hpp"
#include "MATRIX/utils.hpp"
#include "NDRange/PBCT2DLocalNDRangeFactory.hpp"
#include "OPENCL/OpenCLManager.hpp"
#include "rawop.h"
#include "stringFormatter.h"

using namespace KCT::matrix;
namespace KCT {

class BasePBCT2DOperator : public virtual Kniha, public AlgorithmsBarrierBuffers
{
public:
    cl::NDRange guessProjectionLocalNDRange(bool barrierCalls);
    cl::NDRange guessBackprojectorLocalNDRange();

    BasePBCT2DOperator(uint32_t pdimx,
                       uint32_t pdimy,
                       uint32_t pdimz,
                       uint32_t vdimx,
                       uint32_t vdimy,
                       uint32_t vdimz,
                       uint32_t workGroupSize = 256)
        : AlgorithmsBarrierBuffers(pdimx, pdimy, pdimz, vdimx, vdimy, vdimz, workGroupSize)
        , pdimx(pdimx)
        , pdimy(pdimy)
        , pdimz(pdimz)
        , vdimx(vdimx)
        , vdimy(vdimy)
        , vdimz(vdimz)
        , workGroupSize(workGroupSize)
    {
        XDIM = uint64_t(vdimx) * uint64_t(vdimy) * uint64_t(vdimz);
        BDIM = uint64_t(pdimx) * uint64_t(pdimy) * uint64_t(pdimz);
        pdims = cl_int2({ int(pdimx), int(pdimy) });
        pdims_uint = cl_uint2({ pdimx, pdimy });
        vdims = cl_int3({ int(vdimx), int(vdimy), int(vdimz) });
        timestamp = std::chrono::steady_clock::now();
    }

    void initializeCVPProjector(bool barrierVariant, uint32_t LOCALARRAYSIZE = 7680);
    void initializeSiddonProjector(uint32_t probesPerEdgeX, uint32_t probesPerEdgeY);
    void initializeTTProjector();
    void initializeVolumeConvolution();
    void initializeProximal();
    void initializeGradient();
    void setGradientType(GradientType type);

    int initializeOpenCL(uint32_t platformID,
                         uint32_t* deviceIds,
                         uint32_t deviceIdsLength,
                         std::string xpath,
                         bool debug,
                         bool relaxed,
                         cl::NDRange projectorLocalNDRange = cl::NullRange,
                         cl::NDRange backprojectorLocalNDRange = cl::NullRange);

    void useJacobiVectorCLCode();

    /**
     * @param Z_LEVEL2D Geometry z coordinate at which all projection matrices are evaluated, the
     * whole volume (slab) uses this single level. Callers pass the slab center row
     * zLevel2DOrigin + slabFrom + (slabSize - 1) / 2, rows are at integer z.
     */
    int problemSetup(std::vector<std::shared_ptr<geometry::Geometry2DParallelI>> geometries,
                     double Z_LEVEL2D,
                     double voxelSpacingX,
                     double voxelSpacingY,
                     double volumeCenterX = 0.0,
                     double volumeCenterY = 0.0);

    int allocateXBuffers(uint32_t xBufferCount);
    int allocateBBuffers(uint32_t bBufferCount);
    int allocateTmpXBuffers(uint32_t xBufferCount);
    int allocateTmpBBuffers(uint32_t bBufferCount);
    std::shared_ptr<cl::Buffer> getBBuffer(uint32_t i);
    std::shared_ptr<cl::Buffer> getXBuffer(uint32_t i);
    std::shared_ptr<cl::Buffer> getTmpBBuffer(uint32_t i);
    std::shared_ptr<cl::Buffer> getTmpXBuffer(uint32_t i);

    double adjointProductTest(float* x, float* b);

    void setVerbose(bool verbose, std::string intermediatePrefix = "");

    std::vector<float> computeScalingFactors();

protected:
    const cl_float FLOATZERO = 0.0f;
    const cl_double DOUBLEZERO = 0.0;
    float FLOATONE = 1.0f;
    // Constructor defined variables
    cl_int2 pdims;
    cl_uint2 pdims_uint;
    cl_int3 vdims;

    // Problem setup variables
    double voxelSpacingX, voxelSpacingY, voxelSpacingZ;
    cl_double3 voxelSizes;
    cl_float3 voxelSizesF;
    cl_double2 volumeCenter;
    std::vector<std::shared_ptr<geometry::Geometry2DParallelI>> geometries;
    double Z_LEVEL2D;
    std::vector<cl_double3> PM3Vector;
    std::vector<float> scalingFactorVector;

    // Variables for projectors and openCL initialization
    bool useCVPProjector = true;
    bool useBarrierImplementation = false;
    uint32_t LOCALARRAYSIZE = 0;
    bool useSiddonProjector = false;
    cl_uint2 pixelGranularity = { 1, 1 };
    bool useTTProjector = false;
    bool useVolumeAsInitialX0 = false;

    uint32_t xBufferCount, bBufferCount, tmpXBufferCount, tmpBBufferCount;

    // Class functions
    /**
     * Write volume of the size XDIM into the DEN file.
     *
     * @param X buffer to write
     * @param x auxiliary vector to store float data from X
     * @param path output DEN file
     */
    void writeVolume(cl::Buffer& X, float* x, std::string path);
    /**
     * Write projections of the size BDIM into DEN file.
     *
     * @param B buffer to write
     * @param b auxiliary vector to store float data from B
     * @param path output DEN file
     */
    void writeProjections(cl::Buffer& B, float* b, std::string path);
    std::vector<cl_double16> inverseProjectionMatrices();

    // Printing and reporting
    void setTimestamp(bool finishCommandQueue);
    std::chrono::milliseconds millisecondsFromTimestamp(bool setNewTimestamp);
    std::string printTime(std::string msg, bool finishCommandQueue, bool setNewTimestamp);
    void reportTime(std::string msg, bool finishCommandQueue, bool setNewTimestamp);

    cl::NDRange projectorLocalNDRange;
    cl::NDRange projectorLocalNDRangeBarrier;
    cl::NDRange backprojectorLocalNDRange;
    /**
     * Backprojection X = AT(B)
     *
     * @param B Buffer of all projections from all reconstructed angles of the minimal size
     * BDIM*sizeof(float).
     * @param X Buffer of the size at least XDIM*sizeof(float) to be backprojected to.
     * @param initialProjectionIndex For OS SART 0 by default
     * @param projectionIncrement For OS SART 1 by default
     * @param additionalScaling Additional scaling.
     *
     * @return 0 on success
     */
    int backproject(cl::Buffer& B,
                    cl::Buffer& X,
                    uint32_t initialProjectionIndex = 0,
                    uint32_t projectionIncrement = 1,
                    float additionalScaling = 1.0f);

    int backproject_kaczmarz(cl::Buffer& B,
                             cl::Buffer& X,
                             uint32_t initialProjectionIndex = 0,
                             uint32_t projectionIncrement = 1,
                             float additionalScaling = 1.0f);
    /**
     * Projection B = A (X)
     *
     * @param X Buffer of the size at least XDIM*sizeof(float) to be projected.
     * @param B Buffer to write all projections from all reconstructed angles of the minimal size
     * BDIM*sizeof(float).
     * @param initialProjectionIndex For OS SART 0 by default
     * @param projectionIncrement For OS SART 1 by default
     * @param additionalScaling Additional scaling.
     *
     * @return
     */
    int project(cl::Buffer& X,
                cl::Buffer& B,
                uint32_t initialProjectionIndex = 0,
                uint32_t projectionIncrement = 1,
                float additionalScaling = 1.0f);

    /**
     * Compute Kaczmarz product, that is product of rows of the CT matrix.
     *
     * @param K output projection vector
     * @param initialProjectionIndex
     * @param projectionIncrement
     * @param additionalScaling
     *
     * @return
     */
    int kaczmarz_product(cl::Buffer& K,
                         uint32_t initialProjectionIndex = 0,
                         uint32_t projectionIncrement = 1,
                         float additionalScaling = 1.0f);

    // Protected methods for calculating gradients
    GradientType useGradientType;
    int volume_gradient2D(cl::Buffer& F, cl::Buffer& GX, cl::Buffer& GY);
    int volume_gradient2D_adjoint(cl::Buffer& GX, cl::Buffer& GY, cl::Buffer& D);

    std::vector<std::shared_ptr<cl::Buffer>> x_buffers, tmp_x_buffers;
    std::vector<std::shared_ptr<cl::Buffer>> b_buffers, tmp_b_buffers;
    std::chrono::time_point<std::chrono::steady_clock> timestamp;

    bool verbose = false;
    std::string intermediatePrefix = "";

    const uint32_t pdimx, pdimy, pdimz, vdimx, vdimy, vdimz;
    const uint32_t workGroupSize;
    uint64_t BDIM, XDIM;

private:
    bool gradientInitialized = false;
    bool isLocalRangeAdmissible(cl::NDRange& localRange);
    void checkLocalRange(cl::NDRange& localRange, std::string name);
};

} // namespace KCT
