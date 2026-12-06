#include <jetson-utils/videoSource.h>
#include <jetson-utils/videoOutput.h>
#include <stdio.h>
#include <cuda_runtime.h>
#include <vector>


//calculate grayscale value for each pixel
__device__ unsigned char rgb2gray(uchar4 pixel){

    //grayscale formula
    float gray = 0.299*pixel.x + 0.587*pixel.y + 0.114*pixel.z;

    return (unsigned char)gray;
}

__global__ void rgb2grayKernel(uchar4* inputImage, uchar4* outputImage, int width, int height){

    //calculate global thread index
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    //total number of pixels
    int numPixels = width * height;

    //check that thread is inside image
    if(index < numPixels){

        //calculate grayscale intensity 
        unsigned char g = rgb2gray(inputImage[index]);
       
        //store grayscale pixel in output image
        outputImage[index] = make_uchar4(g, g, g, 255);
    }
}

//Reduce grayscale image to a sum of pixel intensities
__global__ void reduceSum(uchar4* input, int* output, int n)
{
    //dynamic allocated shared memory
    extern __shared__ int partialSum[];
    //thread index within block
    unsigned int tid = threadIdx.x;
    //start position is input array for the block
    unsigned int start = 2*blockIdx.x*blockDim.x;

    //calculate index of both pixels handled by the thread
    unsigned int index1 = start + tid;
    unsigned int index2 = start + tid + blockDim.x;

    //use 0 for pixels outside image
    int value1 = 0;
    int value2 = 0;

    //read pixel intensities if inside image
    if(index1 < n)
        value1 = input[index1].x;

    if(index2 < n)
        value2 = input[index2].x;

    //perform first reduction step while loading
    partialSum[tid] = value1 + value2;
    
    //first reduction step has already been made so I start stride at
    //half the block size so it doesn't go out of bounds
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        //wait until all threads have finished previous step
        __syncthreads();

        //only threads within current stride can perform addition
        if (tid < stride)
            partialSum[tid] += partialSum[tid + stride];
    }

    //ensure reduction is complete
    __syncthreads();

    //store final sum for block
    if (tid == 0)
        output[blockIdx.x] = partialSum[0];
}

//find minimum grayscale intensity
__global__ void reduceMin(uchar4* input, int* output, int n)
{
    //dynamic allocated shared memory
    extern __shared__ int partialMin[];
    //thread index within block
    unsigned int tid = threadIdx.x;
    //start position is input array for the block
    unsigned int start = 2*blockIdx.x*blockDim.x;

    //calculate index of both pixels handled by the thread
    unsigned int index1 = start + tid;
    unsigned int index2 = start + tid + blockDim.x;

    //use 255 for pixels outside image
    int value1 = 255;
    int value2 = 255;

    //read pixel intensities if inside image
    if(index1 < n)
        value1 = input[index1].x;

    if(index2 < n)
        value2 = input[index2].x;

    //store smaller value instead of adding
    partialMin[tid] = min(value1, value2);
    
    //first reduction step has already been made so I start stride at
    //half the block size so it doesn't go out of bounds
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        //wait until all threads have finished previous step
        __syncthreads();

        //compare partial minimum values
        if (tid < stride)
            partialMin[tid] = min(partialMin[tid], partialMin[tid + stride]);
    }

    //ensure reduction is complete
    __syncthreads();

    //store min value for block
    if (tid == 0)
        output[blockIdx.x] = partialMin[0];
}

//find maximum grayscale intensity
__global__ void reduceMax(uchar4* input, int* output, int n)
{
    //dynamic allocated shared memory
    extern __shared__ int partialMax[];
    //thread index within block
    unsigned int tid = threadIdx.x;
    //start position is input array for the block
    unsigned int start = 2*blockIdx.x*blockDim.x;

    //calculate index of both pixels handled by the thread
    unsigned int index1 = start + tid;
    unsigned int index2 = start + tid + blockDim.x;

    //use 0 for pixels outside image
    int value1 = 0;
    int value2 = 0;

    //read pixel intensities if inside image
    if(index1 < n)
        value1 = input[index1].x;

    if(index2 < n)
        value2 = input[index2].x;

    //store bigger value instead of adding
    partialMax[tid] = max(value1, value2);
    
    //first reduction step has already been made so I start stride at
    //half the block size so it doesn't go out of bounds
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        //wait until all threads have finished previous step
        __syncthreads();

        //compare partial max values
        if (tid < stride)
            partialMax[tid] = max(partialMax[tid], partialMax[tid + stride]);
    }

    //ensure reduction is complete
    __syncthreads();

    //store max value for block
    if (tid == 0)
        output[blockIdx.x] = partialMax[0];
}



int main( int argc, char** argv )
{
    // create input/output streams
    videoSource* input  = videoSource::Create(argc, argv, ARG_POSITION(0));
    videoOutput* output = videoOutput::Create(argc, argv, ARG_POSITION(1));

    //create second window for grayscale image
    videoOutput* grayOut = videoOutput::Create("display://0");

    if ( !input )
        return 0;

    //grayscale output buffer
    uchar4* gray   = NULL;
    int grayWidth  = 0;
    int grayHeight = 0;

    //cpu buffers for partial reduction
    std::vector<int> h_sum;
    std::vector<int> h_min;
    std::vector<int> h_max;

    //gpu buffers for partial reduction
    int* d_sum = NULL;
    int* d_min = NULL;
    int* d_max = NULL;

    //reduction parameters
    const int reductionThreads = 512;
    //allocate 1 int in shared memory per reduction thread
    const int smemSize = reductionThreads * sizeof(int);

    //reduction blocks
    int reductionBlocks = 0;
    
    // capture/display loop
    while (true)
    {
        //pointer to captured image
        uchar4* image = NULL; // can be uchar3, uchar4, float3, float4
        int status    = 0;    // see videoSource::Status

        if ( !input->Capture(&image, 1000, &status) ) // 1000ms timeout (default)
        {
            if (status == videoSource::TIMEOUT)
                continue;

            break; // EOS (end of stream)
        }

        //get image dimensions
        int width  = input->GetWidth();
        int height = input->GetHeight();

        //calculate number of pixels
        int numPixels = width * height;

        //allocate memory for grayscale output
        //re allocate only if dimensions in image change
        if(gray == NULL || grayWidth != width || grayHeight != height){

            if(gray != NULL)
                cudaFree(gray);

            gray = NULL;

            cudaError_t err = cudaMallocManaged(&gray, width * height * sizeof(uchar4));

            if(err != cudaSuccess){

                printf("malloc error: %s\n", cudaGetErrorString(err));
                    break;
            }

            //remember dimensions of allocated buffer
            grayWidth  = width;
            grayHeight = height; 

            //each reduction thread handles 2 pixels
            reductionBlocks = (numPixels + reductionThreads * 2 - 1) / (reductionThreads * 2);

            cudaFree(d_sum);
            cudaFree(d_min);
            cudaFree(d_max);
            
            //allocate gpu memory for reduction
            cudaMalloc(&d_sum, reductionBlocks * sizeof(int));
            cudaMalloc(&d_min, reductionBlocks * sizeof(int));
            cudaMalloc(&d_max, reductionBlocks * sizeof(int));
            //allocate space for cpu
            h_sum.resize(reductionBlocks);
            h_min.resize(reductionBlocks);
            h_max.resize(reductionBlocks);
        }

        //set number of threads per block
        int threadsPerBlock = 256;

        //calculate how many blocks are needed
        int blocksPerGrid = (numPixels + threadsPerBlock - 1) / threadsPerBlock;

        //launch CUDA grayscale kernel
        rgb2grayKernel<<<blocksPerGrid, threadsPerBlock>>>(image, gray, width, height);

        //launch reduction kernels
        reduceSum<<<reductionBlocks, reductionThreads, smemSize>>>(gray, d_sum, numPixels);
        reduceMin<<<reductionBlocks, reductionThreads, smemSize>>>(gray, d_min, numPixels);
        reduceMax<<<reductionBlocks, reductionThreads, smemSize>>>(gray, d_max, numPixels);

        //copy reduction results from gpu to cpu
        cudaMemcpy(h_sum.data(), d_sum, reductionBlocks * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_min.data(), d_min, reductionBlocks * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_max.data(), d_max, reductionBlocks * sizeof(int), cudaMemcpyDeviceToHost);

        //initialize reduction values
        int sum      = 0;
        int minValue = 255;
        int maxValue = 0;

        //complete reductions on cpu
        for(int i = 0; i < reductionBlocks; i++){
            sum += h_sum[i];

            if(h_min[i] < minValue)
                minValue = h_min[i];

            if(h_max[i] > maxValue)
                maxValue = h_max[i];
        }

        //calculate mean grayscale intensity
        float mean = (float)sum / numPixels;

        //print reduction results
        printf("min: %d | max: %d | mean: %.2f\n", minValue, maxValue, mean);

        if ( output != NULL )
        {
            //display captured image
            output->Render(image, input->GetWidth(), input->GetHeight());

            // Update status bar
            char str[256];
            sprintf(str, 
                    "Camera Viewer (%ux%u) | %0.1f FPS", 
                    input->GetWidth(),
                    input->GetHeight(), 
                    output->GetFrameRate());
            output->SetStatus(str);
            if (!output->IsStreaming()) // check if the user quit
                break;
        }

        if(grayOut != NULL){

            //display new grayscale image
            grayOut->Render(gray, width, height);

            //display min, max and mean in image
            char str[256];
            sprintf(str, "Min: %d | Max: %d | Mean: %.2f", minValue, maxValue, mean);
            grayOut->SetStatus(str);

            //check if grayscale window is closed
            if(!grayOut->IsStreaming())
                break;
        }
    }
        //wait for GPU work before memory release
        cudaDeviceSynchronize();

        //free allocated grayscale buffer
        if(gray != NULL)
            cudaFree(gray);
        //free allocated reduction buffers
        cudaFree(d_sum);
        cudaFree(d_min);
        cudaFree(d_max);
        
        return 0;   
}
