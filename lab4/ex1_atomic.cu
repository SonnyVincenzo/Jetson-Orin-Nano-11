#include <jetson-utils/videoSource.h>
#include <jetson-utils/videoOutput.h>
#include <stdio.h>

typedef unsigned int hist_t;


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


__global__ void calcHistogramKernel(uchar4* image, hist_t* histogram, int width, int height){

    //calculate global thread index
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    //total number of pixels
    int numPixels = width * height;

    //check that thread is inside image
    if(index < numPixels){

        //read grayscale intensity
        unsigned char g = image[index].x;

        //atomicAdd function
        atomicAdd(&histogram[g], 1);
    }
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
    uchar4* gray = NULL;
    int grayWidth  = 0;
    int grayHeight = 0;

    //histogram CPU
    hist_t histogram[256];
    //histogram GPU
    hist_t* d_histogram = NULL;
    //allocate device memory for histogram
    cudaMalloc(&d_histogram, 256 * sizeof(hist_t));
    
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
        }

        //set number of threads per block
        int threadsPerBlock = 256;

        //calculate how many blocks are needed
        int blocksPerGrid = (width * height + threadsPerBlock - 1) / threadsPerBlock;

        //launch CUDA grayscale kernel
        rgb2grayKernel<<<blocksPerGrid, threadsPerBlock>>>(image, gray, width, height);

        //reset all histogram bins to zero before each frame
        cudaMemset(d_histogram, 0, 256 * sizeof(hist_t));

        //launch CUDA histogram kernel
        calcHistogramKernel<<<blocksPerGrid, threadsPerBlock>>>(gray, d_histogram, width, height);
        //copy histogram from GPU to CPU
        cudaMemcpy(histogram, d_histogram, 256 * sizeof(hist_t), cudaMemcpyDeviceToHost);
        //calculate sum of all histogram bins
        hist_t sum = 0;

        for(int i = 0; i < 256; i++){
            sum += histogram[i];
        }

        //print results
        printf("histogram sum: %u | Expected: %d\n", sum, width * height);

        //calculate number of dark and light pixels
        hist_t dark  = 0;
        hist_t light = 0;

        for(int i = 0; i < 64; i++){
            
            dark += histogram[i]; 
        }

        for(int i = 192; i < 256; i++){
            
            light += histogram[i]; 
        }

        //print number of dark and light pixels
        printf("dark: %u | light: %u\n", dark, light);


        if ( output != NULL )
        {
            //display captured image
            output->Render(image, input->GetWidth(), input->GetHeight());

            // Update status bar
            char str[256];
            sprintf(str, 
                    "Camera Viewer (%ux%u) | %0.1f FPS | Sum: %u", 
                    input->GetWidth(),
                    input->GetHeight(), 
                    output->GetFrameRate(),
                    sum);
            output->SetStatus(str);
            printf("fps: %.1f\n", output->GetFrameRate());
            if (!output->IsStreaming()) // check if the user quit
                break;
        }

        if(grayOut != NULL){

            //display new grayscale image
            grayOut->Render(gray, width, height);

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
        //free allocated histogram buffer
        cudaFree(d_histogram);
        
        return 0;   
}
