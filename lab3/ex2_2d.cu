#include <jetson-utils/videoSource.h>
#include <jetson-utils/videoOutput.h>
#include <stdio.h>


//calculate grayscale value for each pixel
__device__ unsigned char rgb2gray(uchar4 pixel){

    //grayscale formula
    float gray = 0.299*pixel.x + 0.587*pixel.y + 0.114*pixel.z;

    return (unsigned char)gray;
}

__global__ void rgb2grayKernel(uchar4* image, int width, int height){

    //calculate global thread index
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x < width && y < height){

        //convert coordinates into image array index
        int index = y * width + x;

        //read pixel
        uchar4 pixel = image[index];

        //calculate grayscale value
        unsigned char gray = rgb2gray(pixel);

        //set rgb to same grayscale value
        pixel.x = gray;
        pixel.y = gray;
        pixel.z = gray;

        //write modified pixel back to memory
        image[index] = pixel;

    }
}


int main( int argc, char** argv )
{
    // create input/output streams
    videoSource* input = videoSource::Create(argc, argv, ARG_POSITION(0));
    videoOutput* output = videoOutput::Create(argc, argv, ARG_POSITION(1));

    if ( !input )
        return 0;
    
    // capture/display loop
    while (true)
    {
        //pointer to captured image
        uchar4* image = NULL; // can be uchar3, uchar4, float3, float4
        int status    = 0; // see videoSource::Status

        if ( !input->Capture(&image, 1000, &status) ) // 1000ms timeout (default)
        {
            if (status == videoSource::TIMEOUT)
                continue;

            break; // EOS (end of stream)
        }

        //get image dimensions
        int width = input->GetWidth();
        int height = input->GetHeight();

        //set number of threads per block
        dim3 threadsPerBlock(16, 16);

        //calculate how many blocks are needed
        dim3 blocksPerGrid((width + threadsPerBlock.x - 1) / threadsPerBlock.x,
                           (height + threadsPerBlock.y - 1) / threadsPerBlock.y);

        //launch CUDA grayscale kernel
        rgb2grayKernel<<<blocksPerGrid, threadsPerBlock>>>(image, width, height);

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
            printf("fps: %.1f\n", output->GetFrameRate());
            if (!output->IsStreaming()) // check if the user quit
                break;
        }
    }
}