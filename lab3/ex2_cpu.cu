#include <jetson-utils/videoSource.h>
#include <jetson-utils/videoOutput.h>
#include <stdio.h>
//measure cpu execution time
#include <chrono> 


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

        //start measuring cpu execution time
        auto start = std::chrono::steady_clock::now();

        //go through every pixel, one at a time
        for(int i = 0; i < width * height; i++){

            //read pixel
            uchar4 pixel = image[i];

            //grayscale formula
            float gray = 0.299*pixel.x + 0.587*pixel.y + 0.114*pixel.z;

            //set rgb to same grayscale value
            pixel.x = (unsigned char)gray;
            pixel.y = (unsigned char)gray;
            pixel.z = (unsigned char)gray;

            //write modified pixel back to image
            image[i] = pixel;
        }

        //stop measuring cpu execution time
        auto end = std::chrono::steady_clock::now();

        //calculate elapsed time in milliseconds
        double cpuTime = std::chrono::duration<double, std::milli>(end - start).count();

        //print cpu execution time
        printf("CPU time: %.3f ms\n", cpuTime);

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