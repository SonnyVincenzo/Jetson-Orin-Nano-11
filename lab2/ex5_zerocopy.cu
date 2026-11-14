#include <iostream>
#include <math.h>

__global__ void multKernel(int n, float* a, float* b, float* c)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = index; i < n; i+= stride) {
        c[i] = a[i] * b[i];
    }
}
    int main() {
    int N = 1<<26;
    float *h_a, *h_b, *h_c;
    float *d_a, *d_b, *d_c;

    // Host memory that the GPU can reach directly
    cudaHostAlloc(&h_a, N * sizeof(float), cudaHostAllocMapped);
    cudaHostAlloc(&h_b, N * sizeof(float), cudaHostAllocMapped);
    cudaHostAlloc(&h_c, N * sizeof(float), cudaHostAllocMapped);
    // The GPU's address of the same memory: no new memory, no copy
    cudaHostGetDevicePointer(&d_a, h_a, 0);
    cudaHostGetDevicePointer(&d_b, h_b, 0);
    cudaHostGetDevicePointer(&d_c, h_c, 0);

    // Initialize host data
    for (int i = 0; i < N; i++)
    {
        h_a[i] = 2.0f;
        h_b[i] = 3.0f;
    }
    // Copy data from host to device
    //cudaMemcpy(d_a, h_a, N * sizeof(float), cudaMemcpyHostToDevice);
    //cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice);
    // Launch the kernel
    int blockSize = 256;
    int numBlocks = (N + blockSize - 1) / blockSize;
    multKernel<<<numBlocks, blockSize>>>(N, d_a, d_b, d_c);

    //wait for gpu to finish before cpu reads results
    cudaDeviceSynchronize();

    // Copy result back to host
    //cudaMemcpy(h_c, d_c, N * sizeof(float), cudaMemcpyDeviceToHost);
    // Check result for errors (all values should be 6.0f)
    float maxError = 0.0f;
    for (int i = 0; i < N; i++)
        maxError = fmax(maxError, fabs(h_c[i] - 6.0f));
    std::cout << "Max error: " << maxError << std::endl;
    // Clean up
    cudaFreeHost(h_a);
    cudaFreeHost(h_b);
    cudaFreeHost(h_c);

    return 0;
}