#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <time.h>
#include <arm_neon.h>


#define MAX_THREADS 64 //the most threads the program can start

//standard multiplication
void mult_std(float* a, float* b, float* r, int num){

    for(int i = 0; i < num; i++){
        r[i] = a[i] * b[i];
    }
}

//vector multiplication
void mult_vect(float* a, float* b, float* r, int num){

    float32x4_t va, vb, vr;

    for(int i = 0; i < num; i += 4){
        va = vld1q_f32(&a[i]);
        vb = vld1q_f32(&b[i]);

        vr = vmulq_f32(va, vb);

        vst1q_f32(&r[i], vr);
    }
}

struct work { //everything one thread needs
    float *a, *b, *r; //start of this thread's part
    int count;        //number of elements in the part
    int reps;         //number of passes
    int use_neon;     //same worker function can use either NEON or standard mults
};


void* worker(void *arg){

    struct work* w = (struct work*)arg;

    //TODO: repeat w->reps times: mult_std(w->a, w->b, w->r, w->count);
    for(int k = 0; k < w->reps; k++){
        if(w->use_neon == 1){
            mult_vect(w->a, w->b, w->r, w->count);
        }
        else{
            mult_std(w->a, w->b, w->r, w->count);
        }
    }

    return NULL;
}

int main(int argc, char* argv[]){

    //in main: read the settings from the command line, as in multiply.c
    int nthreads    = (argc > 1) ? atoi(argv[1]) : 6;         //number of threads
    int num         = (argc > 2) ? atoi(argv[2]) : 100000000; //array length
    int reps        = (argc > 3) ? atoi(argv[3]) : 1;         //passes
    int use_neon    = (argc > 4) ? atoi(argv[4]) : 0;         // 0 for mult_std, 1 for mult_vect

    //check that arguments are valid, max 12 threads and partitioning divisible by 16
    if(nthreads < 1         || 
        nthreads > 12       || 
        num < 16 * nthreads || 
        num % 16 != 0       || 
        reps < 1            || 
        use_neon < 0        || 
        use_neon > 1){

        printf("invalid arguments");
        return 1;
    }
    
    //memory allocation for arrays
    float *a = (float*)aligned_alloc(16, num*sizeof(float));
    float *b = (float*)aligned_alloc(16, num*sizeof(float));
    float *r = (float*)aligned_alloc(16, num*sizeof(float));

    //memory allocation check
    if(a == NULL || b == NULL || r == NULL){

        printf("malloc failed");

        free(a);
        free(b);
        free(r);

        return 1;
    }

    //initialize arrays
    for(int i = 0; i < num; i++){
        a[i] = (i % 127) * 0.1457f;
        b[i] = (i % 331) * 0.1231f;
        r[i] = 0.0f;
    }

    // ... allocate and fill a, b, and r ad in multiply.c ...
    //max threads is 12
    pthread_t    th[12];
    struct work  w[12]; //one struct per thread: never pass &t
    //divide arrays among threads
    //16 floats = 64 bytes = 1 cache line
    int part     = (num / nthreads / 16) * 16;

    struct timespec ts_start;
    struct timespec ts_end;

    //measure execution time
    clock_gettime(CLOCK_MONOTONIC, &ts_start);

    //create all worker threads
    for(int t = 0; t < nthreads; t++){
        //TODO: fill in w[t] (the last thread also takes the rest)
        //TODO: pthread_create(&th[1], NULL, worker, &w[t]);

        //calculate which part of the array the thread handles
        int start = t * part;

        //last thread gets remaining elements
        int count = (t == nthreads - 1) ? num - start : part;

        //give thread its part of the arrays
        w[t].a = a + start;
        w[t].b = b + start;
        w[t].r = r + start;

        //tell thread how much work to do
        w[t].count      = count;
        w[t].reps       = reps;
        w[t].use_neon   = use_neon;

        //start the thread
        pthread_create(&threads[t], NULL, worker, &w[t]);
    } 
    
    //TODO: pthread_join all threads, THEN the end time

    //wait for every thread to finish
    for(int t = 0; t < nthreads; t++){
        pthread_join(threads[t], NULL);
    }

    //stop timer
    clock_gettime(CLOCK_MONOTONIC, &ts_end);

    //calculate elapsed time
    double duration = (ts_end.tv_sec - ts_start.tv_sec) + (ts_end.tv_nsec - ts_start.tv_nsec) * 1e-9;

    printf("Threads:      %d\n", nthreads);
    printf("Mode:         %d\n", use_neon);
    printf("Elapsed time: %f\n", duration);

    free(a);
    free(b);
    free(r);

    return 0;
}
