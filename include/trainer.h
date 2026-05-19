#ifndef TRAINER_H
#define TRAINER_H

#include <iostream>
#include <cstdlib>
#include <cmath>
#include <conio.h>
#include <iomanip>
#include <ctime>
#include "matrix.h"
#include "layer.h"
#include "trainSet.h"
#include "net.h"
using namespace std;
class trainSet;
class layer;
class net;

const int Cont=0;  // Normal training mode
const int Done=1;  // Goal reached mode

class trainer
{
public:
    trainSet* ts;       // Pointer to current training dataset
    net* Net;           // Pointer to the neural network
    double MaxError;    // Tracks the highest error in a cycle
    double Loss;        // Summed error for the epoch
    int errorCount;     // Number of incorrectly predicted patterns
    double * pa;       // Pointer to the actual output (final layer)
    double * mda;      // Memory for calculating de/do derivatives
    int mode;           // Status: Continue (0) or Done (1)
    int total_cycles;   // Global counter for training total cycles
    double timeInSeconds; // Total training time

    int* pnIn;
    int* pnOut;
    int* pnPat;          // Total patterns in dataset
    double ** px;        // Input feature pointers
    double ** py;        // Target label pointers

    trainer(net* theNet,trainSet* ts);
    ~trainer();
    void   NFF ();       // Trigger network forward pass
    void   NBP ();       // Trigger network backpropagation
    void   update(int k);     // Calculate error derivatives
    void   printTs_out();     // Print prediction details
    int train(int cycles, trainSet* testTs, int targetError);

    int  batchSize;           // Number of samples before weight update
    void shuffling();         // Randomize pattern order
    int* pIndx;               // Array of shuffled indices
    void printTs_out_by_pattern(int k);

    // files_cycles_and_times
    void save_time_and_cycles_in_file(string filename);
    void load_time_and_cycles_from_file(string filename);

    // test
    double test(trainSet* testSet);
    double test_2(trainSet* testSet);

    // applyRandom_images in data
    bool use_applyRandom_images = false; // Toggle for image distortion
    double augmentedBuffer[784];   // Temporary storage for distorted image
    void applyRandom_images(double* original, double* augmented);
};

#endif // TRAINER_H
