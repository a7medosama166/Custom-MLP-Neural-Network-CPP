#ifndef LAYER_H
#define LAYER_H
#include <iostream>
#include <cstdlib>
#include <cmath>
#include <conio.h>
#include <iomanip>
#include <ctime>
#include "matrix.h"
#include "trainSet.h"
using namespace std;
class trainSet;
class trainer;
class layer
{
    public:
    int nIn;         // Number of input neurons
    int nOut;        // Number of output neurons
    double alfa;     // Learning rate
    double** w ;     // Weight matrix
    double** dw;     // Weight gradients
    double* b;      // Bias vector
    double* db;     // Bias gradients
    double* mOutF;   // Layer output (Forward)
    double* mOutB;   // Error signal (Backward)
    double* pInF;    // Pointer to input data from previous layer
    double* pInB;    // Pointer to error signal from next layer
    int* pnPat;      // Pointer to dataset pattern count
    trainer * tr;    // Pointer to the trainer object

    // Member Functions
    layer(int myin, int myout, double myalfa,int* myPnPatern);
    void makeBefore(layer* L); // Connect layers sequentially
    void print();              // Console output of weights
    void printOut();           // Console output of activations
    void FF();                 // Forward pass
    void BP();                 // Backward pass

    double** prev_dw;          // Previous weight changes for momentum
    double* prev_db;           // Previous bias changes for momentum
    double   momentum;         // Momentum factor

    void updateWeights();      // Apply optimizer update
    void clear_dw_and_db();         // Reset gradients
    void applyDecay(double lambda); // Weight decay regularization

    // File I/O
    void save_whight(ofstream& file);
    void load_weights(ifstream& file);
    void save_momentum(ofstream& file);
    void load_momentum(ifstream& file);
};

#endif // LAYER_H
