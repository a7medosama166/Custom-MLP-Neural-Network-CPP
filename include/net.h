#ifndef NET_H
#define NET_H

#include <iostream>
#include <cstdlib>
#include <cmath>
#include <conio.h>
#include <iomanip>
#include <ctime>
#include "matrix.h"
#include "layer.h"
#include "trainSet.h"
using namespace std;
class trainSet;
class trainer;
class layer;

class net
{
public:
    int  nL;           // Number of layers in the network
    int* pnIn;         // Pointer to input feature count
    int* nForLayers;   // Array storing neuron count for each layer
    int* pnPatterns;   // Pointer to dataset sample count
    float alfa;        // Network-wide learning rate
    trainSet* pts;     // Pointer to the training dataset
    layer** Ls;        // Dynamic array of pointers to layer objects

    // Constructors and Setup
    net();
    net(int mynL,trainSet* myts);
    void Init(int mynL, trainSet* myts);
    layer* operator[](int i); // Access layer objects like an array
    void Creat();             // Network memory allocation and linking
    void print();             // Display network summary

    // Training Helpers
    void BatchUpdate();       // Finalize weight updates
    void clear_dw_and_db_for_all_layer();         // Reset gradients for new step
    void applyDecay_for_all_layer(double lambda); // Weight decay operation

    // I/o files
    void updata_wights_in_file(string file_name);
    void load_wights_from_file(string file_name);
    void Save_Momentum_in_file(string filename);
    void Load_Momentum_from_file(string filename);
};
#endif // NET_H
