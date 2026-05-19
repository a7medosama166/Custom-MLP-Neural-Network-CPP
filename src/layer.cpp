#include "layer.h"
#include "trainer.h"
#include <fstream>
#include <iomanip>
#include <cmath>

// Constructor: Initialize layer dimensions and memory
layer:: layer(int myin, int myout, double myalfa,int* myPnPatern)
    :nIn(myin), nOut(myout),alfa(myalfa), pnPat(myPnPatern)
{
    int i, j;
    double scale = sqrt(1.0 / nIn); // Scaling factor for weight initialization
    w     = matD(nOut,nIn); // Weights matrix
    dw    = matD(nOut,nIn); // Weight gradients
    b     = matD(nOut);    // Biases
    db    = matD(nOut);    // Bias gradients


    prev_dw = matD(nOut, nIn); // Momentum buffer for weights
    prev_db = matD(nOut);      // Momentum buffer for biases
    momentum = 0.9;            // Default momentum value


    mOutF = matD(nOut); // Forward output array
    mOutB = matD(nIn);  // Backward error array
    for(i=0; i<nOut; i++)
    {
        for(j=0; j<nIn; j++)
        {
            // Randomized weight initialization
            w[i][j] = (((rand() % 1000) / 1000.0) * 2.0 - 1.0) * scale;
            prev_dw[i][j]=0;
        }

        b[i]=0; // Initialize biases to zero
        prev_db[i]=0;
    }
}

////////////////////////////////////////////////////////////////////

// Reset all gradients to zero before a new batch
void layer::clear_dw_and_db()
{
    int i, j;
    for(j=0; j<nOut; j++)
    {
        db[j] = 0;
        for(i=0; i<nIn; i++)
        {
            dw[j][i] = 0;
        }
    }
}

////////////////////////////////////////////////////////////////////

void layer::BP () // Backpropagation
{
    int i,j;
    double dz;
//-------------------initialization----------------------
    for(i=0; i<nIn; i++) mOutB[i]=0; // Clear backward error

//-----------------------main loops----------------------
    for(j=0; j<nOut; j++)
    {
        dz=pInB[j]*(1.2-(mOutF[j]*mOutF[j]));
        db[j]+= dz; // Accumulate bias gradient
        for(i=0; i<nIn; i++)
        {
            dw[j][i]+= dz*pInF[i]; // Accumulate weight gradient
            mOutB[i]+=w[j][i]*dz;  // Pass error backward
        }
    }
}
////////////////////////////////////////////////////////////////////

void layer::updateWeights() // updateWeights
{
    int i, j;
    double currentChange,finalChange;

    for(j=0; j<nOut; j++)
    {
        // Update bias with momentum
        currentChange = db[j] * alfa / tr->batchSize; ;

        finalChange = currentChange + (momentum * prev_db[j]);

        b[j] += finalChange;

        prev_db[j] = finalChange;


        for(i=0; i<nIn; i++)
        {
            // Update weights with momentum
            currentChange = dw[j][i] * alfa / tr->batchSize; ;

            finalChange = currentChange + (momentum * prev_dw[j][i]);

            w[j][i] += finalChange;

            prev_dw[j][i] = finalChange;
        }
    }
    clear_dw_and_db(); // Reset gradients after update
}
////////////////////////////////////////////////////////////////////

void layer::FF() // Forward Feed
{
    int i,j;
    double z,a;
    for(j=0; j<nOut; j++)
    {
        z=0.0;
        for(i=0; i<nIn; i++)
        {
            z+=w[j][i]*pInF[i]; // Weighted sum
        }
        z+=b[j]; // Add bias
        mOutF[j] = tanh(z); // Activation function
    }
}
//////////////////////////////////////////////////////////////////////

void layer::makeBefore(layer* L) //connect phantom before L
{
    pInB=L->mOutB;
    L->pInF= mOutF;
}/////////////////////////////////////////////////////////////////////


void layer::save_whight(ofstream& file)// Save weights and biases to file
{
    file << fixed << setprecision(4);

    for (int i=0; i<nOut; i++)
    {
        for(int j=0; j<nIn; j++)
        {
            file << w[i][j] << " ";
        }

        file<<b[i]<<" "<< endl;
    }

}

/////////////////////////////////////////////////////////////////////////////

void layer::load_weights(ifstream& file)// Load weights and biases from file
{

    for (int i=0; i<nOut; i++)
    {
        for(int j=0; j<nIn; j++)
        {
            file >> w[i][j] ;
        }

        file>>b[i];
    }
}

//////////////////////////////////////////////////////////////////////


void layer::save_momentum(ofstream& file)// Save momentum states to file
{
    file << fixed << setprecision(4);

    for (int i = 0; i < nOut; i++)
    {
        for (int j = 0; j < nIn; j++)
        {
            file << prev_dw[i][j] << " ";
        }
        file << prev_db[i] << endl;
    }
}

void layer::load_momentum(ifstream& file) // Load momentum states from file
{

    for (int i = 0; i < nOut; i++)
    {
        for (int j = 0; j < nIn; j++)
        {
            file >> prev_dw[i][j];
        }
        file >> prev_db[i];
    }
}


//////////////////////////////////////////////////////////////////////

void layer::print()//to print wights
{
    int i,j;

    cout << "No of Input    ="<< nIn  <<  endl;
    cout << "No of Output   ="<< nOut <<  endl;
    cout << "Alfa Value     ="<< alfa <<  endl;

    for(i=0; i<nOut  ; i++)
    {
        cout<<"w["<<i+1<<"] = ";
        for(j=0; j<nIn; j++) cout<<w[i][j]<<" , ";
        cout<< "b["<<i+1<<"] = "<<b[i]<<endl;
    }
}
/////////////////////////////////////////////////////////////////////////

void layer::applyDecay(double lambda)// Weight Decay
{
    for (int j = 0; j < nOut; j++)
    {
        for (int i = 0; i < nIn; i++)
        {

            w[j][i] *= (1.0 - lambda);
        }
    }
}
