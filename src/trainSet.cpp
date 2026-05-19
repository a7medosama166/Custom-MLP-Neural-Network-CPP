#include "trainSet.h"

trainSet::trainSet()
{
}
////////////////////////////////////////////////////////////////////////
void trainSet::Create()
{   x    = matD(nPat,nIn);       // full input data
    y    = matD(nPat,nOut);      // full output data
}
////////////////////////////////////////////////////////////////////////
void trainSet::XfillRand( int p) // to fill x with random variable
{   for(int j=0; j<nIn; j++)
        for(int n=0; n<nPat; n++)
        {   double  r = rand() % 100;
            if(r>p) r = 1;
            else    r = -1;
            x[n][j]   = r;
        }
}
////////////////////////////////////////////////////////////////////////
void trainSet::YfillParity () // to fill y with parity.
{   int i,j,pluss;
    for(j=0; j<nPat; j++)
    {   pluss=0;
        for(i=0; i<nIn; i++)
            if(x[j][i]==1)   pluss+=1;
        y[j][0]=-1;
        for(i=1; i<=nIn; i+=2)
            if  (pluss==i)  y[j][0]=1;
    }
}
////////////////////////////////////////////////////////////////
void  trainSet::printTs()
{   int i,j;
    cout<<"Ts="<<endl;
    for(i=0; i<nPat; i++)
    {   for(j=0; j<nIn; j++)
            cout<<setw(3)<<x[i][j]<<" ";
        cout<<"="<<setw(9);
        for(j=0; j<nOut; j++)   cout<<setw(3)<<y[i][j];
        cout<<endl;
    }
}

///////////////////////////////////////////////////////////////

unsigned int readI(ifstream* inDataFile)
{
    unsigned char a,b,c,d;
    inDataFile->read((char*)(&a), sizeof(char));
    inDataFile->read((char*)(&b), sizeof(char));
    inDataFile->read((char*)(&c), sizeof(char));
    inDataFile->read((char*)(&d), sizeof(char));
    return d + 256*c + 65536*b + 16777216*a;
}

//////////////////////////////////////////////////////////////////////////

void trainSet::loadMNIST(const char* imageFile, const char* labelFile)//load minist data
{
    ifstream imF(imageFile, ios::binary | ios::in);
    ifstream labF(labelFile, ios::binary | ios::in);

    if (!imF || !labF) {
        cout << "Error: Could not open MNIST files (" << imageFile << ", " << labelFile << ")" << endl;
        exit(1);
    }

    unsigned int magicNum = readI(&imF);
    unsigned int numImages = readI(&imF);//number of images
    unsigned int rows = readI(&imF);
    unsigned int cols = readI(&imF);

    //  Labels
    unsigned int magicNum2 = readI(&labF);
    unsigned int numLabels = readI(&labF);


    nPat = numImages;        // patterns=(60,000)
    nIn  = rows * cols;      // input (28*28 = 784)
    nOut = 10;               // output(1->9)

    cout << "--> Loading MNIST Data..." << endl;
    cout << "    Images: " << nPat << ", Size: " << rows << "x" << cols << endl;

    Create();

    unsigned char tempPixel;// one pixel
    for(int i = 0; i < nPat; i++)
    {
        for(int j = 0; j < nIn; j++)
        {
            imF.read((char*)&tempPixel, sizeof(char));
            x[i][j] = (tempPixel - 127.5) / 127.5; //0=->-1 and 255=->1
        }
    }

    unsigned char tempLabel;
    for(int i = 0; i < nPat; i++) // y (One-Hot Encoding)
    {
        labF.read((char*)&tempLabel, sizeof(char)); // for example number 5

        for(int k = 0; k < nOut; k++) y[i][k] = -1; //all output equal -1

        if(tempLabel < 10) y[i][tempLabel] = 1;// enrgize number 5 only
    }

    imF.close();
    labF.close();
    cout << "--> MNIST Loaded Successfully!" << endl;
}
