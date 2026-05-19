#include "net.h"

net::net(int mynL,trainSet* myts): nL(mynL), pts(myts)
{   Ls= new layer*[nL]; // Array to hold layer pointers
    nForLayers= new int[nL]; // Array for neuron counts per layer
    pnIn= &(pts->nIn);               // Pointer to dataset input size
    nForLayers[nL-1]=pts->nOut;     // Final layer size matches dataset outputs
    pnPatterns=&(pts->nPat);        // Pointer to dataset pattern count
}
/////////////////////////////////////////////////////////

net::net()// Default Constructor
{
    Ls = NULL;
}
/////////////////////////////////////////////////////////

void net::Init(int mynL, trainSet* myts)// Initialize: Setup network if default constructor was used
{
    nL = mynL;
    pts = myts;
    Ls = new layer*[nL];
    nForLayers = new int[nL];
    pnIn = &(pts->nIn);
    nForLayers[nL-1] = pts->nOut;
    pnPatterns = &(pts->nPat);
}
////////////////////////////////////////////////////////////////////

void net::Creat()//Instantiate layer objects and link them together
{   Ls[0]= new layer(*pnIn,nForLayers[0],alfa,pnPatterns);
    for (int i=1; i<nL; i++)
    {   Ls[i]= new layer(nForLayers[i-1],nForLayers[i],alfa,pnPatterns);
        Ls[i-1]->makeBefore(Ls[i]); // Link layers for Forward/Backward pass
    }
}
//////////////////////////////////////////////////////////////
// Access specific layers by index
layer* net::operator [] (int i) // to return a pointer to layer.
{   return Ls[i];
}

///////////////////////////////////////////////////////////////

void net::BatchUpdate()// Update all network weights after a training batch
{
    for(int i=0; i<nL; i++) Ls[i]->updateWeights();
}

///////////////////////////////////////////////////////////////

void net::clear_dw_and_db_for_all_layer()// Reset gradients for all layers
{
    for(int i=0; i<nL; i++) Ls[i]->clear_dw_and_db();
}
//////////////////////////////////////////////////////////////

// Save weights of all layers to a single file
void net::updata_wights_in_file(string file_name)
{
    ofstream file(file_name);
    if (!file.is_open()) return;

    for(int i=0;i<nL;i++)
    {
        Ls[i]->save_whight(file);
    }
    file.close();
    cout << "--> Weights Saved Successfully to " << file_name << endl;
}

// Load weights into all layers from a file
void net::load_wights_from_file(string file_name)
{
    ifstream file(file_name);
    if (!file.is_open()) return;

    for(int i=0;i<nL;i++)
    {
        Ls[i]->load_weights(file);
    }
    file.close();
    cout << "--> Weights load Successfully to " << file_name << endl;
}
///////////////////////////////////////////////////////////////

// Save current momentum states for all layers
void net::Save_Momentum_in_file(string filename)
{
    ofstream file(filename);
    if (!file.is_open()) return;

    for (int i = 0; i < nL; i++) {
        Ls[i]->save_momentum(file);
    }
    file.close();
    cout << "--> Momentum Saved to " << filename << endl;
}

// Load previous momentum states for all layers
void net::Load_Momentum_from_file(string filename)
{
    ifstream file(filename);
    if (!file.is_open()) {
        cout << "Warning: Momentum file not found. Starting with 0 momentum." << endl;
        return;
    }

    for (int i = 0; i < nL; i++) {
        Ls[i]->load_momentum(file);
    }
    file.close();
    cout << "--> Momentum Loaded from " << filename << endl;
}
//////////////////////////////////////////////////////////////

void net::print()// Print  network  and weight values
{   int i;

    cout<<endl<< "====Network Information start======"<<endl;
    cout<<"number of layers= "<<nL<< endl;
    cout<<"number of inputs"<< *pnIn<<endl;
    for (i=0; i<nL; i++) cout<<"number of neurons in layer "<<i<<"= " <<nForLayers[i]<<endl;
    for (i=0; i<nL; i++)
    {   cout <<"layer number "<<i<<endl;
        Ls[i]->print();
    }
    cout<< "====Network Information end======"<<endl;
}
/////////////////////////////////////////////////////////////////////


void net::applyDecay_for_all_layer(double lambda)// Apply weight decay
 {
    for (int i = 0; i < nL; i++) {
        Ls[i]->applyDecay(lambda);
    }
 }
