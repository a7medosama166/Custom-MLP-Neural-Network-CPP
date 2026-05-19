#include <ctime>
#include "trainer.h"

// Constructor: Initialize trainer
trainer::trainer(net* theNet, trainSet* myts) : ts(myts), Net(theNet)
{
    pnIn  = &(ts->nIn);
    pnOut = &(ts->nOut);
    pnPat = &(ts->nPat);

    mda = matD(*pnOut); // Memory for error derivatives (de/do)

    px = (ts->x); // Pointer to input images
    py = (ts->y); // Pointer to target labels

    Net->Ls[0]->pInF = px[0]; // Set initial input pointer to the first row of data

    Net->Ls[Net->nL-1]->pInB = mda; // Connect error signal to the last layer

    pa = Net->Ls[Net->nL-1]->mOutF; // Pointer to the final network output

    pIndx = new int[*pnPat]; // Array for shuffling indices

    total_cycles=0;
    timeInSeconds=0;
}
///////////////////////////////////////////////////////////////////////////

trainer::~trainer()// Destructor
{
    if (pIndx != nullptr) {
        delete[] pIndx;
        pIndx = nullptr;
    }
}
/////////////////////////////////////////////////////////////////////////

void trainer::shuffling()//Randomize the order of training patterns
{
     for (int x = 0; x < *pnPat; x++)
        {
            int r = x + rand() % (*pnPat - x);
            int temp = pIndx[x];
            pIndx[x] = pIndx[r];
            pIndx[r] = temp;
        }
}
////////////////////////////////////////////////////////////////////////

void trainer::update(int k)// Update: Calculate output error and determine if prediction is correct
{
    int j;
    double diff = 0;

    for (j = 0; j < *pnOut; j++)
    {
        diff = (py[k][j] - pa[j]); // Error calculation
        mda[j] = diff;
        Loss += abs(diff); // Cumulative loss
    }
    int max_neuron_index = 0;
    double max_value = pa[0];


    for(j = 1; j < *pnOut; j++) // Find the neuron with the highest activation (prediction)
    {
        if(pa[j] > max_value)
        {
            max_value = pa[j];
            max_neuron_index = j;
        }
    }

    if(py[k][max_neuron_index] <= 0)// Check if the prediction matches the ground truth
    {
        errorCount++;
    }
}
////////////////////////////////////////////////////////////////

void  trainer:: NFF ()//  Execute FF for all layers in sequence
{   int i;
    for (i=0; i<Net->nL; i++ ) (*Net)[i]->FF();
}
////////////////////////////////////////////////////////////////

void  trainer:: NBP ()//Execute BP for all layers in reverse order
{   int i;
    for (i=Net->nL-1; i>=0; i-- )  (*Net)[i]->BP();
}
////////////////////////////////////////////////////////////////

int trainer::train(int cycles, trainSet* testTs, int targetError)// Main Training Loop
{
    int i, k, current_batch_count;
    clock_t startTime = clock();

    Net->Ls[Net->nL-1]->pInB = mda;

    for(k=0; k<*pnPat; k++) {
        pIndx[k] = k; // Initialize index array
    }

    for (i=0; i<cycles; i++)
    {
        total_cycles++;
        errorCount = 0;
        Loss = 0;
        MaxError = 0;

        Net->clear_dw_and_db_for_all_layer();
        current_batch_count = 0;

        shuffling(); // Randomize data order for this epoch

        for ( k=0; k<(*pnPat); k++)
        {
            int random_Inexd = pIndx[k];

            if (use_applyRandom_images)//apply random shiffting data
                {
                applyRandom_images(px[random_Inexd], augmentedBuffer);
                Net->Ls[0]->pInF = augmentedBuffer;

            } else {
                // Use original clean image
                Net->Ls[0]->pInF = px[random_Inexd];
            }

            NFF(); // Forward pass
            update(random_Inexd); // Error calculation
            NBP(); // Backward pass

            current_batch_count++;

            // Perform weight update when batch is full
            if((current_batch_count==batchSize)||(k==(*pnPat)-1))
            {
                Net->BatchUpdate();
                current_batch_count=0;
            }
        }

        Loss /= (*pnPat);
        if (i%2==0) cout<<"i="<<i<<"  errorCount= "<<errorCount<<"     loss = "<<Loss<<endl;

       /*  if (i >= 0 && i % 5 == 0)// if need to catch target errors during trainning
        {

            double currentAccuracy = test(testTs);

            if (currentAccuracy <= targetError)
            {
                cout << "\n>>> TARGET REACHED! Stopping early to prevent overfitting. <<<"<< currentAccuracy << endl;
                mode = Done;
                break;
            }
        }*/


        if (errorCount == 0)
        {
            mode = Done;
            break;
        }
        else
        {
             mode = Cont;
        }
    }

    clock_t endTime = clock();
    timeInSeconds+= (double)(endTime - startTime) / CLOCKS_PER_SEC;

    return total_cycles ;
}
///////////////////////////////////////////////////////////////////////////

 void trainer::save_time_and_cycles_in_file(string filename)// Save training duration and cycle count to file
{
    ofstream file(filename);
    if (!file.is_open()) {
        cout << "Error: Could not open stats file to save!" << endl;
        return;
    }

    file << timeInSeconds << " " << total_cycles << endl;

    file.close();
     cout << "--> Stats (Time & Cycles) Saved." << endl;
}

//////////////////////////////////////////////////////////////////////////

void trainer::load_time_and_cycles_from_file(string filename)// Load training duration and cycle count from file
{
    ifstream file(filename);
    if (!file.is_open()) {
        cout << "Warning: Stats file not found. Starting timer from 0." << endl;
        return;
    }
    file >> timeInSeconds >> total_cycles;

    file.close();
    cout << "--> Previous Stats Loaded: " << total_cycles << " cycles, " << timeInSeconds << " sec." << endl;
}
///////////////////////////////////////////////////////////////////////////

void trainer::printTs_out()// Debug: Print input, targets, and predictions for the entire set
{
    int i, j;
    cout << "Ts=" << endl;

    for(i=0; i<*pnPat; i++)
    {
        Net->Ls[0]->pInF = px[i];
        NFF();

        for(j=0; j<*pnIn; j++)
            cout << setw(3) << px[i][j] << " ";

        cout << "=";

        for(j=0; j<*pnOut; j++)
            cout << setw(3) << py[i][j] << "  ";

        for(j=0; j<*pnOut; j++)
            cout << fixed << setprecision(3) << setw(6) << pa[j] << " ";

        cout << "E=";
        for(j=0; j<*pnOut; j++)
            cout << fixed << setprecision(3) << setw(6) << abs(pa[j] - py[i][j]);

        cout << endl;
    }
}
///////////////////////////////////////////////////////////////////////////////////////

void trainer::printTs_out_by_pattern(int k)// Debug: Print network prediction for a specific pattern index
{
    int i, j;
    cout << "Ts=" << endl;
        Net->Ls[0]->pInF = px[k];
        NFF();

        for(j=0; j<*pnIn; j++)
            cout << setw(3) << px[k][j] << " ";

        cout << "=";

        for(j=0; j<*pnOut; j++)
            cout << setw(3) << py[k][j] << "  ";

        for(j=0; j<*pnOut; j++)
            cout << fixed << setprecision(3) << setw(6) << pa[j] << " ";

        cout << "E=";
        for(j=0; j<*pnOut; j++)
            cout << fixed << setprecision(3) << setw(6) << abs(pa[j] - py[k][j]);

        cout << endl;
}

///////////////////////////////////////////////////////////////////////////////////////

double trainer::test(trainSet* testSet) //to return only number of error patterns test
{
    int testErrors = 0;
    int k, j;

    cout << "\n--> Starting Evaluation on Test Set (" << testSet->nPat << " images)..." << endl;

    for (k = 0; k < testSet->nPat; k++) {
        Net->Ls[0]->pInF = testSet->x[k];
        NFF();

        int predictedDigit = 0;
        double maxOutput = pa[0];
        for (j = 1; j < *pnOut; j++) {
            if (pa[j] > maxOutput) {
                maxOutput = pa[j];
                predictedDigit = j;
            }
        }

        if (testSet->y[k][predictedDigit] <= 0) {
            testErrors++;
        }
    }

    return testErrors;
}

//////////////////////////////////////////////////////////////////////////

double trainer::test_2(trainSet* testSet)//to return  number of error patterns test and print
 {
    int testErrors = 0;
    int k, j;

    cout << "\n--> Starting Evaluation on Test Set (" << testSet->nPat << " images)..." << endl;

    for (k = 0; k < testSet->nPat; k++) {
        Net->Ls[0]->pInF = testSet->x[k];
        NFF();

        int predictedDigit = 0;
        double maxOutput = pa[0];
        for (j = 1; j < *pnOut; j++) {
            if (pa[j] > maxOutput) {
                maxOutput = pa[j];
                predictedDigit = j;
            }
        }

        if (testSet->y[k][predictedDigit] <= 0) {
            testErrors++;
        }
    }

    double accuracy = (1.0 - (double)testErrors / testSet->nPat) * 100.0;

    cout << "--------------------------------------------------" << endl;
    cout << "--> Final Test Results:" << endl;
    cout << "--> Total Errors: " << testErrors << " / " << testSet->nPat << endl;
    cout << "--> Accuracy:      " << accuracy << " %" << endl;
    cout << "--------------------------------------------------" << endl;

    return testErrors;
}

//////////////////////////////////////////////////////////////////////////
// Augmentation: Apply random rotation and shift to input image
void trainer::applyRandom_images(double* original, double* augmented) {
    int shiftX = (rand() % 3) - 1; // Random shift -1, 0, 1
    int shiftY = (rand() % 3) - 1;

    double angle = ((rand() % 11) - 5) * (3.14159 / 180.0); // Random angle -5 to 5 deg
    double cosA = cos(angle);
    double sinA = sin(angle);

    for(int i=0; i<784; i++) augmented[i] = -0.5; // Initialize buffer

    int centerX = 14;
    int centerY = 14;

    for(int y=0; y<28; y++) {
        for(int x=0; x<28; x++) {

            // 1. Center the pixel (Move origin to 14,14)
            int relX = x - centerX;
            int relY = y - centerY;

            // 2. Apply rotation math (Nearest Neighbor)
            int rotX = (int)(relX * cosA - relY * sinA);
            int rotY = (int)(relX * sinA + relY * cosA);

            // 3. Move back to image grid + apply random shift
            int newX = rotX + centerX + shiftX;
            int newY = rotY + centerY + shiftY;

            // 4. Keep pixels within 28x28 boundary
            if(newX >= 0 && newX < 28 && newY >= 0 && newY < 28) {
                augmented[newY * 28 + newX] = original[y * 28 + x];
            }
        }
    }
}
