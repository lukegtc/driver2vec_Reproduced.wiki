# A Reproduction of Driver2Vec
By: Daan Witte (INSERT STUDENT NUMBER), Wieger Helsdingen (4547101), Luke Chin A Foeng (4609972)
## Introduction
Driver2vec was originally posed as a more non-intrusive way of collecting driver data and using it to identify drivers through the use of a temporal convolutional network and LightGBM. Using the original paper and code of the Driver2Vec model, our group embarked on a journey to reproduce and simplify this engaging model. Aspects like, figuring out how data was loaded, processed and used throughout the model, were challenging at first. But in the end, led to us having to understand the model on a detailed level before being able to implement it. Issues were encountered in for example the required shape of the data, how this data was used throughout the model and what the output of the TCN model should be. This led to the group rewriting a big chunk of the code, in order to simplify the process. This blog documents all the things that went right (and wrong) in our quest to reproduce the paper [Driver2vec: Driver Identification from Automotive Data](https://arxiv.org/abs/2102.05234).

## Data Processing
This module focused on cleaning and formatting the data in such a manner so as to make it interpretable by the rest of the model. Originally, the data used within the paper was composed of roughly 15 minute intervals at a sampling frequency of 100Hz. When this was compared to the provided dataset of 5 drivers and a 10 second interval per channel per driver, this left us with the the option to shrink the sampling interval. In the paper [Driver2vec: Driver Identification from Automotive Data](https://arxiv.org/abs/2102.05234), the training dataset made use of 10 second samples of the dataset. \
Data processing in our case was simply a matter of formatting the data from the csv files provided into a large dictionary, where the data was segmented into terrain, which in turn was segmented into each driver's overall set of channels. The formats of he data tensors for training, testing and evaluating are shown in the model diagram below. The training-,test- and evaluating tensor then each have 5 different segments: Original data, positive data, negative data, ground truth and some bundled additional info. The original data is compared to the positive and negative data to obtain the triplet loss, used for the backpropagation. \
The input for the LGBM model is 80% of the data was used for training and 10% each for testing and evaluating. This corresponds to 8 seconds of training data for every driver, which totals 800 samples with the sampling frequency of 100Hz. This training set of 800 data points is then divided in intervals of length 100 with an interval gap of 0.2 seconds (being 20 data points). This distribution of training samples over the training set, shown in the following diagram, allows for 36 different training samples in a total training set of length 800.

<img src="https://github.com/lukegtc/driver2vec_Reproduced/blob/master/wiki_images/Datadistribution.png" alt="drawing" width="600"/>

## TCN Model
We worked quite some time on figuring out the TCN Model. In the beginning, a couple of shape issues were encountered. In the original code, a comment is written at the start of the TCN forward function, which mentions that the input shape is supposed to be N, C, L format. Where N is the number of samples (being 1), C the number of channels (being 62) and L the channel length (being 100). The number of channels has increased to 62 here because initially the data is processed through the wavelet.py function. This basically copies the original data, passes it through a Haar wavelet and stacks it vertically below the original data. This increases the size from (5,100,31) to (5,100,62). It took a while before this was realized as Figure 1 in the paper makes it seem as the Haar wavelet and TCN are completely separate. But like mentioned in the Introduction of this blogpost, this is not really true in the code so a new pseudocode structure is proposed where all the data goes through a Haar wavelet block (where it is copied and only the copy is filtered).

This comment on the required TCN input shape of NCL, seemed to be wrong. As in the following if statement, the supposedly NCL shaped data was split in dim=2 over the predefined channel size of 31. According to the code we should split the L dimension (=100) over 31, though we should be splitting it in the C dimension as this would create 2 tensors of size (5,100,31). So it was found that the initial input shape was supposed to be NLC and this was included in our own implementation.

The first split of the data is then permuted back to N, C, L shape and processed through the TCN model. The second split (which is split one more time in the L dimension) is first processed through a Linear FC layer after which it is also permuted to N, C, L shape. A function was written by us to concatenate the TCN tensor and two FC tensors together, this was done as the original concatenation loop also gave some issues. This concatenation creates the embedding of size (62,100) required for further evaluation (using Triplet Loss) and prediction (using LightGBM). 

## New Model Structure
After reshaping many tensors, creating our own Data Processing functions and rewriting parts of the model leading up to the optimizer, we felt that it was useful to create a new more elaborate flow diagram of the entire model. The group believed that it would provide additional clarity to what is described in Figure 1 of the paper, also including tensor sizes for each part of the Driver2Vec model. In our eyes, the model in the Driver2Vec code is structured as shown below. We hope that this can contribute to model understanding in future reproducibility studies.

<img src="https://github.com/lukegtc/driver2vec_Reproduced/blob/master/wiki_images/TCNModeldiagram.png" alt="drawing" width="1000"/>


## Optimizer Class 
The optimizer class is left unchanged overall, because this was one of the classes that was quite clear to us. The Adam optimizer is used with weight decay. The authors of the paper have defined the learning rate scheduler in the class, but this isn't used. Due to insufficient time unfortunately we haven't analyses. 1 optimizer epoch is defined to be the training of 1 batch of 36 optimizer steps, each resulting in a loss. These 36 losses are then averaged and used for further analysis. Optimizing with 50 epochs resulted in a test loss of 0.8166, averaged over an entire batch.

## Evaluator Class
The evaluator.py file was simplified quite a bit in this reproducibility study. It included many different methods to compute different accuracies of the model. Many of these functions were removed as we felt they might not be vital to the model itself, but are just different ways of analyzing performance. The loss_triplet_wrapper function was rewritten to a new triplet_loss function which made more sense to us. For the new triplet loss function, the negative datasets were now being looped inside the triplet_loss to compute this loss sequentially for all driver combinations. Results on actual values found for the loss over iterations will be discussed in the Outcome section. Finally, the evaluator class / function at the end of this file was simplified as well, as some parts seemed to be unnecessary in our case. The new altered python file was renamed to scorer.py, should a reader be interested in analyzing our work on the evaluator.

One sidenote, the group also tried reproducing the p-way accuracy functions for our model. We felt this could give us a better visualization of how accurate our optimization process was. Unfortunately, there were quite some issues in understanding the driver mask and other shapes required to compute this p-way accuracy matrix. In the end, the group didn't have enough time to fix this part of the evaluator but we feel like this would be a great addition to visualizing our results.

## LightGBM and Predictor Class
The LightGBM, which is inside the predict module, was kept the same overall as we needed to see whether our reproduction would properly run. However, because we recreated the data processing module almost entirely, the formatting differed somewhat compared to the original model. This led us to changing the data processing within this module too, such that the input for the LGBM was correctly shaped. Unfortunately, the paper didn't describe this lgbm class in detail, which made reproduction difficult. The dictionary is used as input for the Predictor class, from which the training-, testing- and evaluating tensors need to be extracted. Then the model is run and the predicted outputs of all samples is concatenated such that it can be used as input for the LGBM. This input consists of two parts: The trained data, shaped (180,62), and the ground truth labels, shaped (180,1). 





## Main File

## Outcome
Overall, we managed to output several values that seemed to indicate an error in our methods.

<img src="https://github.com/lukegtc/driver2vec_Reproduced/blob/master/wiki_images/Figure_1.png" alt="drawing" width="1000"/>


## Issues
We initially attempted to decipher the code provided, but this took way way longer than expected. This can ultimately be attributed to 1) our naivety, 2) our coding experience, 3) the lack of documentation, 4) discrepancies between what was mentioned in the paper and what was seen in the code. Sometimes, even the documentation in the code seemed to conflict with what was mentioned in the paper.

When we started working on reproducing the code, our initial approach was to work through the code provided and see what would be useful to know during the reproduction process. With [this](https://github.com/JingboYang/driver2vec) code, that proved to be easier said than done. We tried as best we could to whittle the script down to the essentials, but this took way longer than expected, namely due to the limited documentation (we were struggling to determine what was important to the final model).

The lack of documentation turned out to be a very significant contributor to the coding delay as the data was formatted somewhat differently in our case. This led us to go through the entire code and adjust where necessary. In order to do this, it's important to have sufficient documentation from the paper, but unfortunately this was often not the case.

While working on this, it was also found that there were issues with the shape of the dataset. Namely, the tutorial terrain set had some issues as the shape was found to be 5 x 31 x 231 as opposed to the expected 5 x 31 x 1000. This was even though the "tutorial" csv file did have the right dimensions. Several methods were attempted to fix this issue, including interpreting this csv file as an excel spread sheet, but this seemed to have no effect on the interpreting the "invisible" component of the dataset. This led us to simply continue with the "highway", "urban", and "suburban" terrain sets.

We are happy to have found actual results in the end, being able to show a decreasing loss over time, but also realize that we can still improve quite a bit.


## Future Improvements
Due to the issues that arose during the reproduction process of this code, several improvements to some methods used during this project could be made use of.
#### Data Processing
The Data Processing Class was roughly implemented and there could have been a more efficient way of organizing and processing the data. For example, since the function used to generate the Haar wavelets was extensively used throughout the code, it would have made more sense to incorporate it within the data processing file and to make use of it within the Data Processing and appending it to the data dictionary as the training, eval, and test samples were implemented.
#### Code Structure
The current code structure is extremely simple, and there are still signs of hard-coded script everywhere. This would be an issue for future reproductions were they to be dependent on our script. This issue can easily be alleviated by going through the script further and creating functions and/or classes for the hard-coded script, so as to containerize it a bit more. This would help streamline future reproductions.\
Documentation can also be further implemented as this is key to any successful reproduction.
#### Logistics
Over the course of the reproduction, several conflicts arose dealing with version control of the assignment. This was only a problem early on as some members were unfamiliar with github and its processes. This issue was resolved fairly quickly. The tasks can also be distributed a bit more logically, as the initial planned distribution seemed fairly simplified as we did not anticipate the slight lack of documentation.
#### Parameter Grouping
The parameters included in the main file were hard-coded, and should be placed in an organized dataframe such as a dictionary of sorts. This would shrink the code down. This dictionary could be placed in the constants file as these values would not be changed during the training, evaluation or testing phases.
#### Additional Evaluation Functions
In the end, we had not enough time to evaluate the accuracy of our optimizer as well as possible. We are currently getting logical loss values, but functions like the p-way confusion matrix should definitely be fixed in future reproduction. It should be figured out how this confusion matrix is exactly calculated, what the driver mask should like and how the shapes are processed in general.

## Conclusion
Overall, this was a great exercise in what to look for when reproducing a paper, as well as how to organize our efforts in reproducing such a paper. Taking a long time deciphering all the different files, classes and functions present in the original code, we were able to find out what was relevant to our reproduction and what wasn't. Furthermore, because there were challenges along in the way in shapes of datasets and other tensor shapes throughout the model, we not only simplified the code but also rewrote a lot of functions. Things like the main python file, the data processing, the triplet loss function and parts of the TCN / Haar wavelet were rewriting to suit our new process. A new model structure was proposed, including the shape of the training, evaluation and test set throughout the model, which we hope would aid future reproducibility studies in their understanding of the problem at hand.

After much rewriting, simplifying and tweaking the code, we were finally able to get some results out of the model. Being able to plot the loss function throughout the optimization steps and showing that it was actually decreasing, gave us some indication that the model might be behaving as it should. Unfortunately, we were unable to properly validate these results due to time constraints but would definitely see it as a great addition for any future work. Fixing functions like the p-way confidence matrix to our outcome would allow us to better tweak the optimizer for the best performance on this small dataset. Although improvements can still be made, we are very happy to have been able to get the optimizer running and to be able to show an actual outcome of the model. Group 67 definitely learned a lot!
