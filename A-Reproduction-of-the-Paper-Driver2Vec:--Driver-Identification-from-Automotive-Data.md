# A Reproduction of Driver2Vec
By: Daan Witte (INSERT STUDENT NUMBER), Wieger Helsdingen (INSERT STUDENT NUMBER), Luke Chin A Foeng (4609972)
## Introduction
Driver2vec was originally posed as a more non-intrusive way of collecting driver data and using it to identify drivers through the use of a temporal convolutional network and LightGBM. This blog documents all the things that went right (and wrong) in our quest to reproduce the paper [Driver2vec: Driver Identification from Automotive Data](https://arxiv.org/abs/2102.05234). The original model detailed in the paper made it appear as though the test set would either be split in two, one to a Haar wavelet transform, and another to the TCN model. We later found that this was not the case. Instead, the model ended up looking like what is shown below.

<img src="https://github.com/lukegtc/driver2vec_Reproduced/blob/master/wiki_images/TCNModel.drawio.png" alt="drawing" width="800"/>

The model starts with the total dataset and subsequently splits it into the three sets. The training set is then split into 1 second chunks that are shifted by 0.2 seconds, so that the previous and current chunks share some data, while the current and future share a segment as well.

## Data Processing
This module focused on cleaning and formatting the data in such a manner so as to make it interpretable by the rest of the model. Originally, the data used within the paper was composed of roughly 15 minute intervals at a sampling frequency of 100Hz. When this was compared to the provided dataset of 5 drivers and a 10 second interval per channel per driver, this left us with the the option to shrink the sampling interval. In the paper [Driver2vec: Driver Identification from Automotive Data](https://arxiv.org/abs/2102.05234), the training dataset made use of 10 second samples of the dataset. \\
Data processing in our case was simply a matter of formatting the data from the csv files provided into a large dictionary, where the data was segmented into terrain, which in turn was segmented into each driver's overall set of channels. 
## LightGBM Model
The LightGBM overall was kept the same as we needed to see whether our reproduction would properly run. 
## TCN Model
## Main File
## Evaluator Class
## Optimizer Class 
## Predictor Class
## Outcome
Overall, we managed to output several values that seemed to indicate an error in our methods.
## Issues
We initially attempted to decipher the code provided, but this took way way longer than expected. This can ultimately be attributed to 1) our naivety, 2) the lack of documentation, 3) discrepancies between what was mentioned in the paper and what was seen in the code. Sometimes, even the documentation in the code seemed to conflict with what was mentioned in the paper. \
When we started the working on reproducing the code, our initial approach was to work through the code provided and see what could be useful to know during the reproduction process. With [this](https://github.com/JingboYang/driver2vec) code, that proved to be easier said than done. We tried as best we could to whittle the script down to the essentials, but this took way longer than expected, namely due to the limited documentation (we were struggling to determine what was important to the final model). 

## Future Improvements
## Conclusion
Overall, this was a great exercise in what to look for when reproducing a paper
[comment]: <> (@article{yang2021driver2vec,
  title={Driver2vec: Driver identification from automotive data},
  author={Yang, Jingbo and Zhao, Ruge and Zhu, Meixian and Hallac, David and Sodnik, Jaka and Leskovec, Jure},
  journal={arXiv preprint arXiv:2102.05234},
  year={2021}
})