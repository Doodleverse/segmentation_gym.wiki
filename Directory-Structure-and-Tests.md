After Zoo downloads, we recommend you make a directory structure that mirrors below, *entirely separate from* the src directory contains the Zoo source code. 

Trust us, put it somewhere that is *entirely separate from* the src directory contains the Zoo source code. 


A config folder will store `*.json` config files, which determine how the dataset is made and the model is trained. The data folder stores data used to make a zoo-compatible dataset (i.e., images & labels), and also serves as a useful directory for storing model ready data (which is *.npz) and images that are used by a trained model for prediction. The weights folder holds *.h5 files _ the weights and biases for your trained tensorflow model.


```{sh}
/Users/Someone/my_segmentation_zoo_datasets
                    │   ├── config
                    │   |    └── *.json
                    │   ├── data
                    |   |   ├── fromDoodler
                    |   |   |     ├──images
                    │   |   |     └──labels
                    |   |   ├──npzForModel
                    │   |   └──toPredict
                    │   ├── modelOut
                    │   └── weights
                    │       └── *.h5

```

A full dataset is available from [here](https://github.com/dbuscombe-usgs/segmentation_zoo/releases/download/v0.0.4-testdata/my_segmentation_zoo_datasets.zip) that is organized in the above way. We strongly suggest downloading and testing Zoo with this dataset before attempting to use Zoo with your own data.

We strongly recommend that you Download this dataset, unzip it, and test Zoo with it. Once you have confirmed that Zoo works with this test data, you can then go on to test zoo with your own data with the confidence that Zoo works on your machine. This sample data is also useful as a template for your own data, which must be organized in the same way as the test data.