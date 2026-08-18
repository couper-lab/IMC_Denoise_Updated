![GitHub repo size](https://img.shields.io/github/repo-size/couper-lab/IMC_Denoise_Updated)
![Python version](https://img.shields.io/badge/python-3.10--3.11-blue)
![TensorFlow version](https://img.shields.io/badge/TensorFlow-2.15.1-orange)
![Suggestions](https://img.shields.io/badge/suggestions-welcome-green)

# IMC-Denoise: a content aware denoising pipeline to enhance Imaging Mass Cytometry

> **Maintained compatibility fork.** This repository derives from
> [PENGLU-WashU/IMC_Denoise](https://github.com/PENGLU-WashU/IMC_Denoise) and
> preserves its DIMR and DeepSNiF scientific algorithms. This fork targets
> Python 3.10, TensorFlow 2.15.1, and `tensorflow.keras` so that it can be used
> in a reproducible SpatialBiologyToolkit TensorFlow imaging runtime. See
> [MIGRATION.md](MIGRATION.md) for the precise differences, compatibility
> boundaries, and validation status.

<img src="images/github.png" alt="Logo" width="600" align = "right">

Imaging Mass Cytometry (IMC) is an emerging multiplexed imaging technology for analyzing complex microenvironments that has the ability to detect the spatial distribution of at least 40 cell markers. However, this new modality has unique image data processing requirements, particularly when applying this
technology to patient tissue specimens. In these cases, signal-to-noise ratio (SNR) for particular markers can be low despite optimization of staining conditions, and the presence of pixel intensity artifacts can deteriorate image quality and the performance of downstream analysis. Here we demonstrate a content aware
pipeline, IMC-Denoise, to restore IMC images. Specifically, we deploy **(i)** a **D**ifferential **I**ntensity **M**ap-based **R**estoration (**DIMR**) algorithm for removing hot pixels and **(ii, iii)** a self-supervised **Deep** learning algorithm for **S**hot **N**oise **i**mage **F**iltering (**DeepSNiF**). IMC-Denoise enables adaptive hot pixel removal without loss of resolution and delivers significant SNR improvement to a diverse set of IMC channels and datasets. Here we show how to implement IMC-Denoise and develop the software package **IMC_Denoise**. We hope this package could help the researchers in the field of mass cytometry imaging.

## Examples of denoising results from human bone marrow IMC dataset
<p align = "center"><b>Denoise lymphocyte antibody-stained images</b></p>
<img src="images/Demo_figure.png" alt="Logo" width="100%" align = "center">

<p align = "center"><b>Denoise other antibody-stained images</b></p>
<img src="images/Demo_figure2.png" alt="Logo" width="100%" align = "center">

## Contents

- [Relationship to upstream IMC_Denoise](#relationship-to-upstream-imc_denoise)
- [Directory structure of IMC_Denoise](#directory-structure-of-imc_denoise)
- [Customize environment for IMC_Denoise](#customize-environment-for-imc_denoise)
  - [Our IMC_Denoise environment](#our-imc_denoise-environment)
  - [Installation](#installation)
  - [Encountering NaN loss](#encountering-nan-loss)
  - [Docker](#docker)
- [Implement IMC_Denoise](#implement-imc_denoise)
  - [Directory structure of raw IMC images](#directory-structure-of-raw-imc-images)
  - [Steinbock / Multichannel tiff Alternative Directory Structure (new)](#steinbock-multichannel-tiff-alternative-directory-structure) 
  - [Download example data](#download-example-data)
  - [Network structure (new)](#network-structure-new)
  - [Commonly used hyper-parameters of the algorithm](commonly-used-hyper-parameters-of-the-algorithm)
  - [IMC_Denoise tutorials with Jupyter Notebook](#imc_denoise-tutorials-with-jupyter-notebook)
  - [Implement IMC_Denoise with scripts](#implement-imc_denoise-with-scripts)
- [Licence and redistribution](#licence-and-redistribution)
- [Contact](#contact)
- [References](#references)

## Relationship to upstream IMC_Denoise

The algorithms, network architecture, example data references, and scientific
citation originate from the upstream
[IMC_Denoise project](https://github.com/PENGLU-WashU/IMC_Denoise). The changes
in this fork are runtime and maintenance changes rather than a scientific
rewrite:

- Python 3.10-3.11 and TensorFlow 2.15.1 are the supported runtime generation.
- TensorFlow's bundled `tf.keras` API is used consistently; standalone Keras 3
  is deliberately not required.
- New DeepSNiF weight checkpoints use the unambiguous `.weights.h5` suffix.
- Legacy `.hdf5` and `.h5` weight-only checkpoints remain loadable.
- Modern package metadata, package-data handling, tests, and maintained
  dependency ranges are provided.

The upstream project has its own Keras 3 compatibility work. This fork follows
a different, intentional compatibility target because TensorFlow 2.15.1 is
also used by the planned shared SBT TensorFlow imaging environment.

## Directory structure of IMC_Denoise
```
IMC_Denoise
|---IMC_Denoise
|---|---IMC_Denoise_main
|---|---|---DIMR.py
|---|---|---DeepSNiF.py
|---|---|---DeepSNiF_model.py
|---|---|---loss_functions.py
|---|---DeepSNiF_utils
|---|---|---DeepSNiF_DataGenerator.py
|---|---|---DeepSNiF_TrainGenerator.py
|---|---Anscombe_transform
|---|---|---Anscombe_transform_functions.py
|---|---|---Anscombe_vectors.mat
|---Jupyter_Notebook_examples
|---|---IMC_Denoise_Train_and_Predict.ipynb
|---|---IMC_Denoise_Train.ipynb
|---|---IMC_Denoise_Predict.ipynb
|---scripts
|---|---Data_generation_DeepSNiF_script.py
|---|---Training_DeepSNiF_script.py
|---|---Generate_data_and_training_DeepSNiF_script.py
|---|---Predict_DIMR_script.py
|---|---Predict_IMC_Denoise_script.py
```
- **IMC_Denoise** implements DIMR and DeepSNiF algorithms to remove hot pixels and filter shot noise in IMC images, respectively.
- **Jupyter Notebooks** and **scripts** include several examples to implement IMC_Denoise algorithms.

## Customize environment for IMC_Denoise
### Our IMC_Denoise environment
- Linux 64-bit (the primary HPC target)
- Python 3.10 (Python 3.11 is also supported by the package metadata)
- TensorFlow 2.15.1 with `tensorflow.keras`
- NumPy 1.x, SciPy 1.10-1.11, and scikit-learn 1.2-1.4
- NVIDIA GPU support through the TensorFlow `and-cuda` extra

### Installation

Create a clean Python 3.10 environment. Conda is shown here only as a
convenient way to obtain Python; the package itself is installed with pip.

```
$ conda create -n imc-denoise-py310 python=3.10 pip
$ conda activate imc-denoise-py310
$ python -m pip install --upgrade pip
```

Clone this maintained fork and install it in editable mode. The `examples`
extra adds pandas, Matplotlib, and JupyterLab without making them mandatory
dependencies of the core library.

```
$ git clone https://github.com/couper-lab/IMC_Denoise_Updated.git
$ cd IMC_Denoise_Updated
$ python -m pip install -e ".[examples]"
```

On a supported Linux NVIDIA system, install TensorFlow's CUDA dependency extra
before installing the fork:

```
$ python -m pip install "tensorflow[and-cuda]==2.15.1"
$ python -m pip install -e ".[examples]"
```

Verify the installation independently of a full denoising run:

```
$ python -c "import tensorflow as tf; import IMC_Denoise; print(IMC_Denoise.__version__); print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
$ python -m pytest
```

Native Windows GPU execution is not supported by TensorFlow 2.15. Use Linux or
WSL2 for GPU execution. CPU-only imports and tests can still be run on Windows.

### Encountering NaN loss

Installing older CUDA or cuDNN packages into this environment is not the
recommended remedy. First confirm that TensorFlow sees the GPU, then check the
input normalization, learning rate, loss choice, and data for non-finite
values. Record the TensorFlow version and GPU diagnostic output when reporting
an issue.

### Docker

The included Dockerfile is a Python 3.10/TensorFlow 2.15.1 development and
notebook image. It currently copies this repository into the image; it is not
the future SBT production image, where changing SBT source will be mounted at
runtime.

```
$ docker build --platform linux/amd64 -t imc-denoise-updated:1.1.0 .
$ docker run --rm --gpus all -p 8888:8888 imc-denoise-updated:1.1.0
```
## Implement IMC_Denoise
### Directory structure of raw IMC images
In order to generate a training set for DeepSNiF, the directory structure of raw IMC images must be arranged as follows. Note that the Channel_img names should contain the specific isotope names. For example, "141Pr" in "141Pr-CD38_Pr141.tiff" and "144Nd" in "144Nd-CD14_Nd144.tiff". We define the isotope names as the channel names of the IMC images.
```
|---Raw_image_directory
|---|---Tissue1_sub_directory
|---|---|---Channel1_img.tiff
|---|---|---Channel2_img.tiff
             ...
|---|---|---Channel_n_img.tiff
|---|---Tissue2_sub_directory
|---|---|---Channel1_img.tiff
|---|---|---Channel2_img.tiff
             ...
|---|---|---Channel_n_img.tiff
             ...
|---|---Tissue_m_sub_directory
|---|---|---Channel1_img.tiff
|---|---|---Channel2_img.tiff
             ...
|---|---|---Channel_n_img.tiff
```

### Steinbock Multichannel tiff Alternative Directory Structure
IMC_Denoise can now also be run with multi-channel .tiffs, originally intended as a way of smoothly integrating the package with the Steinbock pipeline from the Bodenmiller group (https://github.com/BodenmillerGroup/steinbock).

**Multi-channel Directory Structure:**
```
|--- Raw_image_directory           
|---|---MCD1_ROI_1.tiff
|---|---MCD1_ROI_2.tiff
|---|---MCD2_ROI_1.tiff
...
...
|---|---MCDn_ROI_n.tiff
```
This is the structure naturally produced by Steinbock, with the /img directory produced by steinbock being the "Raw_image_directory".

### How to use:
- **The DeepSNiF_DataGenerator Class now has an additional attribute: run_type.** Set run_type = 'multi_channel_tiff' in the DeepSNiF_DataGenerator() call to allow ingestion of multi-channel tiffs.
- **The default behavior remains the same,** requiring the single-channel directory structure given above this section. This can be explicitly called with run_type = 'single_channel_tiff'.
- **Channel Names with the multi_channel_tiff option MUST BE CALLED AS AN INTEGER, which corresponds to the channel's numbered order in the images, and NOT by isotope name.** This is different than the procedure with single channel tiffs. This also means that the order of channels needs to be the same for images to be succesfully processed in one batch, although this should usually be the case for an experiment. 
- **There is an example jupyter notebook showing an example of how to use the steinbock integration / multi-channel option.** Notice in the notebook how the training directory can be set to be a different folder than the directory of the images that you process, or they can be the same. Both, though, need to have the directory structure shown above. 

#### IMC_Denoise_Steinbock.py
For user-friendly use of the Steinbock Jupyter script we now also provide a CLI version with some options to be directly called from the CLI. Note, that this script is provided for the Steinbock multichannel TIFF Version and currently does not support singlechannel.

| Option                  | Description                                                                                               | Optional |
|-------------------------|-----------------------------------------------------------------------------------------------------------|----------|
| `-t`, `--train`         | Path to the training directory                                                                            | No       |
| `-i`, `--input`         | Path to the input directory where raw multichannel tiffs are located                                      | No       |
| `-o`, `--output`        | Path to the directory where denoised images will be saved. If not specified, denoised images will overwrite the original images in the input directory. | Yes      |
| `-c`, `--channels`      | Comma-separated list of channels to denoise (e.g., '1,2,3'). If not provided, all channels will be used.  | Yes      |
| `-b`, `--batch_size`    | Batch size for training of DeepSNIF, default is 128                                                       | Yes      |
| `-e`, `--epochs`        | Number of Epochs for training, default is 100                                                             | Yes      |
| `-l`, `--learning_rate` | Initial learning rate, default is 1e-3                                                                    | Yes      |



### Download example data
- Please go to https://doi.org/10.5281/zenodo.6533905 and download **Raw_IMC_dataset_for_training_supp_table5.zip**. Then unzip this file as the folder **Raw_IMC_dataset_for_training_supp_table5**. This folder contains all the images for DeepSNiF training. 

- We also provide all the images of this human bone marrow IMC dataset, which are compressed in **Raw_IMC_dataset_all_supp_table5** and can also be downloaded from https://doi.org/10.5281/zenodo.6533905. 

- Previously generated training sets and trained weights can be accessed from https://doi.org/10.5281/zenodo.7101454. Please refer to our paper for more details.
### Network structure (new)
Now we have added one more hyper-parameter "network_size" (please refer to the hyper-parameter table and the code). 
- When setting the parameter as "normal", the original network structure using Resnet and UNet will be applied in training and prediction.
- When setting the parameter as "small", a much smaller network only using UNet will be applied, so that the total parameters decrease from 33,136,320 to 243,488, and the training time decreases by approximately 80%.
- The small network is fit for small datasets (all of our cases work well!). Nevertheless, the normal one can be applied if you have a much larger dataset or the performance of the small one is not ideal.
- We set "small" as the default setting for the parameter "network_size" for all the cases. However, all the trained weights in Zenodo applied "normal" network setting.
- You can even define your own network structure by changing the code in "IMC_Denoise/IMC_Denoise_main/DeepSNiF_model".
### Commonly used hyper-parameters of the algorithm
| Parameter          | Description                                                                                                                                                                                                                       | Default Value | Data type |
|--------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------|-----------|
| n_neighbours       | The number of adjacent pixels used to compare with center pixel in DIMR algorithm.                                                                                                                                                | 4             | int       |
| n_iter             | The iteration number of DIMR algorithm.                                                                                                                                                                                           | 3             | int       |
| slide_window_size  | The sliding window size in DIMR algorithm.                                                                                                                                                                                        | 3             | int       |
| ratio_thresh       | The threshold of the sparsity of the generated patch, which is range from 0 to 1.  If the percentage of zero-value pixel is larger than this threshold, the  corresponding patch will not be saved in the generated training set. | 0.8           | float     |
| train_epoches      | The training epoches in DeepSNiF.                                                                                                                                                                                                 | 200           | int       |
| train_batch_size   | The training batch size in DeepSNiF. Try smaller value if memory is not enough.                                                                                                                                                   | 128           | int       |
| lambda_HF          | The parameter for Hessian regularization. We recommend to set it as 3e-6.                                                                                                                                                         | 3e-6          | float     |
| train_initial_lr   | Initial training rate.                                                                                                                                                                                                             | 1e-3          | float     |
| truncated_max_rate | The max_val of the channel is 1.1*(truncated_max_rate*100)-th pixel values, which is used to mitigate the impact of extremely large pixel values. Normally set as  0.99999, 0.9999 or 0.999.                                      | 0.99999       | float     |
| val_set_percent    | The percentage of patches used as validation set, which ranges from 0 to 1.                                                                                                                                                                                  | 0.15          | float     |
| network_size    | Decide whether normal (33,136,320 parameters) or small (243,488 parameters) network to be used.                                                                                                                                                                                  | small          | str     |
### IMC_Denoise tutorials with Jupyter Notebook
- To start Jupyter Notebooks and run the examples.
```
$ conda activate imc-denoise-py310
$ jupyter notebook --notebook-dir=your_folder_of_notebook_examples
```
- Train and predict the DeepSNiF algorithm separately, in which the generated dataset and trained weights will be saved.
  - [DeepSNiF: generate data and training](https://github.com/couper-lab/IMC_Denoise_Updated/blob/main/Jupyter_Notebook_examples/IMC_Denoise_Train.ipynb)
  - [IMC_Denoise: remove hot pixels with DIMR and filter shot noise with the pre-trained model of DeepSNiF](https://github.com/couper-lab/IMC_Denoise_Updated/blob/main/Jupyter_Notebook_examples/IMC_Denoise_Predict.ipynb)
- Train and predict the DeepSNiF algorithm in the same notebook, in which the generated dataset and trained weights will not be saved.
  - [IMC_Denoise: remove hot pixels with DIMR and filter shot noise with the onsite training of DeepSNiF](https://github.com/couper-lab/IMC_Denoise_Updated/blob/main/Jupyter_Notebook_examples/IMC_Denoise_Train_and_Predict.ipynb)

The notebooks retain historical saved outputs from earlier runs. Their code
cells use the current checkpoint naming; displayed old `.hdf5` log output is
not regenerated during documentation maintenance.

### Implement IMC_Denoise with scripts
- Activate the IMC_Denoise environment.
```
$ conda activate imc-denoise-py310
```
- Here we take the images with marker CD38 as an example. For our dataset, CD38 is conjucted with 141Pr. In this case, the "channel_name" should be set as its corresponding isotope name "141Pr".
- Generating training set and train a DeepSNiF model.
  - Generate training set of a specific marker channel for DeepSNiF. The generated training data will be saved in a sub-directory "Generated_training_set" of the current folder other than setting a customized folder. For CD38, the saved name will be "training_set_141Pr.npz".
  ```
  python scripts/Data_generation_DeepSNiF_script.py --channel_name '141Pr' --Raw_directory 'Your_raw_img_directory' --Save_directory 'your_generated_training_set_directory'  --n_neighbours '4' --n_iter '3' --slide_window_size '3' --ratio_thresh '0.8'
  ```
  - Train a DeepSNiF network. The generated training set will be loaded from a default folder other than choosing a customized folder. The trained weights will be saved in a sub-directory "trained_weights" of the current folder other than setting a customized folder. Hyper-parameters can be adjusted. Note that when implementing prediction, input the same "trained_weights" name. If your GPU has smaller memory so that it cannot afford a large "train_batch_size" such as 128 or 256, please use a smaller one, e.g. 64, 32.
  ```
  python scripts/Training_DeepSNiF_script.py --train_set_name 'training_set_141Pr.npz' --train_data_directory 'directory_of_your_training_set' --weights_name 'weights_141Pr-CD38.weights.h5' --train_epoches '200' --train_batch_size '128' --val_set_percent '0.15' --lambda_HF '3e-6' --train_initial_lr '1e-3' --truncated_max_rate '0.99999' --network_size 'small'
  ```
  - Generate training set for a specific marker channel and then train a DeepSNiF network. In this process, the generated training set will not be saved in a directory.
  ```
  python scripts/Generate_data_and_training_DeepSNiF_script.py --channel_name '141Pr' --weights_name 'weights_141Pr-CD38.weights.h5' --Raw_directory 'Your_raw_img_directory' --train_epoches '200' --train_batch_size '128' --val_set_percent '0.15' --n_neighbours '4' --n_iter '3' --slide_window_size '3' --ratio_thresh '0.8' --lambda_HF '3e-6' --train_initial_lr '1e-3' --truncated_max_rate '0.99999' --network_size 'small'
  ```   
- Combine multiple generated training sets from different channels into a single training set.
  ```
  python scripts/Combine_multiple_datasets.py --load_directory 'the_folder_of_the_training_sets_to_be_combined' --save_directory 'the_folder_to_save_the_combined_training_set' --saved_training_set_name" 'the_name_of_the_combined_training_set'
  ```
- Implement IMC_Denoise to enhance IMC images.
  - Implement DIMR for a single IMC image if the SNR of the image is good.
  ```
  python scripts/Predict_DIMR_script.py --Raw_img_name 'your_raw_img_name(.tiff)' --Denoised_img_name 'your_denoised_img_name(.tiff)' --n_neighbours '4' --n_iter '3' --slide_window_size '3'
  ```
  - Implement DIMR for multiple IMC images if the SNR of the image is good.
  ```
  python scripts/Predict_DIMR_batch.py --channel_name '141Pr' --load_directory 'raw_image_folders (please refer to Section: Directory structure of IMC_Denoise)' --save_directory 'DIMR_processed_image_folders' --n_neighbours '4' --n_iter '3' --slide_window_size '3'
  ```
  - Implement IMC_Denoise including DIMR and DeepSNiF for a single IMC image if the image is contaminated by hot pixels and suffers from low SNR. The trained weights will be loaded from the default directory other than choosing a customized folder. 
  ```
  python scripts/Predict_IMC_Denoise_script.py --Raw_img_name 'your_raw_img_name(.tiff)' --Denoised_img_name 'your_denoised_img_name(.tiff)' --weights_name 'weights_141Pr-CD38.weights.h5' --weights_save_directory 'your_directory_to_save_trained_weights' --n_neighbours '4' --n_iter '3' --slide_window_size '3'  --network_size 'small'
  ```
  - Implement IMC_Denoise including DIMR and DeepSNiF for multiple IMC imagse if the images are contaminated by hot pixels and suffers from low SNR. The trained weights will be loaded from the default directory other than choosing a customized folder. 
  ```
  python scripts/Predict_IMC_Denoise_batch.py --channel_name '141Pr' --load_directory 'raw_image_folders (please refer to Section: Directory structure of IMC_Denoise)' --save_directory 'IMC_Denoise_processed_image_folders' --weights_name 'weights_141Pr-CD38.weights.h5' --weights_save_directory 'your_directory_to_save_trained_weights' --n_neighbours '4' --n_iter '3' --slide_window_size '3' --network_size 'small'
  ```
- More specific parameters can also be added and adjusted. Please refer to the scripts files.

## Licence and redistribution

This fork retains the `LICENSE` supplied by the upstream project. That licence
is research-only, non-commercial, non-clinical, and non-transferable, and it
restricts redistribution. Nothing in this compatibility update changes or
relicenses the scientific software.

In particular, do not publish a public container image containing this package
until the relevant rights holder has confirmed that redistribution in that
form is permitted. Internal testing and the technical migration can proceed
while that question is resolved.

## Contact

Peng Lu, PhD - [@penglu10](https://twitter.com/penglu10) - penglu@wustl.edu
<br/>Project Link: [https://github.com/PENGLU-WashU/IMC_Denoise](https://github.com/PENGLU-WashU/IMC_Denoise)
<br/>Lab Website: [Thorek Lab WashU](https://sites.wustl.edu/thoreklab/)

Compatibility-fork issues and changes should be reported at
[couper-lab/IMC_Denoise_Updated](https://github.com/couper-lab/IMC_Denoise_Updated).

## Acknowledgement

Thanks the contributions of [BenCaiello](https://github.com/BenCaiello) and [LukasHats](https://github.com/LukasHats) on this project, who help modify the code on Steinbock.

Thanks the contribution of [g-torr](https://github.com/g-torr) on this project, who helps modify the code on Keras 3.

## References
If you find our work useful in your research or if you use parts of this code please consider citing our [paper](https://www.nature.com/articles/s41467-023-37123-6):

Lu P, Oetjen K, Bender D, et al. IMC-Denoise: a content aware pipeline to enhance Imaging Mass Cytometry. Nature Communications, 14(1), 1601, 2023. https://www.nature.com/articles/s41467-023-37123-6

```
@article{lu2023imc,
  title={IMC-Denoise: a content aware denoising pipeline to enhance Imaging Mass Cytometry},
  author={Lu, Peng and Oetjen, Karolyn A and Bender, Diane E and Ruzinova, Marianna B and Fisher, Daniel AC and Shim, Kevin G and Pachynski, Russell K and Brennen, W Nathaniel and Oh, Stephen T and Link, Daniel C and others},
  journal={Nature Communications},
  volume={14},
  number={1},
  pages={1601},
  year={2023},
  publisher={Nature Publishing Group UK London}
}
```
