# MARLTC: A Multi-Agent Reinforcement Learning-based Interference-Aware Transmission Control for LoRaWAN IoT Devices

This repository contains the source code of the MARLTC paper, including the simulation environment based on FAST-LoRa (https://arxiv.org/abs/2507.23342), a connector to FloRa, and the training and evaluation scripts using the 
different policies described in the paper. 

## Setup instructions

Validation of FAST-LoRa requires FLoRa to be installed in the root directory of the repository in a directory *flora/flora*.

For installation of FLoRa follow the instructions on https://flora.aalto.fi/howto/ for WSL on Windows. Then replace *energyConsumptionParameters.xml* in *flora/flora/simulations* and *SimpleLoRaApp.cc* in *flora/flora/src/LoRaApp* with the provided files from the *flora-src* directory. FLoRa will need to be recompiled after replacing these files.

Validation of FAST-LoRa needs to be done on WSL. Install the Python dependencies specified in requirements.txt.

Training of policies and evaluation against competitor algorithms is done with Google Colab. Due to the high resource requirements a Google Colab Pro subscription is required. The repository should be available in Google Drive.

## Validation of FAST-LoRa

The core of FAST-LoRa is provided in *src/lora_model/model.py*.

Execute *src/model_verification_simple.py*, then *src/model_verification_full.py*, then *src/model_peformance.py* locally on your WSL instance with FLoRa installed and modified as described before. If you want to skip this step, validation results are already availabe in *src/result* als CSV files. Completing validation will take multiple hours.

To analyze validation results, use the Jupyter notebooks provided in *src/analysis*. Run them locally on your Windows machine.

## Training of policies

Training is conducted in Google Colab using *src/experiment.ipynb*. Select a runtime with a T4 GPU and extended RAM. This requires a Google Colab Pro subscription. Modify the filepaths specified in the beginning of the notebook according to the structure of your Google Drive.

Ensure that the desired policy is selected before training and Population Based Training is enabled/disabled as desired. Completing training will take multiple hours per policy.

Training results, as used within the evaluation scenarios mentioned in the thesis, are already available in the *trained_models* directory.

## Evaluation

Evaluation is conducted in Google Colab using *src/evaluation.ipynb*. Select a runtime with extended RAM. This requires a Google Colab Pro subscription. Modify the filepaths specified in the beginning of the notebook according to the structure of your Google Drive.

Execute all cells of the notebook to generate all results presented in the thesis. Completing evaluation may take several hours.
