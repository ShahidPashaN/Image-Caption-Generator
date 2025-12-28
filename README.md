# Image Caption Generator

This project generates captions for images using a deep learning model (CNN + LSTM).

## Features
- Extracts image features using **Xception** CNN.
- Generates captions using an **LSTM-based sequence model**.
- Trainable on the **Flickr8k dataset**.
- Can test on any image by running `test.py`.

## Files
- `main.py` : Training script to extract features, prepare data, and train the captioning model.
- `test.py` : Script to generate captions for any new image.
- `tokenizer.p` : Tokenizer used to encode captions.
- `models2/` : Folder containing trained model weights (`model_0.h5` to `model_9.h5`).

## Requirements
- Python 3.x
- TensorFlow / Keras
- Numpy, Pillow, Matplotlib
- Xception model (comes from Keras)

## Usage
1. **Training**
   ```bash
   python main.py
