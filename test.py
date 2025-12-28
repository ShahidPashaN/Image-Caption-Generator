import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow info/warnings

import tensorflow as tf


from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from keras.applications.xception import Xception
from keras.models import load_model
from pickle import load
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import argparse
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout
from tensorflow.keras.layers import add
from tensorflow.keras.models import Model

# -----------------------------
# Feature extraction
# -----------------------------
def extract_features(filename, model):
    try:
        image = Image.open(filename)
    except:
        print("ERROR: Couldn't open image! Check the image path.")
        return None
    image = image.resize((299,299))
    image = np.array(image)
    if image.shape[2] == 4:  # Convert 4-channel images to 3-channel
        image = image[..., :3]
    image = np.expand_dims(image, axis=0)
    image = image/127.5
    image = image - 1.0
    feature = model.predict(image, verbose=0)
    return feature

# -----------------------------
# Map integer to word
# -----------------------------
def word_for_id(integer, tokenizer):
    for word, index in tokenizer.word_index.items():
        if index == integer:
            return word
    return None

# -----------------------------
# Generate caption
# -----------------------------
def generate_desc(model, tokenizer, photo, max_length):
    in_text = 'start'
    for i in range(max_length):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = pad_sequences([sequence], maxlen=max_length)
        pred = model.predict([photo, sequence], verbose=0)
        pred = np.argmax(pred)
        word = word_for_id(pred, tokenizer)
        if word is None:
            break
        in_text += ' ' + word
        if word == 'end':
            break
    # remove start and end
    final_caption = in_text.replace('start', '').replace('end', '').strip()
    return final_caption

# -----------------------------
# Define model architecture
# -----------------------------
def define_model(vocab_size, max_length):
    inputs1 = Input(shape=(2048,), name='input_1')
    fe1 = Dropout(0.5)(inputs1)
    fe2 = Dense(256, activation='relu')(fe1)

    inputs2 = Input(shape=(max_length,), name='input_2')
    se1 = Embedding(vocab_size, 256, mask_zero=True)(inputs2)
    se2 = Dropout(0.5)(se1)
    se3 = LSTM(256)(se2)

    decoder1 = add([fe2, se3])
    decoder2 = Dense(256, activation='relu')(decoder1)
    outputs = Dense(vocab_size, activation='softmax')(decoder2)

    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
    model.compile(loss='categorical_crossentropy', optimizer='adam')
    return model

# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    # Parse image path from command line
    ap = argparse.ArgumentParser()
    ap.add_argument('-i', '--image', required=True, help="Image Path")
    args = vars(ap.parse_args())
    img_path = args['image']

    # Load tokenizer
    tokenizer = load(open("tokenizer.p", "rb"))
    vocab_size = len(tokenizer.word_index) + 1
    max_length = 35  # as in training

    # Load model architecture and weights
    model = define_model(vocab_size, max_length)
    model.load_weights('models2/model_9.h5')

    # Load Xception for feature extraction
    xception_model = Xception(include_top=False, pooling="avg")

    # Extract features and generate caption
    photo = extract_features(img_path, xception_model)
    if photo is not None:
        description = generate_desc(model, tokenizer, photo, max_length)
        print("\nGenerated Caption: ", description)

        # Display image
        img = Image.open(img_path)
        plt.imshow(img)
        plt.axis('off')
        plt.show()
