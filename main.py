import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import string
import time
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from pickle import dump, load

import tensorflow as tf
from tensorflow.keras.applications.xception import Xception, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical, get_file
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout, add
from tensorflow.keras.models import Model, load_model


from tqdm import tqdm
tqdm.pandas()

def load_doc(filename):
    """Load a text file into memory."""
    with open(filename, 'r', encoding='utf-8') as file:
        text = file.read()
    return text

def all_img_captions(filename):
    """
    Load all captions for images from a file.
    Returns a dictionary mapping image IDs to list of captions.
    """
    file = load_doc(filename)
    captions = file.split('\n')
    descriptions = {}

    for caption in captions[:-1]:
        image_id, caption_text = caption.split('\t')
        image_id = image_id[:-2]  # remove #0, #1, etc.

        if image_id not in descriptions:
            descriptions[image_id] = [caption_text]
        else:
            descriptions[image_id].append(caption_text)

    return descriptions

def clean_captions(captions):
    """
    Clean caption text by removing punctuation, numbers,
    and converting to lowercase.
    """
    table = str.maketrans('', '', string.punctuation)

    for img, caps in captions.items():
        for i, img_caption in enumerate(caps):

            img_caption = img_caption.replace("-", " ")
            words = img_caption.split()

            # convert to lowercase
            words = [word.lower() for word in words]

            # remove punctuation
            words = [word.translate(table) for word in words]

            # remove short words
            words = [word for word in words if len(word) > 1]

            # remove non-alphabetic words
            words = [word for word in words if word.isalpha()]

            # convert back to string
            captions[img][i] = ' '.join(words)

    return captions

def build_vocabulary(descriptions):
    """
    Build a vocabulary of unique words from image captions.
    """
    vocab = set()

    for captions in descriptions.values():
        for caption in captions:
            vocab.update(caption.split())

    return vocab

def save_descriptions(descriptions, filename):
    """
    Save cleaned image descriptions to a file.
    """
    lines = []

    for image_id, desc_list in descriptions.items():
        for desc in desc_list:
            lines.append(f"{image_id}\t{desc}")

    data = "\n".join(lines)

    with open(filename, "w", encoding="utf-8") as file:
        file.write(data)

BASE_DIR = r"C:\Users\imraz\Desktop\shahid\CaptionGenerator"
DATASET_TEXT = os.path.join(BASE_DIR, "Flickr8k_text")
DATASET_IMAGES = os.path.join(BASE_DIR, "Flickr8k_Dataset", "Flicker8k_Dataset")


# Prepare text data
token_file = os.path.join(DATASET_TEXT, "Flickr8k.token.txt")

# Load descriptions (image -> list of 5 captions)
descriptions = all_img_captions(token_file)

print(f"Number of images in descriptions: {len(descriptions)}")

# Clean the descriptions
clean_descriptions = clean_captions(descriptions)

# Build vocabulary from cleaned descriptions
vocabulary = build_vocabulary(clean_descriptions)
print(f"Size of vocabulary: {len(vocabulary)}")

# Save cleaned descriptions to file
output_file = os.path.join(BASE_DIR, "descriptions.txt")
save_descriptions(clean_descriptions, output_file)
print(f"Cleaned descriptions saved to: {output_file}")

def download_with_retry(url, filename, max_retries=3):
    """
    Download a file with retry mechanism in case of network failure.
    """
    for attempt in range(max_retries):
        try:
            return get_file(filename, url)
        except Exception as e:
            if attempt == max_retries - 1:
                raise e
            print(f"Download attempt {attempt + 1} failed. Retrying in 5 seconds...")
            time.sleep(5)

# Download pretrained Xception weights
weights_url = "https://storage.googleapis.com/tensorflow/keras-applications/xception/xception_weights_tf_dim_ordering_tf_kernels_notop.h5"
weights_path = download_with_retry(weights_url, 'xception_weights.h5')

# Initialize Xception model for feature extraction
xception_model = Xception(include_top=False, pooling='avg', weights=weights_path)
print("Xception model loaded for feature extraction.")

# def extract_features(directory, model):
#     """
#     Extract features from all images in a directory using the given model.
    
#     Args:
#         directory (str): Path to image folder
#         model (keras.Model): Pretrained model for feature extraction
    
#     Returns:
#         dict: Mapping from image_id to feature vector
#     """
#     features = {}
#     valid_extensions = ('.jpg', '.jpeg', '.png')

#     for img_name in tqdm(os.listdir(directory), desc="Extracting features"):
#         if img_name.lower().endswith(valid_extensions):
#             # Load image
#             img_path = os.path.join(directory, img_name)
#             img = load_img(img_path, target_size=(299, 299))  # Xception expects 299x299
#             img_array = img_to_array(img)
#             img_array = np.expand_dims(img_array, axis=0)
#             img_array = preprocess_input(img_array)

#             # Extract features
#             feature = model.predict(img_array, verbose=0)
#             image_id = os.path.splitext(img_name)[0]  # Remove file extension
#             features[image_id] = feature.flatten()  # Flatten for storage

#     return features

# # Extract features from all images
# features = extract_features(DATASET_IMAGES, xception_model)

# # Save features to a file for later use
# features_file = os.path.join(BASE_DIR, "features.pkl")
# with open(features_file, "wb") as f:
#     dump(features, f)

# print(f"Features extracted and saved for {len(features)} images.")

# Load image features
features_path = os.path.join(BASE_DIR, "features.pkl")
with open(features_path, "rb") as f:
    features = load(f)

print(f"Loaded features for {len(features)} images.")

def load_photos(filename):
    """
    Load image filenames and keep only those that exist in the dataset.
    """
    file = load_doc(filename)
    photos = file.split("\n")[:-1]

    photos_present = [
        photo for photo in photos
        if os.path.exists(os.path.join(DATASET_IMAGES, photo))
    ]

    return photos_present

train_images_file = os.path.join(DATASET_TEXT, "Flickr_8k.trainImages.txt")
train_images = load_photos(train_images_file)

print("Training images:", len(train_images))

# Load only the features needed for the training images
def load_features(photos):
    # Load all pre-extracted features
    all_features = load(open("features.pkl", "rb"))
    
    # Remove extensions from photo names for matching
    photo_ids = [os.path.splitext(p)[0] for p in photos]
    
    # Select only features for the given list of photos
    features = {k: all_features[k] for k in photo_ids if k in all_features}
    
    return features



def load_clean_descriptions(filename, photos): 
    """Load cleaned descriptions for a given list of photos."""
    file = load_doc(filename)
    descriptions = {}

    # photos already contain .jpg, so no need to strip
    for line in file.split("\n"):
        words = line.split()
        if len(words) < 1:
            continue

        image, image_caption = words[0], words[1:]
        if image in photos:   # match directly with .jpg
            if image not in descriptions:
                descriptions[image] = []
            desc = '<start> ' + " ".join(image_caption) + ' <end>'
            descriptions[image].append(desc)

    return descriptions

train_features = load_features(train_images)

print(f"Loaded features for {len(train_features)} training images.")

train_images_file = os.path.join(DATASET_TEXT, "Flickr_8k.trainImages.txt")
train_imgs = load_photos(train_images_file)

train_descriptions = load_clean_descriptions("descriptions.txt", train_imgs)
print("Training descriptions:", len(train_descriptions))

train_features = load_features(train_imgs)

print("Training images:", len(train_imgs))
print("Training descriptions:", len(train_descriptions))
print("Training features:", len(train_features))

# Convert dictionary of descriptions to a flat list of captions
def dict_to_list(descriptions):
    all_desc = []
    for key in descriptions.keys():
        [all_desc.append(d) for d in descriptions[key]]
    return all_desc

# Convert training descriptions dictionary to a list
all_train_captions = dict_to_list(train_descriptions)
print("Total captions in training set:", len(all_train_captions))

#creating tokenizer class 
#this will vectorise text corpus
#each integer will represent token in dictionary

def create_tokenizer(descriptions):
    desc_list = dict_to_list(descriptions)
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(desc_list)
    return tokenizer

# give each word an index, and store that into tokenizer.p pickle file
tokenizer = create_tokenizer(train_descriptions)
dump(tokenizer, open('tokenizer.p', 'wb'))
vocab_size = len(tokenizer.word_index) + 1
print(vocab_size)

#calculate maximum length of descriptions
def max_length(descriptions):
    desc_list = dict_to_list(descriptions)
    return max(len(d.split()) for d in desc_list)
    
max_length = max_length(train_descriptions)
print(max_length)

#data generator, used by model.fit()
def data_generator(descriptions, features, tokenizer, max_length):
    def generator():
        while True:
            for key, description_list in descriptions.items():
                feature = features[os.path.splitext(key)[0]]

                input_image, input_sequence, output_word = create_sequences(tokenizer, max_length, description_list, feature)
                for i in range(len(input_image)):
                    yield {'input_1': input_image[i], 'input_2': input_sequence[i]}, output_word[i]
    
    # Define the output signature for the generator
    output_signature = (
        {
            'input_1': tf.TensorSpec(shape=(2048,), dtype=tf.float32),
            'input_2': tf.TensorSpec(shape=(max_length,), dtype=tf.int32)
        },
        tf.TensorSpec(shape=(vocab_size,), dtype=tf.float32)
    )
    
    # Create the dataset
    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=output_signature
    )
    
    return dataset.batch(32)

def create_sequences(tokenizer, max_length, desc_list, feature):
    X1, X2, y = list(), list(), list()
    # walk through each description for the image
    for desc in desc_list:
        # encode the sequence
        seq = tokenizer.texts_to_sequences([desc])[0]
        # split one sequence into multiple X,y pairs
        for i in range(1, len(seq)):
            # split into input and output pair
            in_seq, out_seq = seq[:i], seq[i]
            # pad input sequence
            in_seq = pad_sequences([in_seq], maxlen=max_length)[0]
            # encode output sequence
            out_seq = to_categorical([out_seq], num_classes=vocab_size)[0]
            # store
            X1.append(feature)
            X2.append(in_seq)
            y.append(out_seq)
    return np.array(X1), np.array(X2), np.array(y)

# Check the shape of input and output for the model
dataset = data_generator(train_descriptions, train_features, tokenizer, max_length)
for (a, b) in dataset.take(1):
    print(a['input_1'].shape, a['input_2'].shape, b.shape)
    break

# Import plot_model to visualize the model architecture later
from keras.utils import plot_model

# define the captioning model
def define_model(vocab_size, max_length):

    # features from the CNN model squeezed from 2048 to 256 nodes
    inputs1 = Input(shape=(2048,), name='input_1')
    fe1 = Dropout(0.5)(inputs1)
    fe2 = Dense(256, activation='relu')(fe1)

    # LSTM sequence model
    inputs2 = Input(shape=(max_length,), name='input_2')
    se1 = Embedding(vocab_size, 256, mask_zero=True)(inputs2)
    se2 = Dropout(0.5)(se1)
    se3 = LSTM(256)(se2)

    # Merging both models
    decoder1 = add([fe2, se3])
    decoder2 = Dense(256, activation='relu')(decoder1)
    outputs = Dense(vocab_size, activation='softmax')(decoder2)

    # tie it together [image, seq] [word]
    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
    model.compile(loss='categorical_crossentropy', optimizer='adam')

    # summarize model
    print(model.summary())
    # plot_model(model, to_file='model.png', show_shapes=True)

    return model


# Define the model
model = define_model(vocab_size, max_length)

# Set number of epochs
epochs = 10

# Function to calculate steps per epoch
def get_steps_per_epoch(descriptions):
    total_sequences = 0
    for img_captions in descriptions.values():
        for caption in img_captions:
            words = caption.split()
            total_sequences += len(words) - 1
    return max(1, total_sequences // 32)

# Calculate steps
steps = get_steps_per_epoch(train_descriptions)

# Ensure the models2 directory exists
os.makedirs("models2", exist_ok=True)

for i in range(epochs):
    dataset = data_generator(train_descriptions, train_features, tokenizer, max_length)
    model.fit(dataset, epochs=1, steps_per_epoch=steps, verbose=1)
    model.save(f"models2/model_{i}.h5")
    print(f"Saved model for epoch {i+1}")
 
