from nltk import ngrams
from collections import defaultdict
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical
import argparse


# Function to read the corpus from a text file
def load_corpus_from_txt(txt_file):
    with open(txt_file, 'r', encoding='utf-8') as file:
        return file.readlines()


# Function to create n-grams from the corpus
def generate_ngrams(corpus, n):
    ngram_dict = defaultdict(lambda: defaultdict(int))
    for sentence in corpus:
        tokens = sentence.lower().split()
        for ngram in ngrams(tokens, n):
            prefix = ' '.join(ngram[:-1])
            suffix = ngram[-1]
            ngram_dict[prefix][suffix] += 1
    return ngram_dict


# Set up argument parser
parser = argparse.ArgumentParser(description='Next word prediction using N-grams or Neural Networks')
parser.add_argument('--corpus', type=str, default='Pride and Prejudice.txt', help='Path to the corpus text file')
args = parser.parse_args()

# User-defined text file
txt_file = args.corpus

# Load the corpus from the text file
corpus = load_corpus_from_txt(txt_file)

# User-defined n value
n = int(input("Enter the value of n for n-grams: "))

# Generate n-grams from the corpus
ngram_dict = generate_ngrams(corpus, n)


# Function to predict the next word using n-grams with Laplace smoothing
def predict_next_word(seed_text, ngram_dict, n, smoothing_alpha=1):
    tokens = seed_text.lower().split()
    prefix = ' '.join(tokens[-(n - 1):])

    # Get possible next words and their counts
    next_word_counts = ngram_dict.get(prefix, {})
    total_count = sum(next_word_counts.values())
    
    # Apply Laplace smoothing to calculate probabilities
    vocab_size = len(set(word for ngram_counts in ngram_dict.values() for word in ngram_counts.keys()))
    probabilities = {word: (count + smoothing_alpha) / (total_count + smoothing_alpha * vocab_size) for word, count in next_word_counts.items()}

    # Choose a word based on the probabilities
    if probabilities:
        words, probs = zip(*probabilities.items())
        predicted_word = random.choices(words, probs)[0]
        return predicted_word
    return None


# Function to train and predict using a Neural Network model
def train_and_predict_nn(corpus, seed_text):
    # Tokenize the corpus
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(corpus)
    total_words = len(tokenizer.word_index) + 1

    # Create input sequences and labels
    input_sequences = []
    for line in corpus:
        token_list = tokenizer.texts_to_sequences([line])[0]
        for i in range(1, len(token_list)):
            n_gram_sequence = token_list[:i+1]
            input_sequences.append(n_gram_sequence)

    # Pad sequences
    max_sequence_len = max([len(x) for x in input_sequences])
    input_sequences = np.array(tf.keras.preprocessing.sequence.pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre'))

    # Create predictors and label
    X, y = input_sequences[:,:-1],input_sequences[:,-1]
    y = to_categorical(y, num_classes=total_words)

    # Define the model
    model = Sequential()
    model.add(Embedding(total_words, 100, input_length=max_sequence_len-1))
    model.add(LSTM(150))
    model.add(Dense(total_words, activation='softmax'))

    # Compile the model
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    # Train the model
    model.fit(X, y, epochs=10, verbose=1)

    # Predict the next word
    seed_text = seed_text.lower()
    token_list = tokenizer.texts_to_sequences([seed_text])[0]
    token_list = tf.keras.preprocessing.sequence.pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
    predicted_probs = model.predict(token_list, verbose=0)[0]
    predicted_index = np.argmax(predicted_probs)
    output_word = ""
    for word, index in tokenizer.word_index.items():
        if index == predicted_index:
            output_word = word
            break
    return output_word


# User-defined seed text
user_seed_text = input("Enter seed text: ")

# Example usage
model_type = input("Enter 'ngram' for n-gram model or 'nn' for neural network model: ")

if model_type == 'ngram':
    predicted_word = predict_next_word(user_seed_text, ngram_dict, n)
elif model_type == 'nn':
    predicted_word = train_and_predict_nn(corpus, user_seed_text)
else:
    print("Invalid model type.")
    predicted_word = None

if predicted_word:
    print(f'The predicted next word for "{user_seed_text}" is: {predicted_word}')
else:
    print(f'No prediction available for "{user_seed_text}"')