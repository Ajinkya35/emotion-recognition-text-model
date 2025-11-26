"""
Prediction Utility for Emotion Recognition
Use this script to predict emotions for new text samples.
"""

import os
import sys
import json
import pickle
import numpy as np
import re
import string

# NLP imports
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from nltk.corpus import wordnet

# TensorFlow
from tensorflow.keras.models import load_model

# Define paths
BASE_DIR = r"D:\manoj-major"
PREPROCESSED_DIR = os.path.join(BASE_DIR, "data", "preprocessed")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Contraction mapping
CONTRACTION_MAP = {
    "ain't": "is not", "aren't": "are not", "can't": "cannot",
    "can't've": "cannot have", "could've": "could have", "couldn't": "could not",
    "didn't": "did not", "doesn't": "does not", "don't": "do not",
    "hadn't": "had not", "hasn't": "has not", "haven't": "have not",
    "he'd": "he would", "he'll": "he will", "he's": "he is",
    "i'd": "I would", "i'll": "I will", "i'm": "I am", "i've": "I have",
    "isn't": "is not", "it'd": "it would", "it'll": "it will", "it's": "it is",
    "let's": "let us", "mustn't": "must not", "shan't": "shall not",
    "she'd": "she would", "she'll": "she will", "she's": "she is",
    "shouldn't": "should not", "that's": "that is", "there's": "there is",
    "they'd": "they would", "they'll": "they will", "they're": "they are",
    "they've": "they have", "wasn't": "was not", "we'd": "we would",
    "we'll": "we will", "we're": "we are", "we've": "we have",
    "weren't": "were not", "what'll": "what will", "what're": "what are",
    "what's": "what is", "what've": "what have", "where's": "where is",
    "who'll": "who will", "who's": "who is", "won't": "will not",
    "wouldn't": "would not", "you'd": "you would", "you'll": "you will",
    "you're": "you are", "you've": "you have"
}

def clean_text(text):
    """Clean and standardize text."""
    text = str(text).lower()
    text = re.sub(r'http\S+|www.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    for contraction, expansion in CONTRACTION_MAP.items():
        text = re.sub(r'\b' + contraction + r'\b', expansion, text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def remove_punctuation(tokens):
    """Remove punctuation from tokens."""
    return [token for token in tokens if token not in string.punctuation]

def get_wordnet_pos(treebank_tag):
    """Convert treebank POS tag to WordNet POS tag."""
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

def preprocess_text(text, word2idx, max_length):
    """Preprocess text and convert to sequence."""
    # Clean
    text = clean_text(text)
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove punctuation
    tokens = remove_punctuation(tokens)
    
    # Lowercase
    tokens = [token.lower() for token in tokens]
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [token for token in tokens if token not in stop_words]
    
    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    pos_tags = pos_tag(tokens)
    lemmatized = [lemmatizer.lemmatize(word, get_wordnet_pos(pos)) for word, pos in pos_tags]
    
    # Convert to indices
    indices = [word2idx.get(token, 0) for token in lemmatized]
    
    # Pad/truncate
    if len(indices) < max_length:
        indices = indices + [0] * (max_length - len(indices))
    else:
        indices = indices[:max_length]
    
    return indices

class EmotionPredictor:
    """Class for predicting emotions from text."""
    
    def __init__(self):
        """Initialize the predictor."""
        print("Loading emotion recognition model...")
        
        # Load configuration
        with open(os.path.join(PREPROCESSED_DIR, 'config.json'), 'r') as f:
            self.config = json.load(f)
        
        # Load vocabulary
        with open(os.path.join(PREPROCESSED_DIR, 'word2idx.pkl'), 'rb') as f:
            self.word2idx = pickle.load(f)
        
        # Load model
        model_path = os.path.join(MODELS_DIR, 'best_emotion_model.h5')
        if not os.path.exists(model_path):
            model_path = os.path.join(MODELS_DIR, 'emotion_recognition_cnn_lstm_final.h5')
        
        self.model = load_model(model_path)
        
        # Emotion names
        self.emotion_names = [self.config['emotion_labels'][str(i)] 
                             for i in range(self.config['num_classes'])]
        
        print("✓ Model loaded successfully!")
        print(f"  Emotions: {', '.join(self.emotion_names)}")
    
    def predict(self, text):
        """
        Predict emotion for a given text.
        
        Args:
            text: Input text string
            
        Returns:
            Dictionary with prediction results
        """
        # Preprocess
        processed = preprocess_text(text, self.word2idx, self.config['max_sequence_length'])
        processed = np.array([processed])
        
        # Predict
        prediction_probs = self.model.predict(processed, verbose=0)[0]
        predicted_class = np.argmax(prediction_probs)
        confidence = prediction_probs[predicted_class] * 100
        
        # Get top 3 predictions
        top3_indices = np.argsort(prediction_probs)[-3:][::-1]
        top3_predictions = [
            {
                'emotion': self.emotion_names[idx],
                'probability': float(prediction_probs[idx] * 100)
            }
            for idx in top3_indices
        ]
        
        return {
            'text': text,
            'predicted_emotion': self.emotion_names[predicted_class],
            'confidence': float(confidence),
            'top3_predictions': top3_predictions,
            'all_probabilities': {
                self.emotion_names[i]: float(prediction_probs[i] * 100)
                for i in range(len(self.emotion_names))
            }
        }
    
    def predict_batch(self, texts):
        """
        Predict emotions for multiple texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            List of prediction dictionaries
        """
        return [self.predict(text) for text in texts]


def main():
    """Main function for interactive prediction."""
    print("="*80)
    print("EMOTION RECOGNITION - INTERACTIVE PREDICTOR")
    print("="*80)
    print()
    
    # Initialize predictor
    try:
        predictor = EmotionPredictor()
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        print("\nPlease ensure you have:")
        print("  1. Run preprocessing: python scripts/1_preprocess_data.py")
        print("  2. Trained model: python scripts/2_train_model.py")
        sys.exit(1)
    
    print()
    print("="*80)
    print("Enter text to predict emotion (or 'quit' to exit)")
    print("="*80)
    print()
    
    # Interactive loop
    while True:
        text = input("Enter text: ").strip()
        
        if text.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye!")
            break
        
        if not text:
            print("Please enter some text.\n")
            continue
        
        try:
            result = predictor.predict(text)
            
            print()
            print("-" * 80)
            print(f"🎯 Predicted Emotion: {result['predicted_emotion'].upper()}")
            print(f"   Confidence: {result['confidence']:.2f}%")
            print()
            print("Top 3 Predictions:")
            for i, pred in enumerate(result['top3_predictions'], 1):
                bar_length = int(pred['probability'] / 2)
                bar = '█' * bar_length
                print(f"  {i}. {pred['emotion']:10s} {'|' + bar:<50s} {pred['probability']:5.2f}%")
            print("-" * 80)
            print()
            
        except Exception as e:
            print(f"✗ Error making prediction: {e}\n")


if __name__ == "__main__":
    # Test examples
    if len(sys.argv) > 1 and sys.argv[1] == '--test':
        print("="*80)
        print("RUNNING TEST PREDICTIONS")
        print("="*80)
        print()
        
        predictor = EmotionPredictor()
        
        test_texts = [
            "I am so happy and excited about this!",
            "This makes me really angry and frustrated.",
            "I feel so sad and lonely today.",
            "I love spending time with my family.",
            "That movie was really scary and terrifying.",
            "Wow! I can't believe this happened!"
        ]
        
        for i, text in enumerate(test_texts, 1):
            result = predictor.predict(text)
            print(f"\nExample {i}:")
            print(f"Text: {result['text']}")
            emotion = result['predicted_emotion']
            conf = result['confidence']
            print(f"Emotion: {emotion} ({conf:.2f}%)")
            top3_str = ', '.join([f"{p['emotion']} ({p['probability']:.1f}%)" for p in result['top3_predictions']])
            print(f"Top 3: {top3_str}")
    else:
        main()
