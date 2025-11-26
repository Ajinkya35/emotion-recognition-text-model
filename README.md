# Emotion Recognition using CNN-LSTM

A deep learning model for text-based emotion recognition using a hybrid CNN-LSTM architecture with Word2Vec embeddings.

## 📊 Model Architecture

- **Embedding Layer**: Word2Vec (300-dimensional, pre-trained)
- **CNN Blocks**: 3 convolutional blocks (128 → 256 → 512 filters)
- **LSTM Layers**: 3 LSTM layers (256 → 128 → 64 units)
- **Classification**: Dense layers with dropout

## 🎯 Emotions Detected

1. Sadness
2. Joy
3. Love
4. Anger
5. Fear
6. Surprise

## 📁 Project Structure

```
D:\manoj-major\
├── data/
│   ├── raw/                    # Place your CSV files here
│   │   ├── training.csv
│   │   ├── validation.csv
│   │   └── test.csv
│   └── preprocessed/          # Auto-generated preprocessed data
│       ├── X_sequences.npy
│       ├── y_labels.npy
│       ├── embedding_matrix.npy
│       ├── word2idx.pkl
│       ├── idx2word.pkl
│       ├── config.json
│       └── word2vec_model.bin
├── models/                     # Saved trained models
│   ├── best_emotion_model.h5
│   └── emotion_recognition_cnn_lstm_final.h5
├── outputs/                    # Results and visualizations
│   ├── training_history.png
│   ├── validation_confusion_matrix.png
│   ├── test_confusion_matrix.png
│   ├── test_predictions.csv
│   └── test_metrics.json
├── scripts/
│   ├── 1_preprocess_data.py   # Data preprocessing
│   ├── 2_train_model.py       # Model training
│   └── 3_test_model.py        # Model testing
├── requirements.txt
└── README.md
```

## 🚀 Quick Start Guide

### Step 1: Setup Environment

```cmd
cd D:\manoj-major
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2: Prepare Data

1. Extract `training.csv.zip` if it's zipped
2. Place all CSV files in `data/raw/`:
   - training.csv
   - validation.csv
   - test.csv

### Step 3: Run the Pipeline

Execute these commands in order:

```cmd
# 1. Preprocess the data (creates embeddings, sequences, etc.)
python scripts\1_preprocess_data.py

# 2. Train the model
python scripts\2_train_model.py

# 3. Test the model
python scripts\3_test_model.py
```

## 📦 Dependencies

- TensorFlow 2.15.0
- Keras 2.15.0
- NumPy 1.24.3
- Pandas 2.0.3
- NLTK 3.8.1
- Gensim 4.3.2
- Scikit-learn 1.3.0
- Matplotlib 3.7.2
- Seaborn 0.12.2

## 💻 VS Code Setup

1. Open VS Code in project directory: `code D:\manoj-major`
2. Install Python extension (ms-python.python)
3. Select Python interpreter: 
   - Press `Ctrl+Shift+P`
   - Type "Python: Select Interpreter"
   - Choose `venv\Scripts\python.exe`
4. Run scripts using integrated terminal

## 📈 Expected Results

- **Training Accuracy**: ~85-90%
- **Validation Accuracy**: ~85-88%
- **Test Accuracy**: ~85-87%

## 🔧 Troubleshooting

### Issue: "No module named 'tensorflow'"
**Solution**: Make sure virtual environment is activated
```cmd
venv\Scripts\activate
pip install -r requirements.txt
```

### Issue: "FileNotFoundError: training.csv not found"
**Solution**: Ensure CSV files are in `data/raw/` directory

### Issue: NLTK data not found
**Solution**: The preprocessing script downloads NLTK data automatically. If it fails, run:
```python
import nltk
nltk.download('popular')
```

### Issue: Out of memory during training
**Solution**: Reduce batch size in `2_train_model.py`:
```python
batch_size=16  # Instead of 32
```

## 📊 Output Files

After running all scripts, you'll have:

1. **Preprocessed Data** (`data/preprocessed/`):
   - Sequences, embeddings, vocabulary mappings

2. **Trained Models** (`models/`):
   - `best_emotion_model.h5` - Best performing model
   - `emotion_recognition_cnn_lstm_final.h5` - Final model

3. **Results** (`outputs/`):
   - Training history plots
   - Confusion matrices
   - Test predictions CSV
   - Performance metrics JSON

## 🎯 Using the Trained Model

```python
from tensorflow.keras.models import load_model
import numpy as np
import pickle

# Load model
model = load_model('models/best_emotion_model.h5')

# Load vocabulary
with open('data/preprocessed/word2idx.pkl', 'rb') as f:
    word2idx = pickle.load(f)

# Preprocess and predict (use functions from 3_test_model.py)
text = "I am so happy today!"
# ... preprocessing steps ...
prediction = model.predict(processed_text)
```

## 📝 Dataset Format

Your CSV files should have these columns:
- `text`: The text content
- `label`: Emotion label (0-5)

Example:
```csv
text,label
"i didnt feel humiliated",0
"i can go from feeling so hopeless to so damned hopeful",1
"i feel as confused now as when i left",4
```

## 🔍 Performance Monitoring

Watch for these indicators during training:

✅ **Good Signs**:
- Validation accuracy close to training accuracy
- Loss decreasing steadily
- No sudden spikes in loss

⚠️ **Warning Signs**:
- Training accuracy >> Validation accuracy (overfitting)
- Loss not decreasing (learning rate too high/low)
- Accuracy stuck at same value (model not learning)

## 📚 Additional Resources

- [TensorFlow Documentation](https://www.tensorflow.org/api_docs)
- [Keras Guide](https://keras.io/guides/)
- [NLTK Documentation](https://www.nltk.org/)
- [Word2Vec Paper](https://arxiv.org/abs/1301.3781)

## 🤝 Integration with Your Project

This emotion recognition module can be integrated into your multimodal mental health detection system:

1. **Text Analysis Component**: Use this for text sentiment analysis
2. **Combine with Facial Recognition**: Merge predictions from both modalities
3. **Real-time Processing**: Load model once, predict on streaming text

## 📧 Support

If you encounter issues:
1. Check the troubleshooting section
2. Verify all files are in correct directories
3. Ensure virtual environment is activated
4. Check Python version (3.8-3.11 recommended)

---

**Last Updated**: November 2024  
**Model Version**: 1.0  
**Expected Performance**: ~87% accuracy on test set
