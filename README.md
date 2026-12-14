# Roman Urdu Sentiment Analysis using RNN and LSTM

This project classifies Roman Urdu text into three sentiment categories: Positive, Negative, and Neutral. It uses two deep learning models, SimpleRNN and LSTM, trained and evaluated on the same dataset and data splits to compare their performance. A Streamlit web application allows users to enter Roman Urdu text and view predictions with confidence scores from both models.

## 🔗 Project Resources

- 🌐 Live Application: [Roman Urdu Sentiment Analysis](https://roman-urdu-sentiment-analysis-6nfqsw6pq46ywxdof23bfx.streamlit.app/)
- 💻 GitHub Repository: [Roman Urdu Sentiment Analysis](https://github.com/fh545599-byte/Roman-Urdu-Sentiment-Analysis)
- 📊 Dataset: [Roman Urdu Dataset – Kaggle](https://www.kaggle.com/datasets/smat26/roman-urdu-dataset)
- 📓 Google Colab Notebook: [Open Notebook](https://colab.research.google.com/drive/1mFL_h_Pt6BHUSCNiY_WFl05glrEqbdck#scrollTo=7Zm326Ewh2sV)

## Dataset

[Roman Urdu Dataset](https://www.kaggle.com/datasets/smat26/roman-urdu-dataset)

The dataset contains Roman Urdu text samples with three sentiment labels:

- Positive
- Negative
- Neutral

### Data Preprocessing

- Removed missing and duplicate records.
- Corrected inconsistent sentiment labels.
- Removed 25 text samples with conflicting sentiment labels.
- Converted text to lowercase.
- Removed unnecessary special characters and extra spaces.
- Encoded sentiment labels using LabelEncoder.
- Applied stratified train-validation-test splitting.

### Final Dataset Distribution

| Sentiment | Samples |
|---|---:|
| Neutral | 8,500 |
| Positive | 5,827 |
| Negative | 5,236 |
| **Total** | **19,563** |

### Dataset Split

| Split | Samples |
|---|---:|
| Training | 13,694 |
| Validation | 2,934 |
| Testing | 2,935 |

## Models

Two recurrent neural network architectures were implemented using TensorFlow and Keras.

### SimpleRNN

- Embedding layer: 10,000 vocabulary size, 64 dimensions
- SimpleRNN: 64 units
- Dropout: 0.3
- Dense layer: 32 units with ReLU activation
- Output layer: 3 units with Softmax activation

### LSTM

- Embedding layer: 10,000 vocabulary size, 64 dimensions
- LSTM: 64 units
- Dropout: 0.3
- Dense layer: 32 units with ReLU activation
- Output layer: 3 units with Softmax activation

### Training Configuration

- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Batch Size: 64
- Maximum Epochs: 15
- Early Stopping: Enabled
- Best model weights restored using validation loss

Both models use the same training, validation, and testing splits for a fair comparison.

## Results

Both models were evaluated on the same unseen test set containing 2,935 samples.

| Metric | SimpleRNN | LSTM |
|---|---:|---:|
| Test Accuracy | 48.62% | 60.99% |
| Weighted Precision | 46% | 62% |
| Weighted Recall | 49% | 61% |
| Weighted F1-Score | 42% | 61% |

The LSTM model achieved **60.99% test accuracy**, outperforming SimpleRNN by **12.37 percentage points**.

### Class-wise F1-Score

| Sentiment | SimpleRNN | LSTM |
|---|---:|---:|
| Negative | 0.14 | 0.52 |
| Neutral | 0.63 | 0.68 |
| Positive | 0.38 | 0.59 |

## Streamlit Web Application

The project includes an interactive Streamlit application with:

- Roman Urdu text input.
- Sentiment prediction using SimpleRNN and LSTM.
- Individual model and combined prediction options.
- Prediction confidence scores.
- Confidence visualization.
- Model performance comparison.
- Project information and overview.

## Technologies Used

- Python
- TensorFlow / Keras
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Project Structure

```text
Roman_Urdu_Sentiment_Project/
│
├── app.py
├── rnn_model.weights.h5
├── lstm_model.weights.h5
├── tokenizer.json
├── label_mapping.json
├── max_length.txt
├── roman_urdu_cleaned.csv
├── requirements.txt
└── README.md
```

## Run Locally

Clone the repository:

```bash
git clone https://github.com/fh545599-byte/Roman-Urdu-Sentiment-Analysis.git
```

Open the project directory:

```bash
cd Roman-Urdu-Sentiment-Analysis
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Limitations

- The dataset contains general Roman Urdu comments and may not represent every type of Roman Urdu text.
- Informal spellings, spelling variations, slang, and mixed-language sentences can affect predictions.
- The models may struggle with sarcasm, context-dependent meanings, and mixed sentiments.
- The LSTM model performs better than SimpleRNN on this test set, but its accuracy still leaves room for improvement.

## Author

**Farhan Habib**