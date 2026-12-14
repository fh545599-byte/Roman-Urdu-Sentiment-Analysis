# Dataset

Roman Urdu Sentiment Analysis uses the **Roman Urdu Dataset** to train and evaluate SimpleRNN and LSTM deep learning models.

- **Link:** [Roman Urdu Dataset – Kaggle](https://www.kaggle.com/datasets/smat26/roman-urdu-dataset)
- **Original Dataset:** [Roman Urdu Data Set – UCI Repository](https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set)
- **Original Author:** Zareen Sharf
- **Size:** Approximately 1.6 MB for the original CSV dataset.
- **Content:** More than 20,000 Roman Urdu sentences with sentiment labels: Positive, Negative, and Neutral.
- **Format:** CSV file containing text and sentiment labels.
- **License:** The UCI version lists CC BY 4.0. Please refer to the original source for attribution and licensing details.

## Download

**Manual Download:**

1. Open the [Kaggle Dataset](https://www.kaggle.com/datasets/smat26/roman-urdu-dataset).
2. Click the **Download** button.
3. Extract the downloaded ZIP file.
4. Locate the `Roman Urdu DataSet.csv` file.

The original dataset is not stored in this repository. Only the processed dataset used by the project is included in the main project files.

## Dataset Preprocessing

The original dataset was cleaned and prepared before model training.

- Removed missing records.
- Removed duplicate records.
- Corrected inconsistent sentiment labels.
- Removed 25 text samples with conflicting sentiment labels.
- Converted text to lowercase.
- Removed unnecessary special characters and extra spaces.
- Encoded sentiment labels into numerical values.

## Final Processed Dataset

After preprocessing, the final dataset contains **19,563 records**.

| Sentiment | Samples |
|---|---:|
| Neutral | 8,500 |
| Positive | 5,827 |
| Negative | 5,236 |
| **Total** | **19,563** |

## Dataset Split

| Split | Samples |
|---|---:|
| Training | 13,694 |
| Validation | 2,934 |
| Testing | 2,935 |

## Use it with this project

The cleaned dataset is available in the main repository as:

`roman_urdu_cleaned.csv`

It is used for Roman Urdu sentiment classification with SimpleRNN and LSTM models.