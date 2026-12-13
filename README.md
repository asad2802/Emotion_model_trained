# Emotion Classification from Text

A machine-learning project that predicts the emotion behind a sentence
(joy, sad, anger, fear, love, surprise) using a combined emotion dataset
of about 420,000 labelled sentences.

## What it does
- Explores and cleans the dataset (EDA, duplicate and label-conflict removal)
- Trains two models, each saved as its own pickle file:
  - XGBoost with CountVectorizer
  - Random Forest with TF-IDF
- Compares the models on accuracy and macro-F1
- Predicts the emotion of any new sentence, and uses the VADER lexicon
  to label the overall sentiment (positive, neutral or negative)

## Files
- `Emotion_Classification_Colab.ipynb`: the full notebook, from EDA to the final prediction model

## How to run
1. Open the notebook in Google Colab
2. Upload `combined_emotion.csv` when asked
3. Run all cells from top to bottom

## Tech stack
Python, scikit-learn, XGBoost, VADER, pandas, matplotlib, seaborn
<img width="790" height="742" alt="Screenshot 2026-12-13 215936" src="https://github.com/user-attachments/assets/0733545c-bfc2-4527-ad18-4b06aa4dfb76" />
