# Sentiment Analysis of IMDb Movie Reviews

This project performs sentiment analysis on the IMDb movie reviews dataset (50,000 labeled reviews) to classify opinions as positive or negative. A Logistic Regression model with TF-IDF features is trained after merging, cleaning, and preprocessing the data, achieving high accuracy for sentiment prediction.

## Workflow
The workflow consists of three main stages:

### 1. Data Preparation
- Loaded `train_data.csv` and `test_data.csv` from Google Drive.
- Merged and shuffled the datasets to create a single combined dataset.
- Preprocessed the review text by:
  - Removing HTML tags
  - Removing punctuation and numbers
  - Converting to lowercase
  - Removing English stopwords (using NLTK)
- Selected only the cleaned review text and sentiment label.
- Split the dataset into **80% training** and **20% testing** sets.

### 2. Model Training
- Built a pipeline with `TfidfVectorizer` (max 5000 features) and `LogisticRegression` (max_iter=1000).
- Used `GridSearchCV` with 3-fold cross-validation to tune hyperparameters (`C` and `solver`).
- Selected the best performing model from the search.

### 3. Evaluation
- Evaluated the model on the test set using:
  - **Accuracy**: 0.8865
  - **Precision**: 0.8867
  - **Recall**: 0.8865
  - **F1-score**: 0.8865
- Visualized the confusion matrix using Seaborn.
- Saved the trained pipeline as `sentiment_pipeline.pkl` for future predictions.

## Tools & Libraries
- **Data Handling**: Pandas, NumPy
- **Text Processing**: NLTK (stopwords), Regular Expressions
- **Machine Learning**: scikit-learn (Pipeline, TF-IDF, Logistic Regression, GridSearchCV)
- **Visualization**: Matplotlib, Seaborn
- **Environment**: Google Colab, Google Drive for file storage

## Results
- The tuned Logistic Regression model achieved:
  - **Accuracy**: 0.8865
  - **Precision**: 0.8867
  - **Recall**: 0.8865
  - **F1-score**: 0.8865
- Confusion matrix analysis showed balanced classification between positive and negative reviews.
- The final trained model is stored in `sentiment_pipeline.pkl` and can be loaded for real-time sentiment prediction.
