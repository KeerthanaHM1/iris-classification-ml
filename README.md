# Iris Classification using Machine Learning

## Project Overview
This project builds a machine learning model to classify Iris flower species using sepal and petal measurements.

## Dataset
Iris Classification Dataset  
https://www.kaggle.com/datasets/bhanupratapbiswas/iris-classification-dataset

## Algorithms Used
- K-Nearest Neighbors (KNN)
- Logistic Regression
- Decision Tree

## Evaluation Metrics
- Accuracy
- Confusion Matrix
- Precision
- Recall

## Best Model
KNN achieved the highest accuracy for this dataset.

## Example Prediction

```python
import joblib
import pandas as pd

model = joblib.load("iris_model.pkl")

sample = pd.DataFrame([[5.1,3.5,1.4,0.2]],
columns=["sepal_length","sepal_width","petal_length","petal_width"])

prediction = model.predict(sample)

print(prediction)
