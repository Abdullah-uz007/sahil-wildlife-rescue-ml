# Sahil's Wildlife Rescue: Bird Recovery Prediction

A machine learning assignment. A small wildlife rescue centre records details about every injured bird that comes in; the task is to predict whether the bird recovers.

## Data

`data/sahil_wildlife_recovery.csv` has one row per bird: species, age group, weight, injury type, habitat region, arrival day, whether it received treatment, hours in care, and the target, `recovered` (Yes/No). About 87% of the birds recovered, so the classes are imbalanced.

## What the notebook does

1. Explores the data: shape, missing values, duplicates and the recovered/not recovered split
2. Cleans it, one-hot encodes the categorical columns, scales the numeric ones and makes an 80/20 train/test split
3. Trains logistic regression, a decision tree and a random forest, with accuracy, precision, recall and F1 for each
4. Compares the three in a table and a bar chart, and discusses the class imbalance

## Results

All three models score about 99% accuracy on the test set. Logistic regression does best, with 0.995 accuracy and 0.997 F1. With 87% of birds recovering, accuracy alone flatters the models, so recall on the birds that didn't recover is the number to watch.

## Files

```
data/sahil_wildlife_recovery.csv
notebook/Machine_Learning_Assignment_01.ipynb
outputs/                              a screenshot from the notebook
```

## Tools

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn.
