# ACCIDENT SEVERITY PREDICTION

# Importing Libraries

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import sklearn

# loading the data

df=pd.read_csv("road.csv")

# DATA UNDERSTANDING

df.shape

df.head()

df.tail()

df.info()

df.describe()

df.columns

# Preprocessing the data

df.isnull().sum()

df.duplicated().sum()

df = df.drop_duplicates().copy()

df.duplicated().sum()

# Remove missing target labels instead of filling them with the mode
df = df.replace('na', np.nan)
df = df.dropna(subset=['Accident_severity']).copy()

df.isnull().sum()

df.dtypes

df.shape

df['Accident_severity'].value_counts()

# EDA

## 1. Univariate Analysis

df['Accident_severity'].value_counts()


sns.countplot(x='Accident_severity', data=df)
plt.title('Distribution of Accident Severity')
plt.show()

sns.histplot(df['Number_of_vehicles_involved'], kde=True) # numerical feature distribution
plt.title('Distribution of Number of Vehicles Involved')
plt.show()

## 2. Bivariate Analysis

plt.figure(figsize=(8, 4))
sns.countplot(
    x='Weather_conditions',
    hue='Accident_severity',
    data=df
)
plt.title('Weather Conditions vs Accident Severity')
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
sns.countplot(
    x='Age_band_of_driver',
    hue='Accident_severity',
    data=df
)
plt.title('Driver Age vs Accident Severity')
plt.tight_layout()
plt.show()

## 3. Multivariate Analysis

g = sns.catplot(
    x='Weather_conditions',
    hue='Accident_severity',
    col='Light_conditions',
    kind='count',
    data=df,
    order=df['Weather_conditions'].dropna().unique(),
    col_wrap=3,
    sharex=False,
    height=4
)
g.set_xticklabels(rotation=30)
plt.show()

# These graphs show the distribution of records and relationships within the dataset. Counts do not establish causation or real-world accident risk.

# Feature Selection
#
# The 19 eligible features were compared using permutation importance on the training portion of the data (3-fold stratified cross-validation). For each validation fold, one feature was shuffled at a time and the decrease in macro F1 was measured. Larger decreases indicate greater contribution to this model.
#
# The eight highest-ranked features were selected to keep the interface simple. The six-feature alternative scored slightly better in validation, but eight features were chosen for the interface. These are dataset-specific results, not causal importance.
#
# The feature-selection experiment was run separately; the selection below uses its result without adding another complex training workflow. Casualty-related columns and the raw time column remain excluded. The reported cause and collision details may only be available after an accident has been recorded.

selected_features = [
    'Cause_of_accident',
    'Light_conditions',
    'Type_of_collision',
    'Weather_conditions',
    'Number_of_vehicles_involved',
    'Age_band_of_driver',
    'Lanes_or_Medians',
    'Type_of_vehicle'
]

X = df[selected_features]
y = df['Accident_severity']

X.head()

y.value_counts()

# TRAIN TEST SPLIT

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train = X_train.copy()
X_test = X_test.copy()

X_train.shape, X_test.shape, y_train.shape, y_test.shape # Output variables

# Handling Missing Predictor Values
# Use the mode of each training column to fill missing values in both sets.
# This prevents the model from learning preprocessing statistics from the test set.

for col in X_train.columns:
    mode = X_train[col].mode()[0]
    X_train[col] = X_train[col].fillna(mode)
    X_test[col] = X_test[col].fillna(mode)

print("Training missing values:", X_train.isnull().sum().sum())
print("Testing missing values:", X_test.isnull().sum().sum())

# Encoding

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

onehot_cols = X_train.select_dtypes(include=['object']).columns.tolist()

preprocessor = ColumnTransformer(transformers=[
    ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), onehot_cols)
], remainder='passthrough')

# Fit on training data, then use the same encoder on the test data
X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)

X_train.shape, X_test.shape

# MODEL SELECTION

from sklearn.linear_model import LogisticRegression

clf = LogisticRegression(max_iter=1000, solver="lbfgs")

# MODEL TRAINING

clf.fit(X_train, y_train)

print("Test accuracy:", round(clf.score(X_test, y_test) * 100, 2), "%")

# MODEL TESTING

pred = clf.predict(X_test)

# RESULT INTERPRETATION

from sklearn.metrics import classification_report, confusion_matrix

print(classification_report(y_test, pred, zero_division=0))

cm = confusion_matrix(y_test, pred, labels=clf.classes_)

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=clf.classes_, yticklabels=clf.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.show()

# SAMPLE PREDICTION

print("Actual:", y_test.iloc[0])
print("Predicted:", pred[0])

# CONCLUSION

# SAVE MODEL FOR FLASK

import joblib

# Use the original training rows before encoding
training_data = X.loc[y_train.index]

model_data = {
    'model': clf,
    'preprocessor': preprocessor,
    'features': selected_features,
    'defaults': training_data.mode().iloc[0].to_dict(),
    'options': {
        col: sorted(training_data[col].dropna().unique().tolist())
        for col in selected_features
    }
}

joblib.dump(model_data, 'model.pkl')
print("Model saved successfully.")
