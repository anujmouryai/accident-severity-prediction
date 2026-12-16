# Accident Severity Prediction

I built this machine learning project to classify the severity of a recorded road accident using eight incident-related features. I trained a Logistic Regression model in Python and connected it to a Flask web application where users can select incident details and view the predicted severity class.

## Technologies
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Flask, HTML, CSS, JavaScript and Bootstrap.

## What I did
1. Explored the dataset and handled missing values.
2. Selected eight input features and prepared the training data.
3. Trained a multiclass Logistic Regression model.
4. Evaluated the model on held-out test data.
5. Built a Flask web interface and connected it to the trained model.

## Model results
- **Algorithm:** Logistic Regression
- **Features:** 8
- **Labeled records:** 4,981
- **Test samples:** 997
- **Test accuracy:** 83.15%
- **Macro F1-score:** 79.64%
- **Predicted classes:** Slight Injury, Serious Injury, Fatal injury

These results are from the original notebook run; they have not been independently validated on another dataset.

## Project files
- `Accident Saverity prediction (ml).ipynb` – data exploration, model training and evaluation
- `app.py` – Flask backend
- `templates/index.html` – web application interface
- `requirements.txt` – original Python dependencies
- `START_APP.bat` – optional Windows launcher
- `.gitignore` – excludes local files and model/data files

## Live demo and prediction API

- [Live web application](https://accident-severity-prediction-gamma.vercel.app/)
- [Prediction API documentation](https://accident-severity-prediction-gamma.vercel.app/api/predict)

The original trained model is configured privately on the server. The dataset was provided by my teacher, who confirmed permission to use it for this project. Its original source and redistribution license remain unverified, so I have not published the dataset or the serialized model file.

The Flask API accepts POST requests with a JSON object containing exactly eight named features. GET without parameters lists the feature names and accepted values. GET with all eight query parameters also performs a prediction. Invalid inputs return HTTP 400.

```python
import requests

url = "https://accident-severity-prediction-gamma.vercel.app/api/predict"
schema = requests.get(url).json()
inputs = {name: values[0] for name, values in schema["allowed_values"].items()}
print(requests.post(url, json=inputs).json())
```

## Running locally
I developed the project using Python 3.12. Install the dependencies in a compatible environment:

```bash
python -m pip install -r requirements.txt
```

The dataset (`road.csv`) and saved trained model (`model.pkl`) are **not included in this public repository** to keep the raw data and trained model private; the original source and redistribution license are unverified. With an authorized copy of `road.csv`, run the notebook to generate `model.pkl`, then start Flask:

```bash
python app.py
```

Open the local address printed by Flask (usually `http://127.0.0.1:5000/`). For local predictions, keep your own trusted `model.pkl` in the project folder.

## Limitations
This is an educational project for classifying recorded accidents, not forecasting future crashes. It must not be used for emergency, medical or road-safety decisions. I have not verified the dataset's provenance or how well the model generalizes to other data.

## Author
**Anuj Mourya**  
BCA (Artificial Intelligence and Machine Learning)  
Invertis University
