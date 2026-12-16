from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# Load only the trusted model created by our own notebook.
model_path = Path(__file__).with_name('model.pkl')
model_data = joblib.load(model_path) if model_path.is_file() else None
model = model_data['model'] if model_data else None
preprocessor = model_data['preprocessor'] if model_data else None

labels = {
    'Age_band_of_driver': 'Driver age',
    'Type_of_vehicle': 'Vehicle type',
    'Lanes_or_Medians': 'Lanes / medians',
    'Weather_conditions': 'Weather conditions',
    'Light_conditions': 'Light conditions',
    'Type_of_collision': 'Collision type',
    'Number_of_vehicles_involved': 'Number of vehicles involved',
    'Cause_of_accident': 'Reported cause of accident'
}

# Display a friendly order, while prediction uses the exact training order.
display_order = list(labels)
features = model_data['features'] if model_data else display_order
fields = []
choices = {}

for col in display_order:
    choices[col] = {str(value): value for value in (model_data['options'][col] if model_data else [])}
    fields.append({
        'name': col,
        'label': labels[col],
        'options': list(choices[col])
    })


def predict_severity(form):
    if model_data is None:
        raise ValueError("Model unavailable; prediction is disabled until redistribution rights are verified.")
    row = {}

    for col in features:
        value = form.get(col)
        if value not in choices[col]:
            raise ValueError('Please choose a valid option for ' + labels[col] + '.')
        row[col] = choices[col][value]

    # Use the same column order and fitted encoder as the notebook.
    input_data = pd.DataFrame([row], columns=features)
    encoded_input = preprocessor.transform(input_data)
    return model.predict(encoded_input)[0]


@app.route('/', methods=['GET', 'POST'])
def home():
    selected = {
        col: str(model_data['defaults'][col]) if model_data else ''
        for col in features
    }
    result = None
    error = None

    if request.method == 'POST':
        selected = {col: request.form.get(col, '') for col in features}
        try:
            result = predict_severity(selected)
        except ValueError as exc:
            error = str(exc)

    return render_template(
        'index.html',
        fields=fields,
        selected=selected,
        result=result,
        error=error,
        model_available=model_data is not None
    )


if __name__ == '__main__':
    app.run()
