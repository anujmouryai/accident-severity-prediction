from pathlib import Path
import base64
import io
import os
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024

# Load only the trusted model created by our own notebook.
model_path = Path(__file__).with_name('model.pkl')
# Keep the serialized model outside the public repository in production.
if model_path.is_file():
    model_data = joblib.load(model_path)
elif os.environ.get('ACCIDENT_MODEL_B64'):
    model_data = joblib.load(io.BytesIO(base64.b64decode(os.environ['ACCIDENT_MODEL_B64'], validate=True)))
else:
    model_data = None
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
        raise ValueError("Model unavailable; server configuration required.")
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


@app.route('/api/predict', methods=['GET', 'POST'])
def api_predict():
    # GET without parameters describes the API; GET with parameters and
    # POST with JSON both use the same validated prediction function.
    if request.method == 'GET' and not request.args:
        return jsonify({
            'endpoint': '/api/predict',
            'method': 'POST',
            'content_type': 'application/json',
            'model_available': model_data is not None,
            'required_features': features,
            'allowed_values': {c: list(choices[c]) for c in features}
        })
    if model_data is None:
        return jsonify(error='Model unavailable'), 503

    data = request.get_json(silent=True) if request.method == 'POST' else request.args.to_dict()
    if not isinstance(data, dict):
        return jsonify(error='Provide a JSON object with all eight features'), 400
    if set(data) != set(features):
        return jsonify(error='Exactly eight named features are required', required_features=features), 400
    if any(not isinstance(v, (str, int, float)) or isinstance(v, bool) for v in data.values()):
        return jsonify(error='Feature values must be strings or numbers'), 400
    try:
        result = predict_severity({key: str(value) for key, value in data.items()})
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    return jsonify(predicted_severity=str(result))


if __name__ == '__main__':
    app.run()
