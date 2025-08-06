from flask import Flask, render_template, redirect, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("knn_model1.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=['POST', 'GET'])
def Predict():
    if request.method == 'POST':
        pl = float(request.form.get('petal_length'))
        pw = float(request.form.get('petal_width'))
        sl = float(request.form.get('sepal_length'))
        sw = float(request.form.get('sepal_width'))

        test_data = np.array([pl, pw, sl, sw]).reshape(-1, 4)
        prediction = model.predict(test_data)
        if prediction[0] == 0:
            return jsonify({"prediction": "Iris Setosa"})
        elif prediction[0] == 1:
            return jsonify({"prediction": "Iris Versicolor"})
        else:
            return jsonify({"prediction": "Iris Virginica"})
        
    return render_template("index.html")



if __name__ == "__main__":
    app.run(debug=True)