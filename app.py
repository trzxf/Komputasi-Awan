from flask import Flask, render_template, request
import pickle
import pandas as pd

# Inisialisasi aplikasi Flask
app = Flask(__name__)

# Load model dan scaler
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

# Daftar model yang digunakan (sesuai instruksi dosen)
model_names = ['Decision Tree', 'SVC']

# Halaman utama
@app.route('/')
def index():
    return render_template('index.html', model_names=model_names)

# Halaman prediksi (POST dari form)
@app.route('/predict', methods=['POST'])
def predict():
    # Ambil model yang dipilih user
    selected_model = request.form['model']

    # Ambil semua input dari form HTML
    data = {
        'Pregnancies': int(request.form['pregnancies']),
        'Glucose': int(request.form['glucose']),
        'BloodPressure': int(request.form['blood_pressure']),
        'SkinThickness': int(request.form['skin_thickness']),
        'Insulin': int(request.form['insulin']),
        'BMI': float(request.form['bmi']),
        'DiabetesPedigreeFunction': float(request.form['diabetes_pedigree']),
        'Age': int(request.form['age'])
    }

    # Konversi ke DataFrame agar sesuai format model
    input_data = pd.DataFrame(data, index=[0])

    # Normalisasi data dengan scaler
    input_data_scaled = scaler.transform(input_data)

    # Ambil model yang dipilih dari list model_names
    selected_model_idx = model_names.index(selected_model)
    selected_model_obj = model[selected_model_idx]

    # Prediksi menggunakan model yang dipilih
    prediction = selected_model_obj.predict(input_data_scaled)

    # Ubah hasil prediksi menjadi teks yang mudah dibaca
    if prediction == 1 or prediction == [1]:
        prediction = 'Diabetic'
    else:
        prediction = 'Non-Diabetic'

    # Kirim hasil ke halaman HTML
    return render_template(
        "index.html",
        model_names=model_names,
        prediction=prediction
    )

# Jalankan aplikasi Flask
if __name__ == '__main__':
    app.run(debug=True)
