from flask import Flask, request, render_template
import joblib
import json
import pandas as pd

app = Flask(__name__)

model = joblib.load('model_xgboost.pkl')
scaler = joblib.load('scaler.pkl')
with open('model_columns.json', 'r') as f:
    model_columns = json.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        f = request.form
        input_dict = {col: 0 for col in model_columns}

        # Konversi Input
        input_dict['Tenure'] = float(f.get('Tenure', 0))
        input_dict['Complain'] = int(f.get('Complain', 0))
        input_dict['DaySinceLastOrder'] = float(f.get('DaySinceLastOrder', 0))
        input_dict['CashbackAmount'] = float(f.get('CashbackAmount', 0))
        input_dict['SatisfactionScore'] = int(f.get('SatisfactionScore', 3))
        input_dict['WarehouseToHome'] = float(f.get('WarehouseToHome', 0))
        input_dict['NumberOfAddress'] = int(f.get('NumberOfAddress', 1))
        input_dict['CityTier'] = int(f.get('CityTier', 1))

        # One-Hot Encoding
        if f.get('MaritalStatus') == 'Married': input_dict['MaritalStatus_Married'] = 1
        elif f.get('MaritalStatus') == 'Single': input_dict['MaritalStatus_Single'] = 1
        
        order_cat = f.get('PreferedOrderCat')
        if order_cat and order_cat != 'Fashion':
            cat_col = f"PreferedOrderCat_{order_cat}"
            if cat_col in input_dict: input_dict[cat_col] = 1

        # Prediksi
        df_input = pd.DataFrame([input_dict])[model_columns]
        df_scaled = scaler.transform(df_input)
        prob = model.predict_proba(df_scaled)[0][1]
        prediction = 1 if prob > 0.5 else 0

        # Analisis Risiko
        if prob < 0.3:
            risk_level, color, action = "LOW", "#27ae60", "Pertahankan layanan standar dan kirimkan newsletter bulanan."
        elif prob < 0.7:
            risk_level, color, action = "MEDIUM", "#f39c12", "Berikan promo cashback khusus atau diskon pada kategori favorit mereka."
        else:
            risk_level, color, action = "HIGH", "#e74c3c", "Segera hubungi melalui customer service atau berikan loyality reward besar."

        return render_template('report.html', 
                               prediction=prediction,
                               probability=round(prob * 100, 2),
                               not_probability=round((1-prob) * 100, 2),
                               risk_level=risk_level,
                               action=action,
                               color=color,
                               data=f)

    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == '__main__':
    app.run(debug=True, port=5050)