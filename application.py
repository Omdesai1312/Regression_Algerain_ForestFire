from flask import Flask, request, render_template


import pickle

app = Flask(__name__)

# Load model and scaler
ridge_model = pickle.load(open(r'C:\Data Analytics Bootcamp\Python\Machine_Learning\Supervised_Learning\Linear_Regression\ridge.pkl', 'rb'))
standard_scaler = pickle.load(open(r'C:\Data Analytics Bootcamp\Python\Machine_Learning\Supervised_Learning\Linear_Regression\scaler.pkl', 'rb'))

# Home page
@app.route('/')
def home():
    return render_template('home.html')

# Prediction route
@app.route('/predict', methods=['GET','POST'])
def predict_data():
    if request.method == 'POST':
        
        Temperature = float(request.form.get('Temperature'))
        RH = float(request.form.get("RH"))
        Ws = float(request.form.get("Ws"))
        Rain = float(request.form.get("Rain"))
        FFMC = float(request.form.get("FFMC"))
        DMC = float(request.form.get("DMC"))
        ISI = float(request.form.get("ISI"))
        Classes = float(request.form.get("Classes"))
        Region = float(request.form.get("Region"))
        new_data_Scaled=standard_scaler.transform([[Temperature,RH,Ws,Rain,FFMC,DMC,ISI,Classes,Region]])
        result = ridge_model.predict(new_data_Scaled) 
        return render_template('index.html',results=result[0])       
                
    else:
        return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
