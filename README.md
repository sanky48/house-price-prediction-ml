# House Price Prediction

A machine learning project that estimates house prices using a Random Forest Regression model. The model is integrated into a Streamlit web application that allows users to enter property details and receive price predictions.

## Application Preview

<p align="center">
  <img src="Screenshot.png" width="700" alt="Home Page">
</p>

<p align="center">
  <img src="Screenshot1.png" width="700" alt="Prediction Page">
</p>

## Project Overview

The application predicts estimated house prices using property characteristics from the housing dataset.

### Input Features

- Area (sq. ft.)
- Bedrooms
- Bathrooms
- Number of floors
- Main road access
- Guestroom availability
- Basement availability
- Hot water heating
- Air conditioning
- Parking spaces
- Prime location
- Furnishing status

**Note:** Prime Location is represented by a yes/no input, not a specific city or locality.

## Key Features

- Interactive Streamlit interface
- House price prediction using a trained Random Forest model
- Estimated price displayed in Indian Rupees and lakhs
- Feature importance visualization
- Prediction history stored in a CSV log
- Admin panel for viewing prediction logs

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Model Details

- **Algorithm:** Random Forest Regressor
- **Problem Type:** Regression
- **Evaluation Metrics:** R² Score and Mean Absolute Error (MAE)
- **Model Persistence:** Joblib

The application loads the saved preprocessing and prediction pipeline from the `model` directory.

## Project Structure

```text
house-price-prediction-ml/
│
├── Data/
│   ├── Housing_rawdata.csv
│   └── cleaned_data.csv
│
├── model/
│   ├── column.pkl
│   ├── house_price_model.pkl
│   └── house_price_pipeline.pkl
│
├── images/
├── app.py
├── requirements.txt
├── Screenshot.png
└── Screenshot1.png
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/sanky48/house-price-prediction-ml.git
cd house-price-prediction-ml
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the admin password

Create `.streamlit/secrets.toml` and add:

```toml
ADMIN_PASSWORD = "your-private-password"
```

Keep this file private and do not upload it to GitHub.

### 6. Run the application

```bash
streamlit run app.py
```

## Limitations

- Predictions are estimates based on the patterns learned from the training dataset.
- The application does not accept specific city or locality names.
- Model performance depends on the training data and evaluation methodology.
- Feature importance describes the model's reliance on input features; it does not establish causation.

## Author

Sanket Ainapure
