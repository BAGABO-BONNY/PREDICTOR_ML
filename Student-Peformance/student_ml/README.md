# Student Performance Predictor

This project is a Django-based web application that predicts a student's **Performance Index** based on student habits and historical data. It uses a Machine Learning model (Random Forest) provided via a Scikit-Learn Pipeline.

## 🚀 Features

- **Standardized Prediction**: Uses a Scikit-Learn Pipeline with `StandardScaler` and `OneHotEncoder` for robust performance.
- **REST API**: Predict performance via a POST request to `/api/predict/`.
- **Web Interface**: A clean, interactive web page for manual predictions.
- **Input Validation**: Validates inputs based on realistic ranges (e.g., hours studied, sleep hours).

## 🛠️ Tech Stack

- **Backend**: Django, Django Rest Framework (DRF)
- **Machine Learning**: Scikit-Learn, Pandas, NumPy, Joblib
- **Database**: SQLite

## 📖 Installation & Setup

1. **Clone the repository** (if you haven't already).
2. **Navigate to the project directory**:
   ```powershell
   cd "C:\Users\user\Downloads\Student-Peformance\Student-Peformance\student_ml"
   ```
3. **Activate Environment**:
   ```powershell
   ..\..\venv\Scripts\activate
   ```
4. **Install Dependencies**:
   ```powershell
   pip install django djangorestframework pandas numpy scikit-learn joblib
   ```
5. **Run Migrations**:
   ```powershell
   python manage.py migrate
   ```

## 🧠 Training the Model

The project comes with a pre-trained model. To retrain it using the latest data:
```powershell
python -c "from performance.train_model import train; train()"
```

## 🏃 Running the Application

Start the development server:
```powershell
python manage.py runserver
```

Open your browser to:
- **Web App**: [http://127.0.0.1:8000/app/](http://127.0.0.1:8000/app/)
- **API Info**: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)

## 📡 API Usage

**Endpoint**: `POST /api/predict/`  
**Body** (JSON):
```json
{
  "hours_studied": 8,
  "previous_scores": 85,
  "extracurricular": true,
  "sleep_hours": 7,
  "sample_papers": 3
}
```
**Response**:
```json
{
  "predicted_performance_index": 72.45
}
```
