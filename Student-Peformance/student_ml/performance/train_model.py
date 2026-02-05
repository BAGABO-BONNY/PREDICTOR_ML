import pandas as pd
import joblib
from os import path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def train():
    base_dir = path.dirname(path.dirname(path.abspath(__file__)))
    csv_path = path.join(base_dir, 'Student_Performance.csv')
    model_path = path.join(path.dirname(path.abspath(__file__)), 'model.pkl')
    
    if not path.exists(csv_path):
        print(f"Error: CSV file not found at {csv_path}")
        return

    df = pd.read_csv(csv_path)
    
    print(f"Successfully loaded {df.shape[0]} rows from {csv_path}")
    
    # Define features and target
    X = df.drop('Performance Index', axis=1)
    y = df['Performance Index']
    
    # Identify numerical and categorical features
    numerical_features = ['Hours Studied', 'Previous Scores', 'Sleep Hours', 'Sample Question Papers Practiced']
    categorical_features = ['Extracurricular Activities']
    
    # Create preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(drop='if_binary'), categorical_features)
        ])
    
    # Create the pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    ])
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print("Training the model...")
    pipeline.fit(X_train, y_train)
    
    print(f"Train R^2 score: {pipeline.score(X_train, y_train):.4f}")
    print(f"Test R^2 score : {pipeline.score(X_test, y_test):.4f}")
    
    joblib.dump(pipeline, model_path)
    print(f"Model pipeline saved as {model_path}")

if __name__ == "__main__":
    train()