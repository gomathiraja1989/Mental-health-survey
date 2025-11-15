import pandas as pd
import joblib

try:
    # Load the datasets to see actual feature names
    train_df = pd.read_csv('data/train.csv')
    test_df = pd.read_csv('data/test.csv')
    
    print("=== ACTUAL DATASET FEATURES ===")
    print("Train dataset columns:", list(train_df.columns))
    print("Test dataset columns:", list(test_df.columns))
    
    # Load the saved preprocessing info
    dataset_info = joblib.load('dataset_info.pkl')
    print("\n=== SAVED DATASET INFO ===")
    print("Feature names used in model:", dataset_info['feature_names'])
    print("Categorical columns:", dataset_info['categorical_columns'])
    
    # Load label encoders
    label_encoders = joblib.load('label_encoders.pkl')
    print("\n=== LABEL ENCODERS ===")
    for col, encoder in label_encoders.items():
        print(f"{col}: {list(encoder.classes_)}")
        
except Exception as e:
    print(f"Error: {e}")