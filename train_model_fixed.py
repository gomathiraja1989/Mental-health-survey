import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

class MentalHealthDataset(Dataset):
    def __init__(self, features, targets):
        self.features = torch.FloatTensor(features)
        self.targets = torch.FloatTensor(targets)
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]

class DepressionPredictor(nn.Module):
    def __init__(self, input_size):
        super(DepressionPredictor, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.network(x)

def load_and_analyze_data():
    """Load and analyze the mental health survey data"""
    print("Loading datasets...")
    
    # Load data
    train_df = pd.read_csv('data/train.csv')
    test_df = pd.read_csv('data/test.csv')
    
    print("=" * 50)
    print("DATASET ANALYSIS")
    print("=" * 50)
    print(f"Train dataset shape: {train_df.shape}")
    print(f"Test dataset shape: {test_df.shape}")
    
    # Display columns
    print(f"\nTrain columns: {list(train_df.columns)}")
    print(f"Test columns: {list(test_df.columns)}")
    
    # Find target variable
    target_col = None
    possible_targets = ['depression', 'Depression', 'target', 'label', 'class', 'PHQ9_depression', 'has_depression']
    
    for col in possible_targets:
        if col in train_df.columns:
            target_col = col
            break
    
    if target_col:
        print(f"\nTarget variable found: '{target_col}'")
        print(f"Target distribution in training data:")
        print(train_df[target_col].value_counts())
    else:
        print("\n⚠️ No clear target variable found. Using last column as target.")
        target_col = train_df.columns[-1]
        print(f"Using '{target_col}' as target variable")
    
    return train_df, test_df, target_col

def preprocess_data(train_df, test_df, target_col):
    """Preprocess the data ensuring consistent features"""
    print("\nPreprocessing data...")
    
    # Separate features and target for training data
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    
    # For test data, we don't have the target
    X_test = test_df
    
    print(f"Training features: {X_train.shape}")
    print(f"Test features: {X_test.shape}")
    
    # Handle missing values
    X_train = X_train.fillna(X_train.median(numeric_only=True))
    X_test = X_test.fillna(X_test.median(numeric_only=True))
    
    # Identify categorical and numerical columns
    categorical_cols = X_train.select_dtypes(include=['object']).columns
    numerical_cols = X_train.select_dtypes(include=[np.number]).columns
    
    print(f"Categorical columns: {list(categorical_cols)}")
    print(f"Numerical columns: {list(numerical_cols)}")
    
    # Initialize preprocessing objects
    scaler = StandardScaler()
    label_encoders = {}
    
    # Encode categorical variables
    for col in categorical_cols:
        le = LabelEncoder()
        X_train[col] = le.fit_transform(X_train[col].astype(str))
        # For test data, handle unseen categories
        X_test[col] = X_test[col].apply(lambda x: x if str(x) in le.classes_ else le.classes_[0])
        X_test[col] = le.transform(X_test[col].astype(str))
        label_encoders[col] = le
    
    # Scale numerical features
    if len(numerical_cols) > 0:
        X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
        X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])
    
    print(f"Final training features: {X_train.shape}")
    print(f"Final test features: {X_test.shape}")
    
    return X_train, X_test, y_train, scaler, label_encoders

def train_model():
    """Main training function"""
    print("🚀 Starting Mental Health Depression Prediction Model Training")
    print("=" * 70)
    
    # Load and analyze data
    train_df, test_df, target_col = load_and_analyze_data()
    
    # Preprocess data
    X_train, X_test, y_train, scaler, label_encoders = preprocess_data(train_df, test_df, target_col)
    
    # Split training data for validation
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    print(f"\n📊 Data Split Summary:")
    print(f"Training set: {X_train_split.shape}")
    print(f"Validation set: {X_val.shape}")
    print(f"Test set: {X_test.shape}")
    print(f"Input feature size: {X_train_split.shape[1]}")
    
    # Create datasets and dataloaders
    train_dataset = MentalHealthDataset(X_train_split.values, y_train_split.values)
    val_dataset = MentalHealthDataset(X_val.values, y_val.values)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Initialize model
    input_size = X_train_split.shape[1]
    model = DepressionPredictor(input_size)
    
    print(f"\n🧠 Model Architecture:")
    print(f"Input size: {input_size}")
    
    # Define loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop
    num_epochs = 100
    best_val_loss = float('inf')
    
    print(f"\n🎯 Starting training for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0
        for batch_features, batch_targets in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_features)
            loss = criterion(outputs.squeeze(), batch_targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_preds = []
        val_true = []
        with torch.no_grad():
            for batch_features, batch_targets in val_loader:
                outputs = model(batch_features)
                loss = criterion(outputs.squeeze(), batch_targets)
                val_loss += loss.item()
                
                preds = (outputs.squeeze() > 0.5).float()
                val_preds.extend(preds.numpy())
                val_true.extend(batch_targets.numpy())
        
        val_loss /= len(val_loader)
        train_loss /= len(train_loader)
        
        accuracy = accuracy_score(val_true, val_preds)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'depression_model.pth')
        
        if (epoch + 1) % 20 == 0:
            print(f'Epoch [{epoch+1:3d}/{num_epochs}] | '
                  f'Train Loss: {train_loss:.4f} | '
                  f'Val Loss: {val_loss:.4f} | '
                  f'Acc: {accuracy:.4f}')
    
    print(f"\n🏁 Training completed!")
    
    # Load best model for final evaluation
    model.load_state_dict(torch.load('depression_model.pth'))
    model.eval()
    
    # Final validation metrics
    val_preds = []
    val_true = []
    with torch.no_grad():
        for batch_features, batch_targets in val_loader:
            outputs = model(batch_features)
            preds = (outputs.squeeze() > 0.5).float()
            val_preds.extend(preds.numpy())
            val_true.extend(batch_targets.numpy())
    
    accuracy = accuracy_score(val_true, val_preds)
    precision = precision_score(val_true, val_preds, zero_division=0)
    recall = recall_score(val_true, val_preds, zero_division=0)
    f1 = f1_score(val_true, val_preds, zero_division=0)
    
    print(f"\n📈 Final Model Performance:")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    # Generate predictions for test set
    print(f"\n🔮 Generating predictions for test set...")
    test_features = torch.FloatTensor(X_test.values)
    with torch.no_grad():
        test_outputs = model(test_features)
        test_predictions = (test_outputs.squeeze() > 0.5).float().numpy()
        test_probabilities = test_outputs.squeeze().numpy()
    
    # Create submission file
    submission = pd.DataFrame({
        'id': test_df.index,
        'depression_probability': test_probabilities,
        'depression_prediction': test_predictions
    })
    submission.to_csv('submission.csv', index=False)
    print("✅ Submission file saved as 'submission.csv'")
    
    # Save preprocessing objects
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(label_encoders, 'label_encoders.pkl')
    
    # Save dataset information for Streamlit app
    dataset_info = {
        'input_size': input_size,
        'feature_names': list(X_train.columns),
        'categorical_columns': list(label_encoders.keys()),
        'target_column': target_col
    }
    joblib.dump(dataset_info, 'dataset_info.pkl')
    
    print(f"\n💾 Model and preprocessing objects saved!")
    print(f"Features used: {list(X_train.columns)}")
    print(f"Number of features: {input_size}")
    
    print(f"\n🎉 Training pipeline completed successfully!")
    print(f"📊 You can now run: streamlit run app.py")
    
    return model, scaler, label_encoders, dataset_info

if __name__ == "__main__":
    train_model()