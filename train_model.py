import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
import os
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
        print(f"Target ratio: {train_df[target_col].mean():.3f}")
    else:
        print("\n⚠️  No clear target variable found. Please check your dataset.")
        print("Available columns in train:", list(train_df.columns))
        # Use the last column as target (common in many datasets)
        target_col = train_df.columns[-1]
        print(f"Using '{target_col}' as target variable")
    
    return train_df, test_df, target_col

def preprocess_features(df, target_col=None, is_training=True, scaler=None, label_encoders=None):
    """Preprocess features for the model"""
    print(f"\nPreprocessing features (training: {is_training})...")
    
    df_processed = df.copy()
    
    # Separate features and target
    if is_training and target_col:
        y = df_processed[target_col]
        X = df_processed.drop(columns=[target_col])
    else:
        X = df_processed
        y = None
    
    print(f"Features shape: {X.shape}")
    
    # Handle missing values
    print("Handling missing values...")
    missing_values = X.isnull().sum()
    if missing_values.sum() > 0:
        print(f"Missing values found: {missing_values[missing_values > 0]}")
        # Fill numerical with median, categorical with mode
        for col in X.columns:
            if X[col].dtype in ['int64', 'float64']:
                X[col] = X[col].fillna(X[col].median())
            else:
                X[col] = X[col].fillna(X[col].mode()[0] if len(X[col].mode()) > 0 else 'Unknown')
    else:
        print("No missing values found.")
    
    # Identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=['object']).columns
    numerical_cols = X.select_dtypes(include=[np.number]).columns
    
    print(f"Categorical columns ({len(categorical_cols)}): {list(categorical_cols)}")
    print(f"Numerical columns ({len(numerical_cols)}): {list(numerical_cols)}")
    
    # Initialize encoders and scaler if training
    if is_training:
        label_encoders = {}
        scaler = StandardScaler()
    
    # Encode categorical variables
    print("Encoding categorical variables...")
    for col in categorical_cols:
        if is_training:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le
            print(f"  {col}: {len(le.classes_)} categories → {list(le.classes_)}")
        else:
            le = label_encoders.get(col)
            if le:
                # Handle unseen categories
                X[col] = X[col].apply(lambda x: x if str(x) in le.classes_ else le.classes_[0])
                X[col] = le.transform(X[col].astype(str))
    
    # Scale numerical features
    print("Scaling numerical features...")
    if len(numerical_cols) > 0:
        if is_training:
            X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
        else:
            X[numerical_cols] = scaler.transform(X[numerical_cols])
    
    print(f"Final processed features shape: {X.shape}")
    
    return X, y, scaler, label_encoders

def plot_training_history(train_losses, val_losses, accuracies, f1_scores):
    """Plot training history"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss plot
    ax1.plot(train_losses, label='Training Loss')
    ax1.plot(val_losses, label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy plot
    ax2.plot(accuracies, label='Accuracy', color='green')
    ax2.set_title('Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    # F1-Score plot
    ax3.plot(f1_scores, label='F1-Score', color='red')
    ax3.set_title('Validation F1-Score')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('F1-Score')
    ax3.legend()
    ax3.grid(True)
    
    # Combined metrics
    ax4.plot(accuracies, label='Accuracy', color='green')
    ax4.plot(f1_scores, label='F1-Score', color='red')
    ax4.set_title('Validation Metrics')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Score')
    ax4.legend()
    ax4.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

def evaluate_model(model, dataloader, criterion):
    """Evaluate model on validation/test set"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for features, targets in dataloader:
            outputs = model(features)
            loss = criterion(outputs.squeeze(), targets)
            total_loss += loss.item()
            
            preds = (outputs.squeeze() > 0.5).float()
            all_preds.extend(preds.numpy())
            all_targets.extend(targets.numpy())
    
    # Calculate metrics
    accuracy = accuracy_score(all_targets, all_preds)
    precision = precision_score(all_targets, all_preds, zero_division=0)
    recall = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    
    return total_loss / len(dataloader), accuracy, precision, recall, f1, all_preds, all_targets

def plot_confusion_matrix(y_true, y_pred, labels=['No Depression', 'Depression']):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

def train_model():
    """Main training function"""
    print("🚀 Starting Mental Health Depression Prediction Model Training")
    print("=" * 70)
    
    # Load and analyze data
    train_df, test_df, target_col = load_and_analyze_data()
    
    # Preprocess training data
    X_train, y_train, scaler, label_encoders = preprocess_features(
        train_df, target_col=target_col, is_training=True
    )
    
    # Preprocess test data
    X_test, _, _, _ = preprocess_features(
        test_df, is_training=False, scaler=scaler, label_encoders=label_encoders
    )
    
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
    print(f"Model: {model}")
    
    # Define loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=0.5)
    
    # Training loop
    num_epochs = 50
    train_losses = []
    val_losses = []
    accuracies = []
    f1_scores = []
    best_val_loss = float('inf')
    patience = 20
    patience_counter = 0
    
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
        val_loss, accuracy, precision, recall, f1, _, _ = evaluate_model(model, val_loader, criterion)
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Store metrics
        train_losses.append(train_loss / len(train_loader))
        val_losses.append(val_loss)
        accuracies.append(accuracy)
        f1_scores.append(f1)
        
        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), 'depression_model.pth')
            print(f"✅ New best model saved at epoch {epoch+1} with val_loss: {val_loss:.4f}")
        else:
            patience_counter += 1
        
        # Print progress
        if (epoch + 1) % 10 == 0 or epoch == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f'Epoch [{epoch+1:3d}/{num_epochs}] | '
                  f'Train Loss: {train_losses[-1]:.4f} | '
                  f'Val Loss: {val_loss:.4f} | '
                  f'Acc: {accuracy:.4f} | '
                  f'F1: {f1:.4f} | '
                  f'LR: {current_lr:.6f}')
        
        # Early stopping
        if patience_counter >= patience:
            print(f"🛑 Early stopping at epoch {epoch+1}")
            break
    
    print(f"\n🏁 Training completed after {epoch + 1} epochs")
    
    # Plot training history
    plot_training_history(train_losses, val_losses, accuracies, f1_scores)
    
    # Load best model for final evaluation
    model.load_state_dict(torch.load('depression_model.pth'))
    model.eval()
    
    # Final validation metrics
    print(f"\n📈 Final Model Evaluation on Validation Set:")
    val_loss, accuracy, precision, recall, f1, val_preds, val_true = evaluate_model(model, val_loader, criterion)
    
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"Loss:      {val_loss:.4f}")
    
    # Plot confusion matrix
    plot_confusion_matrix(val_true, val_preds)
    
    # Classification report
    print(f"\n📋 Classification Report:")
    print(classification_report(val_true, val_preds, target_names=['No Depression', 'Depression']))
    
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
    
    # Save preprocessing objects and dataset info
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(label_encoders, 'label_encoders.pkl')
    
    # Save dataset information for Streamlit app
    dataset_info = {
        'input_size': input_size,
        'feature_names': list(X_train.columns),
        'categorical_columns': list(label_encoders.keys()),
        'target_column': target_col,
        'numerical_columns': list(X_train.select_dtypes(include=[np.number]).columns)
    }
    joblib.dump(dataset_info, 'dataset_info.pkl')
    
    print(f"\n💾 Model and preprocessing objects saved:")
    print(f"   - depression_model.pth (model weights)")
    print(f"   - scaler.pkl (feature scaler)")
    print(f"   - label_encoders.pkl (label encoders)")
    print(f"   - dataset_info.pkl (dataset information)")
    
    print(f"\n🎉 Training pipeline completed successfully!")
    print(f"📊 You can now run: streamlit run app.py")
    
    return model, scaler, label_encoders, dataset_info

if __name__ == "__main__":
    # Check if data directory exists
    if not os.path.exists('data'):
        print("❌ Error: 'data' directory not found!")
        print("Please ensure your CSV files are in a 'data' folder:")
        print("  - data/train.csv")
        print("  - data/test.csv")
        print("  - data/sample_submission.csv")
        exit(1)
    
    # Check if required files exist
    required_files = ['data/train.csv', 'data/test.csv']
    for file in required_files:
        if not os.path.exists(file):
            print(f"❌ Error: {file} not found!")
            exit(1)
    
    try:
        model, scaler, label_encoders, dataset_info = train_model()
    except Exception as e:
        print(f"❌ Error during training: {e}")
        import traceback
        traceback.print_exc()