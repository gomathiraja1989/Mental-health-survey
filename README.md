# 🧠 Mental Health Depression Prediction Project

## 📋 Project Overview
This project implements a deep learning model to predict depression risk based on mental health survey data. The solution includes data preprocessing, model training with PyTorch, and a Streamlit web application for real-time predictions.

## 🎯 Problem Statement
Predict whether an individual may experience depression based on demographic information, lifestyle choices, and medical history using deep learning techniques.

## 📊 Dataset
- **Source**: Mental Health Survey Data
- **Format**: CSV files (train.csv, test.csv, sample_submission.csv)
- **Features**: Demographic information, lifestyle factors, medical history, family history, sleep patterns, etc.
- **Target**: Binary classification (Depression/No Depression)

## 🛠️ Technical Stack
- **Deep Learning**: PyTorch
- **Web Framework**: Streamlit
- **Data Processing**: Pandas, NumPy, Scikit-learn
- **Visualization**: Matplotlib, Seaborn
- **Deployment**: Streamlit Cloud

## 📁 Project Structure
```bash
Mental-health-survey/

├── data/
│ ├── train.csv
│ ├── test.csv
│ └── sample_submission.csv

├── app.py
├── train_model.py
├── train_model_fixed.py
│
├── depression_model.pth # Trained model weights
├── scaler.pkl # Feature scaler
├── label_encoders.pkl # Label encoders
├── dataset_info.pkl # Dataset information
│
├── requirements.txt # Python dependencies
├── submission.csv # Prediction outputs
├── training_history.png # Training metrics visualization
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip (Python package manager)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/gomathiraja1989/Mental-health-survey
   cd gomathiraja1989/Mental-health-survey
   ```
2. **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```
3. **Train the Model**
    ```bash
    python train_model.py
    ```
4. **Start the Streamlit app**
    ```bash
    streamlit run app.py
    ```
## 📈 Model Performance Metrics
- **Accuracy:** Percentage of correct predictions

- **Precision:** Ability to correctly predict positive cases

- **Recall:** Ability to identify all actual positive cases

- **F1-Score:** Balance between precision and recall

- **Bias Evaluation:** Fairness across demographic groups

