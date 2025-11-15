import streamlit as st
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Model definition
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

@st.cache_resource
def load_model():
    """Load the trained model and preprocessing objects"""
    try:
        scaler = joblib.load('scaler.pkl')
        label_encoders = joblib.load('label_encoders.pkl')
        dataset_info = joblib.load('dataset_info.pkl')
        
        input_size = dataset_info['input_size']
        feature_names = dataset_info['feature_names']
        
        model = DepressionPredictor(input_size)
        model.load_state_dict(torch.load('depression_model.pth', map_location=torch.device('cpu')))
        model.eval()
        
        return model, scaler, label_encoders, feature_names
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None, None

def main():
    st.set_page_config(
        page_title="Depression Prediction App",
        page_icon="🧠",
        layout="wide"
    )
    
    st.title("🧠 Mental Health Depression Prediction")
    st.markdown("### Assess your depression risk based on various factors")
    
    # Load model
    model, scaler, label_encoders, feature_names = load_model()
    
    if model is None:
        st.error("Model not found! Please run the training script first.")
        return
    
    st.success(f"✅ Model loaded! Using {len(feature_names)} features")
    
    # Show features for debugging
    with st.expander("Model Information"):
        st.write("Features used:", feature_names)
    
    # Create input form
    st.subheader("📝 Provide Your Information")
    input_data = {}
    
    # Create inputs for each feature
    for i, feature in enumerate(feature_names):
        display_name = feature.replace('_', ' ').title()
        
        if feature in label_encoders:
            # Categorical feature
            options = list(label_encoders[feature].classes_)
            input_data[feature] = st.selectbox(display_name, options, key=f"cat_{i}")
        else:
            # Numerical feature  
            input_data[feature] = st.number_input(display_name, value=0.0, key=f"num_{i}")
    
    # Prediction
    if st.button("🔮 Predict Depression Risk", type="primary"):
        try:
            # Prepare input data
            input_values = []
            for feature in feature_names:
                value = input_data[feature]
                if feature in label_encoders:
                    # Encode categorical value
                    le = label_encoders[feature]
                    if value not in le.classes_:
                        value = le.classes_[0]
                    encoded_value = le.transform([value])[0]
                    input_values.append(encoded_value)
                else:
                    # Use numerical value directly
                    input_values.append(float(value))
            
            # Convert to numpy array and scale
            input_array = np.array([input_values])
            input_scaled = scaler.transform(input_array)
            
            # Convert to tensor and predict
            input_tensor = torch.FloatTensor(input_scaled)
            with torch.no_grad():
                prediction = model(input_tensor)
                probability = prediction.item()
            
            # Display results
            st.subheader("🎯 Prediction Results")
            st.write(f"**Depression Risk Probability:** {probability:.1%}")
            
            # Simple visualization
            fig, ax = plt.subplots(figsize=(10, 2))
            ax.barh([0], [probability], color='red', alpha=0.7, height=0.6)
            ax.set_xlim(0, 1)
            ax.set_yticks([])
            ax.set_xlabel('Risk Probability')
            ax.set_title(f'Depression Risk: {probability:.1%}')
            st.pyplot(fig)
            
            # Risk interpretation
            if probability < 0.3:
                st.success("✅ **LOW RISK** - Continue healthy habits")
            elif probability < 0.7:
                st.warning("⚠️ **MODERATE RISK** - Consider professional advice")
            else:
                st.error("🚨 **HIGH RISK** - Consult mental health professional")
                
        except Exception as e:
            st.error(f"Prediction error: {e}")

    # Disclaimer
    st.markdown("---")
    st.markdown("""
    **⚠️ Disclaimer**: Educational purposes only. Not medical advice.
    """)

if __name__ == "__main__":
    main()