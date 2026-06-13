import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle
import os

# Set page configuration for a premium look
st.set_page_config(
    page_title="CardioPulse AI | Heart Disease Diagnostic Portal",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load resources using cached functions
@st.cache_resource
def load_models_and_metadata():
    dir_path = os.path.dirname(os.path.abspath(__file__))
    
    # Load columns list
    with open(os.path.join(dir_path, "columns.pkl"), "rb") as f:
        columns = pickle.load(f)
        
    # Load StandardScaler
    scaler = joblib.load(os.path.join(dir_path, "scaler.pkl"))
    
    # Load DecisionTreeClassifier
    model = joblib.load(os.path.join(dir_path, "DT_Heart.pkl"))
    
    return columns, scaler, model

try:
    COLUMNS, SCALER, MODEL = load_models_and_metadata()
    load_success = True
except Exception as e:
    load_success = False
    load_error = e

# Custom CSS for styling
custom_css = """
<style>
    /* Google Font Import */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    /* Global styles */
    .main .block-container {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Title and subheader styling */
    .main-title {
        font-weight: 800;
        font-size: 3rem;
        background: linear-gradient(135deg, #FF416C, #FF4B2B);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .main-subtitle {
        font-weight: 300;
        font-size: 1.2rem;
        color: #64748b;
        margin-bottom: 2rem;
    }
    
    /* Section containers (cards) */
    .card {
        background-color: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        backdrop-filter: blur(10px);
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
    }
    
    .light-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 15px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    
    /* Result styling */
    .result-healthy {
        background: linear-gradient(135deg, #10B981, #059669);
        color: white;
        border-radius: 16px;
        padding: 30px;
        text-align: center;
        box-shadow: 0 10px 25px -5px rgba(16, 185, 129, 0.4);
        margin-top: 20px;
    }
    
    .result-risk {
        background: linear-gradient(135deg, #EF4444, #DC2626);
        color: white;
        border-radius: 16px;
        padding: 30px;
        text-align: center;
        box-shadow: 0 10px 25px -5px rgba(239, 68, 68, 0.4);
        margin-top: 20px;
    }
    
    .result-header {
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 10px;
        letter-spacing: -0.5px;
    }
    
    .result-desc {
        font-size: 1.1rem;
        font-weight: 400;
        opacity: 0.95;
        max-width: 600px;
        margin: 0 auto 15px auto;
    }
    
    /* Input subheaders */
    .input-sec-title {
        font-weight: 600;
        font-size: 1.25rem;
        color: #FF4B2B;
        border-left: 4px solid #FF4B2B;
        padding-left: 10px;
        margin-bottom: 15px;
        margin-top: 10px;
    }
    
    /* Status Badge styling */
    .metric-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-top: 5px;
    }
    .badge-normal {
        background-color: #d1fae5;
        color: #065f46;
    }
    .badge-warning {
        background-color: #fef3c7;
        color: #92400e;
    }
    .badge-danger {
        background-color: #fee2e2;
        color: #991b1b;
    }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/833/833472.png", width=80)
    st.markdown("### CardioPulse AI")
    st.markdown("Utilizing advanced Decision Trees to assist clinicians and patients in evaluating cardiovascular disease risks.")
    st.markdown("---")
    
    if load_success:
        st.success("✅ Models & Scaler Loaded Successfully")
        st.caption("Using scikit-learn standard scaled pipeline.")
    else:
        st.error("❌ Failed to load models")
        if 'load_error' in locals():
            st.code(str(load_error))
            
    st.markdown("---")
    st.markdown("### 🧬 Healthy Metrics Guidelines")
    st.caption("• **Resting Blood Pressure**: < 120 mm Hg")
    st.caption("• **Serum Cholesterol**: < 200 mg/dl")
    st.caption("• **Fasting Blood Sugar**: < 100 mg/dl")
    st.caption("• **Max Heart Rate**: ~220 - age")

# Main Page Layout
st.markdown("<h1 class='main-title'>CardioPulse AI</h1>", unsafe_allow_html=True)
st.markdown("<p class='main-subtitle'>Advanced Predictive Analysis System for Cardiovascular Health Assessment</p>", unsafe_allow_html=True)

if not load_success:
    st.error("The ML application cannot start because the pickled model files could not be loaded. Please ensure `DT_Heart.pkl`, `scaler.pkl`, and `columns.pkl` are located in the application directory.")
    st.stop()

# Tabs
tab1, tab2, tab3 = st.tabs(["🏥 Patient Assessment", "📊 Analytics & Vitals Comparison", "📖 About the System"])

with tab1:
    st.markdown("### Patient Vitals & Clinical Observations Form")
    st.markdown("Please provide the patient's diagnostic credentials below. All clinical inputs are secure, fully confidential, and parsed instantly.")
    
    # We organize inputs in columns to look extremely polished
    with st.form("patient_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("<div class='input-sec-title'>Demographics</div>", unsafe_allow_html=True)
            age = st.slider("Patient Age (years)", min_value=1, max_value=120, value=45, step=1, help="Age of the patient in years.")
            sex_label = st.radio("Sex", ["Male", "Female"], index=0, help="Biological sex of the patient.")
            
            st.markdown("<br><div class='input-sec-title'>Advanced Indicators</div>", unsafe_allow_html=True)
            ca = st.slider("Major Vessels (0-4) Colored", min_value=0, max_value=4, value=0, step=1, help="Number of major vessels (0-4) colored by fluoroscopy.")
            thal_label = st.selectbox(
                "Thalassemia Status",
                ["Normal (0)", "Fixed Defect (1)", "Reversible Defect (2)", "Irreversible Defect/Asymptomatic (3)"],
                index=2,
                help="Thalassemia blood condition type."
            )
            
        with col2:
            st.markdown("<div class='input-sec-title'>Clinical Pressures</div>", unsafe_allow_html=True)
            trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=250, value=120, step=1, help="Resting blood pressure in mm Hg on admission to the hospital.")
            chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=200, step=1, help="Serum cholesterol level in mg/dl.")
            fbs_label = st.radio("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"], index=0, help="Is the patient's fasting blood sugar greater than 120 mg/dl?")
            
        with col3:
            st.markdown("<div class='input-sec-title'>Electrocardiogram & Heart Rate</div>", unsafe_allow_html=True)
            thalach = st.number_input("Maximum Heart Rate Achieved", min_value=50, max_value=250, value=150, step=1, help="Maximum heart rate (bpm) achieved during stress test.")
            exang_label = st.radio("Exercise Induced Angina", ["No", "Yes"], index=0, help="Chest pain brought on by exercise.")
            oldpeak = st.slider("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=0.0, step=0.1, help="ST depression induced by exercise relative to rest.")
            
        st.markdown("<div class='input-sec-title'>Diagnostic Classifications</div>", unsafe_allow_html=True)
        col1_sub, col2_sub = st.columns(2)
        with col1_sub:
            cp_label = st.selectbox(
                "Chest Pain (CP) Type",
                [
                    "Typical Angina (0) - Chest pain related to decreased blood flow",
                    "Atypical Angina (1) - Chest pain not related to heart condition",
                    "Non-Anginal Pain (2) - Sharp, brief pain not associated with food/exercise",
                    "Asymptomatic (3) - No apparent symptoms of chest pain"
                ],
                index=0,
                help="Category of chest discomfort described by patient."
            )
        with col2_sub:
            slope_label = st.selectbox(
                "Slope of peak exercise ST segment",
                [
                    "Upsloping (0) - Better prognosis, normal heart response",
                    "Flat (1) - Moderately abnormal heart response",
                    "Downsloping (2) - Significantly abnormal heart response"
                ],
                index=1,
                help="The slope of the peak exercise ST segment on an ECG."
            )
            
        restecg_label = st.selectbox(
            "Resting Electrocardiographic (RestECG) Results",
            [
                "Normal (0)",
                "ST-T wave abnormality (1) - T wave inversions and/or ST elevation/depression > 0.05 mV",
                "Left ventricular hypertrophy (2) - Probable or definite by Estes' criteria"
            ],
            index=0,
            help="Electrocardiographic findings at rest."
        )

        submit_btn = st.form_submit_button("Generate Heart Health Assessment", use_container_width=True)

    if submit_btn:
        # Convert user friendly labels back to encoded indices
        sex = 1.0 if sex_label == "Male" else 0.0
        fbs = 1.0 if fbs_label == "Yes" else 0.0
        exang = 1.0 if exang_label == "Yes" else 0.0
        
        # CP mapping
        if "Typical Angina (0)" in cp_label:
            cp = 0.0
        elif "Atypical Angina (1)" in cp_label:
            cp = 1.0
        elif "Non-Anginal Pain (2)" in cp_label:
            cp = 2.0
        else:
            cp = 3.0
            
        # Slope mapping
        if "Upsloping (0)" in slope_label:
            slope = 0.0
        elif "Flat (1)" in slope_label:
            slope = 1.0
        else:
            slope = 2.0
            
        # RestECG mapping
        if "Normal (0)" in restecg_label:
            restecg = 0.0
        elif "ST-T wave abnormality (1)" in restecg_label:
            restecg = 1.0
        else:
            restecg = 2.0
            
        # Thalassemia Status mapping
        if "Normal (0)" in thal_label:
            thal = 0.0
        elif "Fixed Defect (1)" in thal_label:
            thal = 1.0
        elif "Reversible Defect (2)" in thal_label:
            thal = 2.0
        else:
            thal = 3.0

        # Construct DataFrame to maintain column feature names & order
        # ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        input_data = pd.DataFrame([[
            float(age), float(sex), float(cp), float(trestbps), float(chol),
            float(fbs), float(restecg), float(thalach), float(exang),
            float(oldpeak), float(slope), float(ca), float(thal)
        ]], columns=COLUMNS)
        
        try:
            # Scale features
            scaled_input = SCALER.transform(input_data)
            
            # Predict
            prediction = MODEL.predict(scaled_input)[0]
            
            # Predict Proba
            # Target Encoding in Dataset: Class 0 = Heart Disease (High Risk), Class 1 = Healthy Control (Low Risk)
            if hasattr(MODEL, "predict_proba"):
                probabilities = MODEL.predict_proba(scaled_input)[0]
                prob_risk = probabilities[0]
                prob_healthy = probabilities[1]
            else:
                prob_risk = 1.0 if prediction == 0 else 0.0
                prob_healthy = 1.0 if prediction == 1 else 0.0
                
            # Storing session state for display in other tabs
            st.session_state['assessment_done'] = True
            st.session_state['input_data'] = input_data
            st.session_state['prediction'] = prediction
            st.session_state['prob_risk'] = prob_risk
            st.session_state['prob_healthy'] = prob_healthy
            
            st.markdown("---")
            st.markdown("## 📊 Assessment Output")
            
            # Glowing Diagnostic Cards
            # Class 0 corresponds to high coronary disease correlation
            if prediction == 0:
                st.markdown(f"""
                <div class='result-risk'>
                    <div class='result-header'>🚨 HIGH HEART DISEASE RISK INDICATED</div>
                    <div class='result-desc'>
                        The AI predictive model indicates clinical signs strongly correlating with coronary heart disease (Risk Probability: {prob_risk:.1%}).
                    </div>
                    <p style="font-size: 0.95rem; margin-top: 10px; border-top: 1px solid rgba(255,255,255,0.2); padding-top: 10px;">
                        <b>Clinical Note:</b> This system is an AI decision-support assistant. Please export these results and consult a cardiologist immediately for formal diagnostic testing (e.g. coronary angiogram, stress echo).
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='result-healthy'>
                    <div class='result-header'>💚 LOW HEART RISK PREDICTED</div>
                    <div class='result-desc'>
                        The AI predictive model indicates a low correlation with active heart disease indicators (Healthy Probability: {prob_healthy:.1%}).
                    </div>
                    <p style="font-size: 0.95rem; margin-top: 10px; border-top: 1px solid rgba(255,255,255,0.2); padding-top: 10px;">
                        <b>Clinical Note:</b> Patient metrics are generally within safety ranges. Encourage continuous cardiovascular exercise, low saturated-fat diets, and routine blood panels to preserve heart longevity.
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
        except Exception as ex:
            st.error(f"Failed to generate prediction: {ex}")
            st.caption("Please check input formats or package integrity.")

with tab2:
    st.markdown("### 📈 Comprehensive Analytics Panel")
    
    if 'assessment_done' not in st.session_state or not st.session_state['assessment_done']:
        st.info("💡 Please complete the assessment form in the first tab to view vitals analysis and model metrics here.")
    else:
        patient = st.session_state['input_data'].iloc[0]
        prediction = st.session_state['prediction']
        
        col1_an, col2_an = st.columns([1, 1])
        
        with col1_an:
            st.markdown("#### 🩺 Personal Vitals vs. Healthy Standards")
            
            # Blood Pressure Card
            bp_val = patient['trestbps']
            if bp_val < 120:
                bp_status = "<span class='metric-badge badge-normal'>Normal (< 120)</span>"
            elif bp_val <= 139:
                bp_status = "<span class='metric-badge badge-warning'>Pre-hypertension (120-139)</span>"
            else:
                bp_status = "<span class='metric-badge badge-danger'>Hypertension (≥ 140)</span>"
                
            st.markdown(f"""
            <div class='light-card'>
                <p style="margin: 0; color: #64748b; font-size: 0.9rem;">Resting Blood Pressure</p>
                <h3 style="margin: 2px 0 5px 0; color: #1e293b; font-weight:800;">{int(bp_val)} <span style="font-size:1rem; font-weight:400;">mm Hg</span></h3>
                {bp_status}
            </div>
            """, unsafe_allow_html=True)
            
            # Cholesterol Card
            chol_val = patient['chol']
            if chol_val < 200:
                chol_status = "<span class='metric-badge badge-normal'>Desirable (< 200)</span>"
            elif chol_val <= 239:
                chol_status = "<span class='metric-badge badge-warning'>Borderline High (200-239)</span>"
            else:
                chol_status = "<span class='metric-badge badge-danger'>High Risk (≥ 240)</span>"
                
            st.markdown(f"""
            <div class='light-card'>
                <p style="margin: 0; color: #64748b; font-size: 0.9rem;">Serum Cholesterol</p>
                <h3 style="margin: 2px 0 5px 0; color: #1e293b; font-weight:800;">{int(chol_val)} <span style="font-size:1rem; font-weight:400;">mg/dl</span></h3>
                {chol_status}
            </div>
            """, unsafe_allow_html=True)
            
            # Fasting Blood Sugar Card
            fbs_val = patient['fbs']
            fbs_status = (
                "<span class='metric-badge badge-danger'>Diabetes Indicator (FBS > 120)</span>"
                if fbs_val == 1.0 else
                "<span class='metric-badge badge-normal'>Normal Fasting Sugar (≤ 120)</span>"
            )
            st.markdown(f"""
            <div class='light-card'>
                <p style="margin: 0; color: #64748b; font-size: 0.9rem;">Fasting Blood Sugar</p>
                <h3 style="margin: 2px 0 5px 0; color: #1e293b; font-weight:800;">{"Elevated (>120)" if fbs_val == 1.0 else "Normal (≤120)"}</h3>
                {fbs_status}
            </div>
            """, unsafe_allow_html=True)
            
        with col2_an:
            st.markdown("#### 🔍 AI Model Diagnosis Indicators")
            
            # Heart Rate Card
            hr_val = patient['thalach']
            max_recommended_hr = 220 - patient['age']
            if hr_val > max_recommended_hr:
                hr_status = f"<span class='metric-badge badge-warning'>Above age-predicted max ({max_recommended_hr})</span>"
            else:
                hr_status = f"<span class='metric-badge badge-normal'>Within physiological limits (Max: {max_recommended_hr})</span>"
                
            st.markdown(f"""
            <div class='light-card'>
                <p style="margin: 0; color: #64748b; font-size: 0.9rem;">Maximum Heart Rate Achieved</p>
                <h3 style="margin: 2px 0 5px 0; color: #1e293b; font-weight:800;">{int(hr_val)} <span style="font-size:1rem; font-weight:400;">bpm</span></h3>
                {hr_status}
            </div>
            """, unsafe_allow_html=True)
            
            # Chest Pain Impact
            cp_idx = int(patient['cp'])
            cp_types = ["Typical Angina", "Atypical Angina", "Non-Anginal", "Asymptomatic"]
            cp_desc = cp_types[cp_idx]
            cp_danger = (
                "<span class='metric-badge badge-danger'>Strong Coronary Correlation</span>"
                if cp_idx in [0, 3] else
                "<span class='metric-badge badge-warning'>Moderate/Low Heart Correlation</span>"
            )
            st.markdown(f"""
            <div class='light-card'>
                <p style="margin: 0; color: #64748b; font-size: 0.9rem;">Reported Chest Pain Category</p>
                <h3 style="margin: 2px 0 5px 0; color: #1e293b; font-weight:800;">{cp_desc} ({cp_idx})</h3>
                {cp_danger}
            </div>
            """, unsafe_allow_html=True)
            
            # Major Vessels Colored
            vessels = int(patient['ca'])
            if vessels == 0:
                v_status = "<span class='metric-badge badge-normal'>Clear Fluoroscopy (0 vessels)</span>"
            elif vessels == 1:
                v_status = "<span class='metric-badge badge-warning'>Minor blockage/narrowing (1 vessel)</span>"
            else:
                v_status = "<span class='metric-badge badge-danger'>Significant blockage/narrowing (≥ 2 vessels)</span>"
            st.markdown(f"""
            <div class='light-card'>
                <p style="margin: 0; color: #64748b; font-size: 0.9rem;">Major Vessels Blocked (Fluoroscopy)</p>
                <h3 style="margin: 2px 0 5px 0; color: #1e293b; font-weight:800;">{vessels} <span style="font-size:1rem; font-weight:400;">vessels</span></h3>
                {v_status}
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("#### 🏷️ Feature Contributions to Decision Tree")
        st.markdown("Below is the structural layout of feature contributions based on the trained `DecisionTreeClassifier` parameters:")
        
        # Create interactive horizontal bar chart using Streamlit native charts
        if hasattr(MODEL, "feature_importances_"):
            importances = MODEL.feature_importances_
            feature_names = ['Age', 'Sex', 'Chest Pain Type (cp)', 'Resting Blood Pressure', 'Serum Cholesterol', 
                             'Fasting Blood Sugar', 'Resting ECG', 'Max Heart Rate Achieved', 'Exercise Angina', 
                             'ST Depression (oldpeak)', 'ST Slope', 'Major Vessels Blocked (ca)', 'Thalassemia (thal)']
            
            importance_df = pd.DataFrame({
                'Diagnostic Feature': feature_names,
                'Relative Decision Weight (%)': importances * 100
            }).sort_values(by='Relative Decision Weight (%)', ascending=True)
            
            st.bar_chart(
                importance_df, 
                x='Diagnostic Feature', 
                y='Relative Decision Weight (%)',
                horizontal=True,
                color='#FF4B2B'
            )
            
            st.caption("ℹ️ Features with higher Relative Decision Weight (%) were the most critical branching factors inside the Decision Tree model for separating cardiac patients from healthy controls.")

with tab3:
    st.markdown("### 📖 About CardioPulse AI & ML Architecture")
    
    col1_ab, col2_ab = st.columns([2, 1])
    
    with col1_ab:
        st.markdown("""
        #### 🤖 Machine Learning Pipeline Overview
        CardioPulse AI works by passing standardized clinical diagnostics into a supervised classifier. The backend flow executes the following process:
        
        1. **Feature Parsing**: Captures 13 standard clinical parameters related to patient physiology.
        2. **Standardization Pipeline**: Normalizes the values using a pre-fitted `StandardScaler` (`scaler.pkl`). This ensures numerical columns like resting blood pressure and serum cholesterol, which have vastly different ranges, are standard-scaled (mean=0, variance=1) matching the training set.
        3. **Decision Tree Classifier**: Passes the scaled array to a `DecisionTreeClassifier` (`DT_Heart.pkl`) which traverses hierarchical paths to categorize the input into binary risk targets:
           - **Class 0**: High Risk of Coronary Disease
           - **Class 1**: Low Risk / Healthy Control
        
        #### 🏥 What do the inputs mean?
        - **cp (Chest Pain Type)**: Angina is standard cardiac chest discomfort. Typical Angina means classic heart-related pain; asymptomatic describes situations where blockages exist without patient discomfort.
        - **trestbps**: High resting BP causes ventricular thickening, stressing cardiac walls.
        - **chol**: Excess low-density lipids deposit inside coronary arterial walls causing atherosclerosis.
        - **thalach**: Decreased peak cardiac rates during exertion suggest coronary ischemia or structural inefficiencies.
        - **oldpeak & slope**: Significant ST depression (ST-segment dip on ECG) during stress tests signifies inadequate ventricular blood perfusion under load.
        - **ca (Fluoroscopy)**: Major coronary artery counts that are visibly narrowed. Higher counts indicate severe multi-vessel arterial narrowing.
        - **thal**: Genetic blood condition (Thalassemia) related to blood flow perfusion profiles.
        """)
        
    with col2_ab:
        st.markdown("""
        <div class="light-card" style="border-left: 5px solid #FF4B2B;">
            <h4 style="margin-top:0; color:#1e293b;">⚠️ Important Clinical Disclaimer</h4>
            <p style="font-size: 0.9rem; color:#475569; line-height: 1.4;">
                This web platform serves as an <b>educational demonstration and decision support aid</b>. 
                It has not been reviewed or certified by the FDA, EMA, or any central medical registry.
            </p>
            <p style="font-size: 0.9rem; color:#475569; line-height: 1.4;">
                Algorithms can suffer from training bias and miss atypical cardiac indicators. Under no circumstances should the prediction model replace clinical judgement by a certified practitioner, medical history audits, or imaging (CT scans, coronary angiography, stress echocardiograms).
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.info("💻 Designed and developed using Python, Streamlit, and Scikit-Learn.")
