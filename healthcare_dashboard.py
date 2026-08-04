# Imports
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib

# Page Configuration
st.set_page_config(page_title="Healthcare Analytics Dashboard",page_icon="🏥",
    layout="wide",initial_sidebar_state="expanded")  

df = pd.read_csv("merged_data.csv")

model = joblib.load("decision_tree_model.pkl")
scaler = joblib.load("scaler.pkl")
encoders = joblib.load("encoders.pkl")


# Sidebar Filters
st.sidebar.header("📊 Dashboard Filters")

gender_filter = st.sidebar.multiselect("Gender",options=sorted(df["Gender"].unique()),default=sorted(df["Gender"].unique()))

city_filter = st.sidebar.multiselect("City",options=sorted(df["City"].unique()),default=sorted(df["City"].unique()))

diagnosis_filter = st.sidebar.multiselect("Diagnosis",options=sorted(df["Diagnosis"].unique()),
                   default=sorted(df["Diagnosis"].unique()))

treatment_filter = st.sidebar.multiselect("Treatment Type",options=sorted(df["Treatment_Type"].unique()),
                   default=sorted(df["Treatment_Type"].unique()))

filtered_df = df[(df["Gender"].isin(gender_filter)) &(df["City"].isin(city_filter)) &
              (df["Diagnosis"].isin(diagnosis_filter)) &(df["Treatment_Type"].isin(treatment_filter))]


# Dashboard Header

st.title("🏥 Healthcare Analytics Dashboard")
st.write("Predicting patient recovery and analyzing hospital performance.")

# KPI SECTION
total_patients = filtered_df["Patient_ID"].nunique()

recovered = (filtered_df["Recovered"] == 1).sum()

not_recovered = (filtered_df["Recovered"] == 0).sum()

model_accuracy = 97.5



st.markdown("---")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(label="👥 Total Patients",value=total_patients,delta="100% of Patients")

with col2:
    st.metric(label="💚 Recovered",value=recovered,delta=f"{recovered/total_patients*100:.1f}% Recovery Rate")

with col3:
    st.metric(label="❤️ Not Recovered",value=not_recovered,delta=f"{not_recovered/total_patients*100:.1f}%")

with col4:
    st.metric(label="🎯 Model Accuracy",value=f"{model_accuracy:.2f}%",delta="Decision Tree")


# Clinical Analytics
col1, col2, col3 = st.columns(3)

with col1:

    status = pd.DataFrame({"Status": ["Recovered", "Not Recovered"],"Patients": [recovered, not_recovered]})

    fig = px.pie(status,values="Patients",names="Status",hole=0.6,color="Status",
        color_discrete_map={"Recovered": "#2ECC71","Not Recovered": "#E74C3C"})

    fig.update_layout(title="Recovered vs Not Recovered",template="plotly_dark",height=400)

    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar": False})

    
with col2:

    diagnosis_counts =filtered_df["Diagnosis"].value_counts()

    fig = px.bar(x=diagnosis_counts.index,y=diagnosis_counts.values,text=diagnosis_counts.values,
        labels={"x": "Diagnosis","y": "Patients"},title="Diagnosis Distribution")

    fig.update_layout(template="plotly_dark",height=450)

    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar": False})
    
with col3:

    st.subheader("Patient Age Distribution")

    fig = px.histogram(filtered_df,x="Age",nbins=10,color_discrete_sequence=["#00CC96"])

    fig.update_layout(template="plotly_dark",height=400,xaxis_title="Age",yaxis_title="Patients")

    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar": False})


# Doctor Performance
st.divider()
st.subheader("👨‍⚕️ Doctor Performance")

col1, col2 = st.columns(2)

with col1:

    doctor_counts = (filtered_df["Doctor_Name"].value_counts().sort_values(ascending=False))

    fig = px.bar(x=doctor_counts.index,y=doctor_counts.values,labels={"x": "Doctor","y": "Patients"},
        title="Patients Assigned to Each Doctor",color=doctor_counts.values,color_continuous_scale="Blues")

    fig.update_layout(template="plotly_dark",height=420,coloraxis_showscale=False)

    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar": False})
    

with col2:

    recovery = (filtered_df.groupby("Doctor_Name")["Recovered"].mean().sort_values(ascending=False) * 100)

    fig = px.bar(x=recovery.index,y=recovery.values,title="Recovery Rate by Doctor",labels={"x": "Doctor","y": "Recovery               Rate (%)"},color=recovery.values,color_continuous_scale="Greens")

    fig.update_layout(template="plotly_dark",height=420,coloraxis_showscale=False)

    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar": False})


# Financial Analytics    
st.divider()
st.subheader("💰 Financial Analytics")

col1, col2 = st.columns(2)

with col1:

    treatment_revenue = (filtered_df.groupby("Treatment_Type")["Amount"].sum().sort_values(ascending=False))

    fig = px.bar(x=treatment_revenue.index,y=treatment_revenue.values,title="Revenue by Treatment",
        labels={"x": "Treatment Type","y": "Total Amount"},color=treatment_revenue.values,color_continuous_scale="Oranges")

    st.plotly_chart(fig, use_container_width=True)

with col2:

    fig = px.histogram(filtered_df,x="Amount",nbins=15,title="Billing Distribution",color_discrete_sequence=["#F39C12"])

    fig.update_layout(template="plotly_dark",height=420,xaxis_title="Amount",yaxis_title="Number of Patients")

    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar": False})


# Machine Learning Insights
st.divider()
st.subheader("🤖 Machine Learning Insights")

col1, col2 = st.columns(2)

with col1:

    st.metric(label="Model Accuracy",value=f"{model_accuracy:.2f}%")

    st.progress(model_accuracy / 100)

    st.write("**Model:** Decision Tree")

with col2:

    summary = pd.DataFrame({"Status": ["Recovered", "Not Recovered"],"Patients": [recovered, not_recovered]})

    st.dataframe(summary,use_container_width=True,hide_index=True)



##Prediction Section
st.divider()
st.header("🤖 Patient Recovery Prediction")

## input form
with st.form("prediction_form"):

    age = st.number_input("Age", 1, 120, 30)

    gender = st.selectbox("Gender",encoders["Gender"].classes_)

    city = st.selectbox("City",encoders["City"].classes_)

    status = st.selectbox("Status",encoders["Status"].classes_)

    specialization = st.selectbox("Specialization",encoders["Specialization"].classes_)

    experience = st.number_input("Doctor Experience (Years)",0,50,10)

    diagnosis = st.selectbox("Diagnosis",encoders["Diagnosis"].classes_)

    severity = st.slider("Severity",min_value=int(df["Severity"].min()),max_value=int(df["Severity"].max()),
               value=int(df["Severity"].median()))

    treatment = st.selectbox("Treatment Type",encoders["Treatment_Type"].classes_)

    amount = st.number_input("Treatment Amount",min_value=0.0,value=500.0)

    payment = st.selectbox("Payment Method",encoders["Payment_Method"].classes_)

    paid = st.selectbox("Paid",[0, 1])

    predict = st.form_submit_button("🔮 Predict Recovery")


### making prediction
if predict:

    input_data = pd.DataFrame({
        "Age": [age],
        "Gender": [encoders["Gender"].transform([gender])[0]],
        "City": [encoders["City"].transform([city])[0]],
        "Status": [encoders["Status"].transform([status])[0]],
        "Specialization": [encoders["Specialization"].transform([specialization])[0]],
        "Experience_Years": [experience],
        "Diagnosis": [encoders["Diagnosis"].transform([diagnosis])[0]],
        "Severity": [severity],
        "Treatment_Type": [encoders["Treatment_Type"].transform([treatment])[0]],
        "Amount": [amount],
        "Payment_Method": [encoders["Payment_Method"].transform([payment])[0]],
        "Paid": [paid]})

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    probability = model.predict_proba(input_scaled)

    confidence = probability.max() * 100

    if prediction == 1:
        st.success("✅ Prediction: Patient is likely to Recover")
        st.balloons()

    else:
        st.error("❌ Prediction: Patient is unlikely to Recover")

    st.metric("Prediction Confidence",f"{confidence:.2f}%")

    # Show the patient's details
    st.subheader("📋 Patient Summary")

    summary = pd.DataFrame({"Feature": ["Age","Gender","City","Diagnosis","Severity","Treatment","Amount"],
                           "Value": [age,gender,city,diagnosis,severity,treatment,amount]})

    st.dataframe(summary,use_container_width=True,hide_index=True)




st.markdown("---")

st.caption(
    """
    🏥 **Healthcare Analytics Dashboard**

    Developed by **Odion Goodness**

    Built with **Python • Streamlit • Scikit-learn • Plotly**
    """
)