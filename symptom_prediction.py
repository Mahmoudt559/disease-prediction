import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import numpy as np
model = joblib.load('symptom_disease_model.pkl')
le = joblib.load(open("label_encoder.pkl", "rb"))
data=pd.read_csv('dataset.csv')
DataBeforEncoder=pd.read_csv('databeforeencoder.csv')
Symptom_severity=pd.read_csv('Symptom-severity.csv')
symptom_description = pd.read_csv('symptom_Description.csv')
symptom_precaution = pd.read_csv('symptom_precaution.csv')
modelsymptoms=[]
disease=set(data['Disease'].tolist())
Symptom_severity_dict={i:j for i,j in zip(Symptom_severity['Symptom'].tolist(),Symptom_severity['weight'].tolist())}
sorted_items = sorted(Symptom_severity_dict.items(), key=lambda item: item[1], reverse=True)
sorted_dict = dict(sorted_items)
ReplacmentDict={i:j for i,j in zip(reversed(sorted_dict.keys()),range(len(sorted_dict.keys())))}
def CPlot(feature1,feature2,delimeter,delimetervalue) : 
    global data
    fig, ax = plt.subplots(figsize=(10,6))
    plt.subplot(1,2,1)
    plt.title(delimetervalue)
    Data=data[data[delimeter]==delimetervalue]
    sns.countplot(x=feature1, data=Data,facecolor=(0, 0, 0, 0),linewidth=5,edgecolor=sns.color_palette("dark", 3))
    plt.subplot(1,2,2)
    if feature2 != None :
       plt.title(delimetervalue)
       Data=data[data[delimeter]==delimetervalue]
       sns.countplot(x=feature2, data=Data,facecolor=(0, 0, 0, 0),linewidth=5,edgecolor=sns.color_palette("dark", 3))
    st.pyplot(fig)
st.set_page_config(
    page_title="Disease_prediction",
    page_icon="🚀",
    layout="wide", 
    initial_sidebar_state="expanded"
)
with open("symptoms.txt", "r") as file:
    lines = file.readlines()
symptoms = [line.strip() for line in lines]
symptoms=set(symptoms)
st.title('Disease_prediction_app')
col1,col2 =st.columns([1,2])
with col1:
    st.subheader('Model_prediction')
    col3,col4=st.columns([1,1])
    with col3:
       modelsymptoms.append( st.selectbox('select Symptom1',symptoms))
       modelsymptoms.append( st.selectbox('select Symptom3',symptoms))
       modelsymptoms.append( st.selectbox('select Symptom5',symptoms))
    with col4:
       modelsymptoms.append( st.selectbox('select Symptom2',symptoms))
       modelsymptoms.append( st.selectbox('select Symptom4',symptoms))
       modelsymptoms.append( st.selectbox('select Symptom6',symptoms))
    btn=st.button('predict')
    if btn:
        s1 = ReplacmentDict[modelsymptoms[0]]
        s2 = ReplacmentDict[modelsymptoms[3]]
        s3 = ReplacmentDict[modelsymptoms[1]]
        s4 = ReplacmentDict[modelsymptoms[4]]
        s5 = ReplacmentDict[modelsymptoms[2]]
        s6 = ReplacmentDict[modelsymptoms[5]]
        symptoms = [s1, s2, s3, s4, s5, s6]  
        symptoms_array = np.array(symptoms).reshape(1, -1)

        prediction=model.predict(np.array(symptoms_array))
        pred_disease = le.inverse_transform([prediction])[0]
        st.success(f'prediction_Disease-> {pred_disease}')
        #######################################################3
        desc_row = symptom_description[symptom_description['Disease'] == pred_disease]
        if not desc_row.empty:
            description = desc_row['Description'].values[0]
            st.markdown("### 🧠 Disease Description")
            st.write(description)
        else:
            st.warning("⚠️ No description found for this disease.")

        # ------------------ Show Precautions ------------------
        prec_row = symptom_precaution[symptom_precaution['Disease'] == pred_disease]
        if not prec_row.empty:
            st.markdown("### 💊 Recommended Precautions")
            for i in range(1, 5):
                col = f'Precaution_{i}'
                if col in prec_row.columns and not pd.isna(prec_row[col].values[0]):
                    st.write(f"- {prec_row[col].values[0]}")
        else:
            st.warning("⚠️ No precautions found for this disease.")

with col2:
    st.subheader('Visualization')
    st.text('Choose disease to diplay common two Symptoms')
    diseaseinput=st.selectbox('Chosse the disease',disease)
    print(diseaseinput)
    CPlot('Symptom_1','Symptom_2','Disease',diseaseinput)
    st.text('Distribution of Disease')
    displypie=st.button('Display')
    if displypie:
         plt.figure(figsize=(10,6))
         fig= px.pie(values=DataBeforEncoder['Disease'].value_counts(),names=DataBeforEncoder['Disease'].value_counts().index)
         st.plotly_chart(fig)

    