# STREAMLIT DEMO
# Skin Cancer Detection

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Load model ---
@st.cache_resource
def load_models():
    svm_binary = joblib.load('models/svm_binary.pkl')
    svm_multi  = joblib.load('models/svm_multi.pkl')
    scaler     = joblib.load('models/scaler.pkl')
    return svm_binary, svm_multi, scaler

svm_binary, svm_multi, scaler = load_models()

# --- Mapping ---
dx_dict = {
    0: 'Actinic keratoses',
    1: 'Basal cell carcinoma',
    2: 'Benign keratosis',
    3: 'Dermatofibroma',
    4: 'Melanocytic nevi',
    5: 'Melanoma',
    6: 'Vascular lesions'
}

localization_list = [
    'abdomen', 'acral', 'back', 'chest', 'ear',
    'face', 'foot', 'genital', 'hand', 'lower extremity',
    'neck', 'scalp', 'trunk', 'unknown', 'upper extremity'
]


# GIAO DIỆN


st.set_page_config(
    page_title="Skin Cancer Detection",
    layout="centered"
)

st.title("Skin Cancer Detection")
st.markdown("Dự đoán ung thư da dựa trên thông tin bệnh nhân")
st.divider()

# --- Input ---
st.subheader("Nhập thông tin bệnh nhân")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Tuổi", min_value=0, max_value=100, value=45)
    sex = st.selectbox("Giới tính", ["male", "female"])

with col2:
    localization = st.selectbox("Vị trí tổn thương", localization_list)
    mode = st.radio("Chế độ phân loại", ["Binary (Lành/Ác tính)", "Multi-class (7 loại)"])

st.divider()

# --- Predict ---
if st.button("Dự đoán", use_container_width=True):

    # Encode input
    sex_encoded          = 1 if sex == "male" else 0
    localization_encoded = localization_list.index(localization)

    # Tạo dataframe
    input_df = pd.DataFrame({
        'age'                  : [age],
        'sex_encoded'          : [sex_encoded],
        'localization_encoded' : [localization_encoded]
    })

    # Scale
    input_scaled = scaler.transform(input_df)

    # Predict
    if mode == "Binary (Lành/Ác tính)":
        result = svm_binary.predict(input_scaled)[0]

        if result == 1:
            st.error("Kết quả: **Ác tính** — Nên đến gặp bác sĩ ngay!")
        else:
            st.success("Kết quả: **Lành tính** — Không phát hiện dấu hiệu ác tính.")

    else:
        result = svm_multi.predict(input_scaled)[0]
        diagnosis = dx_dict.get(result, "Không xác định")

        st.info(f"Kết quả: **{diagnosis}**")

    # Hiển thị thông tin đã nhập
    st.divider()
    st.subheader("Thông tin đã nhập")
    st.dataframe(input_df.rename(columns={
        'age'                  : 'Tuổi',
        'sex_encoded'          : 'Giới tính (encoded)',
        'localization_encoded' : 'Vị trí (encoded)'
    }))