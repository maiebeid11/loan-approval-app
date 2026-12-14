import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="توقع الموافقة على القرض", page_icon="🏦", layout="centered")

MODEL_PATH = "best_loan_model.pkl"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def add_financial_features(df: pd.DataFrame) -> pd.DataFrame:
    """نفس دالة الـ Feature Engineering اللي في الـ notebook بالظبط."""
    d = df.copy()
    app_inc = pd.to_numeric(d["ApplicantIncome"], errors="coerce").fillna(0)
    coapp_inc = pd.to_numeric(d["CoapplicantIncome"], errors="coerce").fillna(0)
    loan_amt = pd.to_numeric(d["LoanAmount"], errors="coerce")
    d["Total_Income"] = app_inc + coapp_inc
    d["Loan_to_Income"] = loan_amt / (d["Total_Income"] + 1.0)
    return d


st.title("🏦 توقع الموافقة على القرض")
st.caption("املا بيانات العميل واضغط على الزر عشان تعرف احتمال الموافقة.")

try:
    model = load_model()
except FileNotFoundError:
    st.error(f"ملف الموديل `{MODEL_PATH}` مش موجود. حطه في نفس فولدر app.py.")
    st.stop()

with st.form("loan_form"):
    c1, c2 = st.columns(2)
    with c1:
        gender = st.selectbox("النوع (Gender)", ["Male", "Female"])
        married = st.selectbox("متزوج؟ (Married)", ["Yes", "No"])
        dependents = st.selectbox("عدد المعالين (Dependents)", [0, 1, 2, 3], help="3 تعني 3 أو أكتر")
        education = st.selectbox("التعليم (Education)", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("شغل حر؟ (Self_Employed)", ["No", "Yes"])
        property_area = st.selectbox("منطقة العقار (Property_Area)", ["Urban", "Semiurban", "Rural"])
    with c2:
        applicant_income = st.number_input("دخل المتقدم (ApplicantIncome)", min_value=0, value=5000, step=100)
        coapplicant_income = st.number_input("دخل المشارك (CoapplicantIncome)", min_value=0.0, value=0.0, step=100.0)
        loan_amount = st.number_input("مبلغ القرض بالآلاف (LoanAmount)", min_value=1.0, value=130.0, step=5.0)
        loan_term = st.selectbox(
            "مدة القرض بالشهور (Loan_Amount_Term)",
            [12, 36, 60, 84, 120, 180, 240, 300, 360, 480],
            index=8,
        )
        credit_history = st.selectbox(
            "التاريخ الائتماني (Credit_History)",
            [1.0, 0.0],
            format_func=lambda v: "سليم (1)" if v == 1.0 else "غير سليم (0)",
        )
    submitted = st.form_submit_button("🔮 توقع", use_container_width=True)

if submitted:
    row = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area,
    }])
    row = add_financial_features(row)

    prob = float(model.predict_proba(row)[0, 1])
    pred = int(model.predict(row)[0])

    st.divider()
    if pred == 1:
        st.success("✅ متوقع الموافقة على القرض")
    else:
        st.error("❌ متوقع رفض القرض")
    st.metric("احتمال الموافقة", f"{prob:.1%}")
    st.progress(min(max(prob, 0.0), 1.0))
    st.caption("النتيجة تقدير إحصائي من موديل تعليمي وليست قرارًا نهائيًا.")
