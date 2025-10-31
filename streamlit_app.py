import streamlit as st
import numpy as np
import joblib

# --- Загружаем модель и скейлер ---
@st.cache_resource
def load_model_and_scaler():
    model = joblib.load('kmeans_model.joblib')
    scaler = joblib.load('scaler.joblib')
    return model, scaler

kmeans_model, scaler = load_model_and_scaler()

st.title("🏦 Сегментация клиентов банка")
st.write("Введите данные клиента, чтобы определить его сегмент. Все значения — числовые, в разумных пределах.")

# --- Поля ввода данных (17 признаков) ---
fields = {
    "BALANCE": (0.0, 50000.0),
    "BALANCE_FREQUENCY": (0.0, 1.0),
    "PURCHASES": (0.0, 20000.0),
    "ONEOFF_PURCHASES": (0.0, 10000.0),
    "INSTALLMENTS_PURCHASES": (0.0, 10000.0),
    "CASH_ADVANCE": (0.0, 20000.0),
    "PURCHASES_FREQUENCY": (0.0, 1.0),
    "ONEOFFPURCHASESFREQUENCY": (0.0, 1.0),
    "PURCHASESINSTALLMENTSFREQUENCY": (0.0, 1.0),
    "CASHADVANCEFREQUENCY": (0.0, 1.0),
    "CASHADVANCETRX": (0.0, 100.0),
    "PURCHASES_TRX": (0.0, 100.0),
    "CREDIT_LIMIT": (0.0, 30000.0),
    "PAYMENTS": (0.0, 20000.0),
    "MINIMUM_PAYMENTS": (0.0, 10000.0),
    "PRCFULLPAYMENT": (0.0, 1.0),
    "TENURE": (0.0, 12.0)
}

# --- Интерфейс без кнопок +/– ---
user_input = []
st.subheader("📊 Ввод данных клиента:")
for field, (min_val, max_val) in fields.items():
    value = st.text_input(
        f"{field} ({min_val} – {max_val})",
        placeholder=f"Введите число от {min_val} до {max_val}"
    )
    try:
        value = float(value)
    except ValueError:
        value = 0.0
    user_input.append(value)

# --- Кнопка предсказания ---
if st.button("🔍 Определить сегмент"):
    data = np.array([user_input])
    scaled = scaler.transform(data)
    cluster = kmeans_model.predict(scaled)[0]
    st.success(f"Клиент принадлежит к кластеру №{cluster}")

    cluster_info = {
    0: "🧾 Осторожные клиенты с низкой активностью (редко совершают покупки).",
    1: "💼 Активные пользователи с высоким балансом и регулярными покупками.",
    2: "💳 Клиенты, часто берущие авансы и пользующиеся кредитом."
}

    st.info(cluster_info.get(cluster, "Описание кластера отсутствует."))
