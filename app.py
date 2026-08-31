"""
Зээлийн оноо тооцоолох веб хуудас (Streamlit).

Ажиллах дараалал:
  1. train_model.py-с гарсан "model_bundle.joblib" файлыг ачаална
     (загвар, хөрвүүлэлтийн зураглал, үнэлгээний үзүүлэлтүүд бүгд
     нэг файлд хадгалагдсан байгаа)
  2. Загварын нарийвчлалыг (дунджаар хэдэн оноогоор андуурдаг, оноог
     хэр сайн тайлбарлаж чадаж байгааг) дэлгэцэнд харуулна
  3. Хэрэглэгч хүний мэдээллийг маягтаар оруулна
  4. "Тооцоолох" товч дарахад загвар зээлийн оноог таамаглаж,
     онооноос хамааруулан "Зөвшөөрөх / Нягтлах / Татгалзах" шийдвэрийг
     гаргаж харуулна

Ажиллуулах команд:  streamlit run app.py
"""

import joblib
import pandas as pd
import streamlit as st

from train_model import (
    COLLATERAL_MAP,
    EDUCATION_MAP,
    JOB_TYPES,
    MODEL_PATH,
)

st.set_page_config(page_title="Зээлийн оноо тооцоолуур", page_icon="💳", layout="wide")


# ---------------------------------------------------------------------------
# Загварыг ачаалах (кэшилж нэг л удаа ачаална, дахин дахин ачаалахгүй)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model_bundle():
    return joblib.load(MODEL_PATH)


bundle = load_model_bundle()
model = bundle["model"]
feature_columns = bundle["feature_columns"]
metrics = bundle["metrics"]
clean_stats = bundle["clean_stats"]
feature_importances = bundle["feature_importances"]
score_min = bundle["score_min"]
score_max = bundle["score_max"]

# Шинжүүдийн техник нэрийг хэрэглэгчид ойлгомжтой Монгол нэршил рүү хөрвүүлнэ
FEATURE_LABELS = {
    "Нас": "Нас",
    "Боловсрол_код": "Боловсрол",
    "Ажилласан жил": "Ажилласан жил",
    "Сарын орлого": "Сарын орлого",
    "Зээлийн үлдэгдэл": "Зээлийн үлдэгдэл",
    "Өр орлогын харьцаа": "Өр/орлогын харьцаа",
    "Хугацаа хэтрүүлсэн тоо": "Хугацаа хэтрүүлсэн тоо",
    "Идэвхтэй зээлийн тоо": "Идэвхтэй зээлийн тоо",
    "Зээлийн түүх сараар": "Зээлийн түүхийн урт (сар)",
    "Барьцаатай эсэх": "Барьцаа хөрөнгөтэй эсэх",
}
for job in JOB_TYPES:
    FEATURE_LABELS[f"ажил_{job}"] = f"Ажлын төрөл: {job}"


st.title("💳 Зээлийн оноо тооцоолуур")
st.caption(
    "Хүний мэдээллийг оруулж, машин сургалтын загвараар зээлийн оноог "
    "таамаглан, зөвшөөрөх эсэхийг шийдвэрлэх туслах систем."
)

# ---------------------------------------------------------------------------
# Загварын нарийвчлалын мэдээлэл
# ---------------------------------------------------------------------------
st.subheader("📊 Загварын нарийвчлал")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric(
        "Дундаж алдаа (MAE)",
        f"± {metrics['mae']:.1f} оноо",
        help="Загвар тест дата дээр дунджаар хэдэн оноогоор андуурдаг вэ. "
        "Жишээ нь ±22 гэдэг нь бодит оноотой харьцуулахад дунджаар "
        "22 оноогоор л зөрдөг гэсэн үг.",
    )
with col2:
    st.metric(
        "Тайлбарлах чадвар (R²)",
        f"{metrics['r2']:.1%}",
        help="Оноон дахь хэлбэлзлийн хэдэн хувийг загвар тайлбарлаж "
        "чадаж байгааг харуулна. 100%-д ойртох тусам загвар илүү сайн "
        "тайлбарлаж байна гэсэн үг.",
    )
with col3:
    st.metric(
        "Сургалтад ашигласан мөр",
        f"{metrics['n_train']} / {metrics['n_train'] + metrics['n_test']}",
        help="Нийт өгөгдлөөс хэдэн мөрийг сургалтад, хэдийг нь "
        "нарийвчлал шалгахад (тест) ашигласан.",
    )

with st.expander("🧹 Өгөгдөл цэвэрлэлтийн тайлан"):
    st.write(
        "Загварыг сургахаас өмнө дараах алдаатай өгөгдлүүдийг олж, "
        "медиан (дундаж) утгаар нөхөж цэвэрлэсэн:"
    )
    st.markdown(
        f"- Нас 150-аас дээш байсан **{clean_stats['Нас алдаатай мөрийн тоо']}** мөр\n"
        f"- Сарын орлого 0 буюу хоосон байсан **{clean_stats['Орлого алдаатай мөрийн тоо']}** мөр "
        "(ажлын төрлөөр бүлэглэсэн медианаар нөхсөн)\n"
        f"- Өр/орлогын харьцаа сөрөг утгатай байсан **{clean_stats['Харьцаа алдаатай мөрийн тоо']}** мөр"
    )

with st.expander("🔍 Аль хүчин зүйл онооны хамгийн их нөлөөтэй вэ"):
    top_n = 8
    importance_df = pd.DataFrame(
        [(FEATURE_LABELS.get(name, name), value) for name, value in feature_importances[:top_n]],
        columns=["Хүчин зүйл", "Нөлөөллийн хэмжээ"],
    ).set_index("Хүчин зүйл")
    st.bar_chart(importance_df)

st.divider()

# ---------------------------------------------------------------------------
# Оруулах мэдээллийн маягт
# ---------------------------------------------------------------------------
st.subheader("📝 Хүний мэдээлэл оруулах")

with st.form("credit_score_form"):
    left, right = st.columns(2)

    with left:
        age = st.number_input("Нас", min_value=18, max_value=100, value=35, step=1)
        education = st.selectbox("Боловсрол", options=list(EDUCATION_MAP.keys()), index=1)
        job_type = st.selectbox("Ажлын төрөл", options=JOB_TYPES, index=0)
        work_years = st.number_input(
            "Ажилласан жил", min_value=0, max_value=60, value=5, step=1
        )
        monthly_income = st.number_input(
            "Сарын орлого (₮)", min_value=0, max_value=20_000_000, value=1_800_000, step=50_000
        )
        collateral = st.selectbox("Барьцаа хөрөнгө", options=list(COLLATERAL_MAP.keys()))

    with right:
        loan_balance = st.number_input(
            "Зээлийн үлдэгдэл (₮)", min_value=0, max_value=100_000_000, value=3_000_000, step=100_000
        )
        debt_ratio = st.number_input(
            "Өр/орлогын харьцаа (%)", min_value=0.0, max_value=100.0, value=10.0, step=0.5
        )
        late_payments = st.number_input(
            "Хугацаа хэтрүүлсэн тоо", min_value=0, max_value=50, value=0, step=1
        )
        active_loans = st.number_input(
            "Идэвхтэй зээлийн тоо", min_value=0, max_value=20, value=1, step=1
        )
        credit_history_months = st.number_input(
            "Зээлийн түүхийн урт (сар)", min_value=0, max_value=600, value=24, step=1
        )

    submitted = st.form_submit_button("Тооцоолох", use_container_width=True, type="primary")


def build_input_row(age, education, job_type, work_years, monthly_income, collateral,
                     loan_balance, debt_ratio, late_payments, active_loans, credit_history_months):
    """Маягтын утгуудыг загварын сургалтын үед ашигласантай яг адилхан
    хөрвүүлэлтээр (Боловсрол/Ажлын төрөл/Барьцаа) дүрсэлж, нэг мөр
    DataFrame болгоно."""
    row = {
        "Нас": age,
        "Боловсрол_код": EDUCATION_MAP[education],
        "Ажилласан жил": work_years,
        "Сарын орлого": monthly_income,
        "Зээлийн үлдэгдэл": loan_balance,
        "Өр орлогын харьцаа": debt_ratio,
        "Хугацаа хэтрүүлсэн тоо": late_payments,
        "Идэвхтэй зээлийн тоо": active_loans,
        "Зээлийн түүх сараар": credit_history_months,
        "Барьцаатай эсэх": COLLATERAL_MAP[collateral],
    }
    for job in JOB_TYPES:
        row[f"ажил_{job}"] = 1 if job == job_type else 0
    return pd.DataFrame([row])[feature_columns]


def decide(score, score_min, score_max):
    """Тооцоолсон онооны дагуу зээл олгох шийдвэрийг гаргана.

    Босго утгыг оноон интервал (score_min..score_max)-ын харьцангуй
    байрлалаар (доод 35%, дунд 35-70%, дээд 70%+) тодорхойлно — ингэснээр
    ямар ч сургалтын датаны хуваарилалтад дасан зохицно.
    """
    span = score_max - score_min
    reject_cutoff = score_min + span * 0.35
    approve_cutoff = score_min + span * 0.70

    if score >= approve_cutoff:
        return "Зөвшөөрөх", "success"
    elif score >= reject_cutoff:
        return "Нягтлах", "warning"
    else:
        return "Татгалзах", "error"


if submitted:
    input_row = build_input_row(
        age, education, job_type, work_years, monthly_income, collateral,
        loan_balance, debt_ratio, late_payments, active_loans, credit_history_months,
    )
    predicted_score = float(model.predict(input_row)[0])
    predicted_score = max(score_min, min(score_max, predicted_score))

    decision_text, decision_kind = decide(predicted_score, score_min, score_max)

    st.divider()
    st.subheader("✅ Үр дүн")

    res_col1, res_col2 = st.columns([1, 2])
    with res_col1:
        st.metric(
            "Тооцоолсон зээлийн оноо",
            f"{predicted_score:.0f}",
            help=f"Онооны боломжит хязгаар: {score_min}–{score_max}",
        )
        st.progress((predicted_score - score_min) / (score_max - score_min))

    with res_col2:
        message = (
            f"Шийдвэр: **{decision_text}**  \n"
            f"Загварын дундаж алдаа ±{metrics['mae']:.0f} оноо тул энэ тооцоолол "
            f"баримт бичгийн эцсийн шийдвэр биш, зөвлөмж болгон ашиглана уу."
        )
        if decision_kind == "success":
            st.success(message)
        elif decision_kind == "warning":
            st.warning(message)
        else:
            st.error(message)
