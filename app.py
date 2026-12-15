import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from pathlib import Path

# ============================================================
# EcoPredict AI
# Tarixiy sensor monitoringi + 2D gaz tozalash tizimi Digital Twin demo
#
# MUHIM:
# - sensor_data.csv dagi rms_0...rms_3 ustunlarining fizik birliklari
#   va uskunaga mosligi tasdiqlanmagan.
# - Shu sababli tarixiy RMS kanallari filtr bosimi yoki ventilyator
#   tebranishiga deb talqin qilinmaydi.
# - Digital Twin ssenariylari namoyish uchun simulyatsiya qilinadi.
# ============================================================

st.set_page_config(
    page_title="EcoPredict AI",
    page_icon="🏭",
    layout="wide"
)

SENSOR_COLS = ["rms_0", "rms_1", "rms_2", "rms_3"]
SENSOR_LABELS = {
    "rms_0": "1-sensor — RMS ko‘rsatkichi",
    "rms_1": "2-sensor — RMS ko‘rsatkichi",
    "rms_2": "3-sensor — RMS ko‘rsatkichi",
    "rms_3": "4-sensor — RMS ko‘rsatkichi",
}

STATUS_COLORS = {
    "Barqaror": "#16a34a",
    "Ogohlantirish": "#d97706",
    "Xavfli chetlanish": "#dc2626",
    "Simulyatsiya": "#2563eb",
    "Ma’lumot yo‘q": "#64748b",
}

# ------------------------- Ma'lumotlarni yuklash -------------------------

@st.cache_data
def load_data():
    csv_path = Path(__file__).resolve().parent / "sensor_data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            "sensor_data.csv topilmadi. Uni app.py bilan bir papkaga joylashtiring."
        )

    data = pd.read_csv(csv_path)
    required = ["timestamp"] + SENSOR_COLS
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"CSV faylda kerakli ustunlar yo‘q: {missing}")

    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    for col in SENSOR_COLS:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=required)
    data = data.sort_values("timestamp").reset_index(drop=True)

    if len(data) < 20:
        raise ValueError("AI tahlili uchun kamida 20 ta toza kuzatuv kerak.")
    return data


try:
    history = load_data()
except Exception as exc:
    st.error(f"Ma’lumotlarni yuklashda xatolik: {exc}")
    st.stop()


# ------------------------- AI model -------------------------

@st.cache_resource
def train_model(frame, contamination):
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42
    )
    model.fit(frame[SENSOR_COLS])
    return model


# ------------------------- Statistik tayanch qiymatlar -------------------------

medians = history[SENSOR_COLS].median()
mads = (history[SENSOR_COLS] - medians).abs().median()
scales = 1.4826 * mads
fallback = history[SENSOR_COLS].std().replace(0, 1)
scales = scales.where(scales > 0, fallback).replace(0, 1)


# ------------------------- Sidebar -------------------------

st.sidebar.title("⚙️ Boshqaruv paneli")
st.sidebar.caption("EcoPredict AI — demo prototip")

mode = st.sidebar.radio(
    "Ishlash rejimi",
    ["Tarixiy ma’lumotlar", "Sinov / simulyatsiya"],
    help="Tarixiy rejim CSV ma’lumotlarini tahlil qiladi. Simulyatsiya rejimi namoyish uchun sun’iy holat yaratadi."
)

contamination = st.sidebar.slider(
    "AI anomaliya ulushi sozlamasi",
    min_value=0.01,
    max_value=0.15,
    value=0.05,
    step=0.01,
    help="IsolationForest modelining kutiladigan noodatiy nuqtalar ulushiga ta’sir qiladi. Bu nosozlik ehtimoli yoki model aniqligi emas."
)

model = train_model(history, contamination)

# ------------------------- Rejim va sinov ssenariysi -------------------------

scenario = "Tarixiy ma’lumot"
target_sensor = SENSOR_COLS[0]
simulated_row = None
scenario_note = ""
sim_prediction = None
sim_score = None
max_z = 0.0
dominant_sensor = SENSOR_COLS[0]

# Digital Twin qismlari bo'yicha holatlar.
# Tarixiy CSV kanallari fizik qismlarga bog'lanmagani uchun
# tarixiy rejimda komponentlarga tashxis qo'yilmaydi.
component_status = {
    "filter": "Ma’lumot yo‘q",
    "fan": "Ma’lumot yo‘q",
    "motor": "Ma’lumot yo‘q",
    "outlet": "Ma’lumot yo‘q",
}

if mode == "Sinov / simulyatsiya":
    st.sidebar.markdown("---")
    st.sidebar.subheader("🧪 Sinov sozlamalari")

    scenario = st.sidebar.selectbox(
        "Digital Twin sinov ssenariysi",
        [
            "Normal ish rejimi",
            "Filtr ifloslanishi",
            "Ventilyator tebranishi",
            "Dvigatel yuklanishi",
            "Tizimda keskin chetlanish",
        ]
    )

    target_sensor = st.sidebar.selectbox(
        "AI uchun sun’iy o‘zgartiriladigan sensor",
        SENSOR_COLS,
        format_func=lambda x: SENSOR_LABELS[x]
    )

    # AI modelini sinash uchun alohida sun'iy sensor namunasi.
    simulated_row = medians.copy()
    if scenario == "Normal ish rejimi":
        simulated_row[target_sensor] = medians[target_sensor]
        scenario_note = "Normal sinov: tanlangan sensor tarixiy medianaga yaqin qiymatda qoldirildi."
        component_status = {
            "filter": "Barqaror",
            "fan": "Barqaror",
            "motor": "Barqaror",
            "outlet": "Barqaror",
        }
    elif scenario == "Filtr ifloslanishi":
        simulated_row[target_sensor] = medians[target_sensor] + 4.0 * scales[target_sensor]
        scenario_note = (
            "Filtr ifloslanishi ssenariysi: Digital Twin sxemasida filtr ogohlantirish holatiga o‘tkazildi. "
            "RMS namunasi esa AI sinovi uchun alohida sun’iy o‘zgartirildi."
        )
        component_status = {
            "filter": "Ogohlantirish",
            "fan": "Barqaror",
            "motor": "Barqaror",
            "outlet": "Simulyatsiya",
        }
    elif scenario == "Ventilyator tebranishi":
        simulated_row[target_sensor] = medians[target_sensor] + 4.0 * scales[target_sensor]
        scenario_note = (
            "Ventilyator tebranishi ssenariysi: ventilyator qismi ogohlantirish holatida ko‘rsatiladi. "
            "Bu fizik tebranish o‘lchovi emas, vizual simulyatsiya."
        )
        component_status = {
            "filter": "Barqaror",
            "fan": "Ogohlantirish",
            "motor": "Barqaror",
            "outlet": "Barqaror",
        }
    elif scenario == "Dvigatel yuklanishi":
        simulated_row[target_sensor] = medians[target_sensor] + 4.0 * scales[target_sensor]
        scenario_note = (
            "Dvigatel yuklanishi ssenariysi: motor qismi ogohlantirish holatida ko‘rsatiladi. "
            "CSV faylda elektr toki sensori tasdiqlanmagan."
        )
        component_status = {
            "filter": "Barqaror",
            "fan": "Barqaror",
            "motor": "Ogohlantirish",
            "outlet": "Barqaror",
        }
    else:
        simulated_row[target_sensor] = medians[target_sensor] + 8.0 * scales[target_sensor]
        scenario_note = (
            "Keskin chetlanish ssenariysi: Digital Twin dagi asosiy uskunalar xavfli "
            "vizual holatga o‘tkazildi. Bu real avariya signali emas."
        )
        component_status = {
            "filter": "Xavfli chetlanish",
            "fan": "Xavfli chetlanish",
            "motor": "Xavfli chetlanish",
            "outlet": "Ogohlantirish",
        }

    simulated_row = simulated_row[SENSOR_COLS]
    sim_frame = pd.DataFrame([simulated_row])
    sim_prediction = int(model.predict(sim_frame)[0])
    sim_score = float(-model.decision_function(sim_frame)[0])

    robust_z = (simulated_row - medians).abs() / scales
    max_z = float(robust_z.max())
    dominant_sensor = str(robust_z.idxmax())

else:
    latest = history.iloc[-1]
    robust_z = (latest[SENSOR_COLS] - medians).abs() / scales
    max_z = float(robust_z.max())
    dominant_sensor = str(robust_z.idxmax())


# ------------------------- Tarixiy AI natijalari -------------------------

historical_predictions = model.predict(history[SENSOR_COLS])
historical_anomalies = int((historical_predictions == -1).sum())
historical_normal = len(history) - historical_anomalies
historical_percent = historical_anomalies / len(history) * 100

# ------------------------- Sahifa sarlavhasi -------------------------

st.title("🏭 EcoPredict AI")
st.subheader("Gaz tozalash tizimi va sanoat uskunalarini AI yordamida monitoring qilish")
st.info(
    "Prototip sensor ma’lumotlaridagi noodatiy holatlarni aniqlaydi. "
    "Digital Twin bo‘limi gaz tozalash tizimining ishlash jarayonini 2D sxemada ko‘rsatadi."
)

if mode == "Sinov / simulyatsiya":
    st.warning(
        f"🧪 SIMULYATSIYA REJIMI — {scenario}. "
        "Bu ssenariy namoyish uchun yaratilgan, real zavod o‘lchovi emas."
    )

# ------------------------- KPI -------------------------

st.markdown("## 📊 Monitoring ko‘rsatkichlari")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Sensor kanallari", "4 ta")
k2.metric("Tarixiy o‘lchovlar", f"{len(history):,} ta")
k3.metric("AI belgilagan noodatiy nuqtalar", f"{historical_anomalies:,} ta")
k4.metric("Noodatiy nuqtalar ulushi", f"{historical_percent:.1f}%")

st.caption(
    "AI noodatiy nuqtalar ulushi model sozlamasiga bog‘liq. "
    "Bu nosozlik ehtimoli yoki model aniqligi hisoblanmaydi."
)


# ============================================================
# DIGITAL TWIN — 2D TEXNIK SXEMA
# ============================================================

def component_color(status):
    return STATUS_COLORS.get(status, STATUS_COLORS["Ma’lumot yo‘q"])


def add_equipment(fig, x0, y0, x1, y1, title, subtitle, status,
                  shape="rect"):
    color = component_color(status)
    if shape == "circle":
        fig.add_shape(
            type="circle", x0=x0, y0=y0, x1=x1, y1=y1,
            line=dict(color=color, width=4),
            fillcolor="rgba(51,65,85,0.95)"
        )
    else:
        fig.add_shape(
            type="rect", x0=x0, y0=y0, x1=x1, y1=y1,
            line=dict(color=color, width=4),
            fillcolor="rgba(51,65,85,0.95)"
        )
    fig.add_annotation(
        x=(x0 + x1) / 2, y=(y0 + y1) / 2 + 0.08,
        text=f"<b>{title}</b>",
        showarrow=False,
        font=dict(size=15, color="white")
    )
    fig.add_annotation(
        x=(x0 + x1) / 2, y=(y0 + y1) / 2 - 0.09,
        text=subtitle,
        showarrow=False,
        font=dict(size=10, color="#e2e8f0")
    )
    fig.add_annotation(
        x=(x0 + x1) / 2, y=y0 - 0.10,
        text=f"<b>{status}</b>",
        showarrow=False,
        font=dict(size=11, color=color)
    )


st.markdown("## 🏭 Gaz tozalash tizimining raqamli modeli — Digital Twin")
st.caption(
    "2D texnik sxema: gaz oqimining yo‘nalishi va asosiy uskunalar ko‘rsatilgan. "
    "Ranglar sinov rejimida tanlangan simulyatsiya holatini bildiradi."
)

if mode == "Tarixiy ma’lumotlar":
    st.info(
        "Tarixiy datasetdagi rms_0–rms_3 kanallarining filtr, ventilyator yoki "
        "dvigatelga tegishliligi tasdiqlanmagan. Shu sababli sxemadagi qismlarga "
        "tarixiy sensorlar asosida avtomatik nosozlik tashxisi qo‘yilmaydi. "
        "Sinov rejimiga o‘tib, Digital Twin ssenariylarini namoyish qilishingiz mumkin."
    )

# Responsive Digital Twin: HTML/CSS diagram desktop va telefon ekraniga moslashadi.
# Plotly koordinatalari o'rniga moslashuvchan bloklardan foydalaniladi.

def equipment_card(title, subtitle, status, symbol):
    color = component_color(status)
    return f"""
    <div class="equipment" style="--status:{color}">
      <div class="equipment-icon">{symbol}</div>
      <div class="equipment-title">{title}</div>
      <div class="equipment-subtitle">{subtitle}</div>
      <div class="equipment-status">● {status}</div>
    </div>
    """

st.markdown("""
<style>
.twin-wrap { width:100%; box-sizing:border-box; padding:18px 14px; border:1px solid rgba(148,163,184,.22); border-radius:16px; background:rgba(15,23,42,.42); }
.twin-flow { display:grid; grid-template-columns:minmax(0,1fr) 42px minmax(0,1fr) 42px minmax(0,1fr); align-items:center; gap:8px; }
.equipment { min-width:0; min-height:160px; padding:16px 10px; box-sizing:border-box; display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; border:2px solid var(--status); border-radius:13px; background:rgba(51,65,85,.72); }
.equipment-icon { font-size:30px; line-height:1.2; margin-bottom:8px; }
.equipment-title { color:#f8fafc; font-size:16px; font-weight:800; overflow-wrap:anywhere; }
.equipment-subtitle { color:#cbd5e1; font-size:12px; margin-top:6px; }
.equipment-status { color:var(--status); font-size:12px; font-weight:700; margin-top:12px; }
.flow-arrow { color:#38bdf8; font-size:30px; font-weight:800; text-align:center; }
.flow-label { color:#cbd5e1; text-align:center; font-size:12px; margin:0 0 12px; }
.motor-row { display:flex; justify-content:center; margin-top:18px; }
.motor-row .equipment { width:min(260px,100%); min-height:125px; }
@media(max-width:700px) {
 .twin-wrap { padding:12px 10px; }
 .flow-label { margin-bottom:8px; }
 .twin-flow { grid-template-columns:1fr; gap:7px; }
 .equipment { min-height:116px; padding:12px 8px; }
 .equipment-icon { font-size:25px; margin-bottom:4px; }
 .equipment-title { font-size:15px; }
 .flow-arrow { transform:rotate(90deg); font-size:26px; line-height:1; }
 .motor-row { margin-top:12px; }
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    f"""
    <div class="twin-wrap">
      <div class="flow-label">CHANG VA GAZ ARALASHMASI KIRISHI</div>
      <div class="twin-flow">
        {equipment_card('FILTR', 'Chang ushlash bloki', component_status['filter'], '▤')}
        <div class="flow-arrow">➜</div>
        {equipment_card('VENTILYATOR', 'Gaz oqimini harakatlantirish', component_status['fan'], '◉')}
        <div class="flow-arrow">➜</div>
        {equipment_card('TOZALANGAN GAZ', 'Chiqish liniyasi: ' + component_status['outlet'], component_status['outlet'], '↗')}
      </div>
      <div class="motor-row">
        {equipment_card('ELEKTR DVIGATEL', 'Ventilyator yuritmasi', component_status['motor'], '⚙')}
      </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("### Joriy Digital Twin holati")
status_cols = st.columns(4)
for col, (key, label) in zip(status_cols, [
    ("filter", "Filtr"), ("fan", "Ventilyator"),
    ("motor", "Elektr dvigatel"), ("outlet", "Gaz chiqish liniyasi")
]):
    status = component_status[key]
    col.markdown(
        f"<div style='border-left:4px solid {component_color(status)};padding:10px;background:rgba(100,116,139,.12);border-radius:7px;min-height:66px;'>"
        f"<b>{label}</b><br><span style='color:{component_color(status)}'>● {status}</span></div>",
        unsafe_allow_html=True
    )

st.markdown("### Operator uchun tavsiya")
if mode == "Sinov / simulyatsiya":
    if scenario == "Filtr ifloslanishi":
        st.warning("Filtr holatini tekshirish, bosimlar farqini (ΔP, Pa) o‘lchash va zarur bo‘lsa tozalash ishlarini rejalashtirish.")
    elif scenario == "Ventilyator tebranishi":
        st.warning("Ventilyator podshipniklari, mahkamlagichlari va vibratsiya ko‘rsatkichlarini mutaxassis bilan tekshirish.")
    elif scenario == "Dvigatel yuklanishi":
        st.warning("Dvigatel toki (A), harorati (°C) va yuklanish holatini tekshirish.")
    elif scenario == "Tizimda keskin chetlanish":
        st.error("Sinovda bir nechta qism xavfli rangda ko‘rsatilgan. Haqiqiy tizimda ish tartibini korxona xavfsizlik reglamenti bo‘yicha tekshirish zarur.")
    else:
        st.success("Sinov ssenariysida barcha qismlar barqaror deb belgilangan.")
else:
    st.info("Tarixiy sensor kanallari uskunalarga bog‘lanmagani sababli komponent bo‘yicha tavsiya berilmaydi.")


# ------------------------- AI tahlili -------------------------

st.markdown("## 🤖 AI tahlili")
left, right = st.columns(2)

with left:
    status_df = pd.DataFrame({
        "Holat": ["Odatiy", "AI noodatiy deb belgilagan"],
        "Kuzatuvlar soni": [historical_normal, historical_anomalies]
    })
    fig = px.pie(
        status_df, names="Holat", values="Kuzatuvlar soni",
        hole=0.48, title="Tarixiy ma’lumotlar taqsimoti"
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    fig2 = px.bar(
        status_df, x="Holat", y="Kuzatuvlar soni", color="Holat",
        title="AI modelining tarixiy tahlili"
    )
    st.plotly_chart(fig2, use_container_width=True)

if mode == "Sinov / simulyatsiya":
    st.markdown("### 🧪 Sinov namunasi bo‘yicha AI natijasi")
    model_text = (
        "Noodatiy kuzatuv" if sim_prediction == -1
        else "Model odatiy deb baholadi"
    )
    result_col1, result_col2 = st.columns(2)
    result_col1.metric("IsolationForest xulosasi", model_text)
    result_col2.metric("Model noodatiylik balli", f"{sim_score:.5f}")
    st.caption(
        "Noodatiylik balli ehtimollik yoki foiz emas. U model qaror funksiyasidan olingan."
    )
    st.info(scenario_note)


# ------------------------- Sensorlar dinamikasi -------------------------

st.markdown("## 📈 Sensorlar dinamikasi")
selected_sensor = st.selectbox(
    "Kuzatmoqchi bo‘lgan sensorni tanlang",
    SENSOR_COLS,
    format_func=lambda x: SENSOR_LABELS[x]
)

chart_df = history[["timestamp", selected_sensor]].copy()
chart_df = chart_df.rename(columns={selected_sensor: "RMS qiymati"})
fig3 = px.line(
    chart_df, x="timestamp", y="RMS qiymati",
    title=f"{SENSOR_LABELS[selected_sensor]} — vaqt bo‘yicha o‘zgarish"
)
fig3.update_layout(yaxis_title="RMS qiymati (birlik tasdiqlanmagan)")

if mode == "Sinov / simulyatsiya" and selected_sensor == target_sensor:
    fig3.add_scatter(
        x=[history["timestamp"].iloc[-1] + pd.Timedelta(minutes=10)],
        y=[float(simulated_row[selected_sensor])],
        mode="markers",
        name="Sun’iy sinov namunasi",
        marker=dict(color="#f59e0b", size=13, symbol="diamond")
    )

st.plotly_chart(fig3, use_container_width=True)


# ------------------------- Sensor ko'rsatkichlari jadvali -------------------------

st.markdown("## 📋 Sensor ko‘rsatkichlari")
if mode == "Sinov / simulyatsiya":
    current_values = simulated_row
    st.caption("Joriy qiymatlar — sinov uchun yaratilgan sun’iy sensor namunasi.")
else:
    current_values = history.iloc[-1][SENSOR_COLS]
    st.caption("Joriy qiymatlar — datasetdagi eng so‘nggi tarixiy kuzatuv.")

sensor_table = pd.DataFrame({
    "Sensor kanali": [SENSOR_LABELS[s] for s in SENSOR_COLS],
    "RMS qiymati (birlik tasdiqlanmagan)": [
        float(current_values[s]) for s in SENSOR_COLS
    ],
    "Tarixiy mediana": [float(medians[s]) for s in SENSOR_COLS],
    "Robust chetlanish (masshtab)": [
        float(abs(current_values[s] - medians[s]) / scales[s])
        for s in SENSOR_COLS
    ]
})
st.dataframe(sensor_table, use_container_width=True, hide_index=True)


# ------------------------- Tarixiy anomaliyalar -------------------------

st.markdown("## ⚠️ AI aniqlagan tarixiy noodatiy kuzatuvlar")
historical_result = history.copy()
historical_result["AI bahosi"] = historical_predictions
historical_result["Model holati"] = np.where(
    historical_predictions == -1, "Noodatiy", "Odatiy"
)
historical_result["Noodatiylik balli"] = -model.decision_function(
    history[SENSOR_COLS]
)

anomaly_table = historical_result[
    historical_result["AI bahosi"] == -1
].sort_values("Noodatiylik balli", ascending=False)

if not anomaly_table.empty:
    display = anomaly_table[
        ["timestamp"] + SENSOR_COLS + ["Model holati", "Noodatiylik balli"]
    ].head(20).copy()
    display = display.rename(columns={
        "timestamp": "Vaqt",
        "rms_0": "1-sensor RMS",
        "rms_1": "2-sensor RMS",
        "rms_2": "3-sensor RMS",
        "rms_3": "4-sensor RMS"
    })
    st.dataframe(display, use_container_width=True, hide_index=True)
else:
    st.success("Model noodatiy kuzatuv belgilamadi.")


# ------------------------- Izohlar va cheklovlar -------------------------

st.markdown("---")
st.markdown("### ℹ️ Ma’lumotlar, birliklar va cheklovlar")
st.caption(
    "sensor_data.csv faylida rms_0–rms_3 nomli to‘rtta RMS kanali mavjud. "
    "Faylning o‘zida fizik birliklar, sensorlarning joylashuvi va qaysi "
    "uskunaga tegishliligi tasdiqlanmagan. Shu sababli ular hozircha "
    "“RMS qiymati (birlik tasdiqlanmagan)” deb ko‘rsatiladi."
)
st.caption(
    "Digital Twin — gaz tozalash tizimining soddalashtirilgan 2D konseptual "
    "sxemasi. U real zavod geometriyasi, PLC yoki jonli sensor oqimiga ulanmagan."
)
st.caption(
    "Sinov ssenariylari vizual va algoritmik namoyish uchun sun’iy yaratiladi. "
    "AI anomaliyasi uskuna nosozligi, avariya yoki zararli emissiyani "
    "o‘z-o‘zidan isbotlamaydi. Real joriy etish uchun tegishli sensorlar, "
    "fizik birliklar, uskunaga moslashtirish va mutaxassislar validatsiyasi zarur."
)
