import html
import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Predict Your Potential", page_icon="✨")

# Change this to your own description
ABOUT = ("Predict Your Potential uses your last percentage, attendance "
         "and study hours to estimate your performance and help you improve.")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Berkshire+Swash&family=Pixelify+Sans&family=Gloock&display=swap');
.stApp {background: radial-gradient(circle at 15% 45%,#b9c2ee 0,transparent 40%),
 radial-gradient(circle at 80% 60%,#d9efd9 0,transparent 40%), #c5e1e8;}
.stApp, .stApp p, .stApp label {font-family:'Gloock',serif; color:#14435c;}
.title {font-family:'Berkshire Swash',cursive; font-size:2.7rem; text-align:center;
 color:#14435c; text-shadow:2px 2px 0 #fff; line-height:1.2; margin:10px 0;}
.spark {text-align:center; color:#14435c; font-size:1.3rem; letter-spacing:8px;}
.box {background:rgba(255,255,255,.65); border:2px solid #14435c; border-radius:18px;
 box-shadow:6px 6px 0 #14435c; padding:22px; margin:16px 0; text-align:center;}
.pixel {font-family:'Pixelify Sans',monospace; font-size:2.6rem;}
div[data-testid="stButton"], div[data-testid="stFormSubmitButton"] {text-align:center;}
.stApp button {background:#14435c; border-radius:30px; border:2px solid #fff;}
.stApp button p {color:#fff; font-family:'Pixelify Sans',monospace;}
</style>
""", unsafe_allow_html=True)

data = pd.read_csv("data.csv")
data["level"] = data["final"].apply(
    lambda m: "Low" if m < 50 else "Average" if m < 75 else "Good")
features = ["hours", "attendance", "previous"]
tree = DecisionTreeClassifier(max_depth=3, random_state=42).fit(data[features], data["level"])
line = LinearRegression().fit(data[features], data["final"])

s = st.session_state
s.setdefault("page", "welcome")

def go(page):
    s.page = page

def header(text):
    st.markdown(f'<div class="spark">─── ✦ ✦ ───</div><div class="title">{text}</div>',
                unsafe_allow_html=True)

def box(content):
    st.markdown(f'<div class="box">{content}</div>', unsafe_allow_html=True)

if s.page == "welcome":
    header("Welcome to<br>Predict Your Potential")
    with st.form("name_form"):
        name = st.text_input("Kindly enter your name")
        if st.form_submit_button("Continue ✦"):
            if name.strip():
                s.name = html.escape(name.strip())
                go("about")
                st.rerun()
            else:
                st.warning("Please enter your name.")

elif s.page == "about":
    header("Our Purpose")
    box(ABOUT)
    st.button("Continue ✦", on_click=go, args=("details",))

elif s.page == "details":
    header(f"Hi {s.name}!")
    box("Let's predict how you are going to perform in the future.")
    with st.form("details"):
        previous = st.number_input("📝 Last exam percentage", 0.0, 100.0, 70.0)
        attendance = st.slider("🏫 Attendance (%)", 0, 100, 80)
        hours = st.slider("⏰ Study hours per day", 0.0, 12.0, 3.0, 0.5)
        if st.form_submit_button("Predict Your Potential ✦"):
            student = pd.DataFrame([[hours, attendance, previous]], columns=features)
            s.marks = max(0, min(100, line.predict(student)[0]))
            s.level = tree.predict(student)[0]
            s.inputs = (previous, attendance, hours)
            go("result")
            st.rerun()

else:
    previous, attendance, hours = s.inputs
    header(f"{s.name}'s Result")
    box(f'Expected marks<div class="pixel">{s.marks:.1f}%</div>Performance: <b>{s.level}</b>')
    st.progress(int(s.marks))

    remarks = {
        "Good": "Excellent work! Stay consistent.",
        "Average": "You're on your way. A few changes can take you to Good.",
        "Low": "Don't lose hope. Small daily steps will help you improve."}
    box(remarks[s.level])
    if s.level == "Good":
        st.balloons()

    header("How to Improve")
    if attendance < 85:
        st.info("🏫 Aim for at least 85% attendance and copy any missed notes.")
    if hours < 4:
        st.info("⏰ Slowly build up to 4 focused hours, with short breaks.")
    if previous < 75:
        st.info("📚 List your weak chapters and revise one each day.")
    st.info("📝 Solve one sample paper every week and check your mistakes.")

    st.button("Try again ✦", on_click=go, args=("details",))

st.caption("A prediction is only an estimate, not a judgement of your ability.")
