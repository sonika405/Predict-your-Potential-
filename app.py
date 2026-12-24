import base64
import html
import os
import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Predict Your Potential", page_icon="✨")

ABOUT = ("**Predict Your Potential** is designed to help students understand "
         "their academic performance and explore their future potential. "
         "By analysing factors like study hours, attendance and previous marks, "
         "this project predicts possible performance outcomes and provides "
         "meaningful insights to help students make better academic decisions. "
         "Our purpose is to turn student data into a smarter path towards success!")

# Design only (HTML and CSS)
background = "#c5e1e8"
if os.path.exists("Pastel Geometry Blueprint Dreamscape.png"):
    with open("Pastel Geometry Blueprint Dreamscape.png", "rb") as file:
        code = base64.b64encode(file.read()).decode()
    background = "url('data:image/png;base64," + code + "') center / cover fixed"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Berkshire+Swash&family=Pixelify+Sans&family=Gloock&display=swap');
.stApp {background: """ + background + """; color:#0b2c40;}
header[data-testid="stHeader"] {background:transparent;}
.stApp p, .stApp label {font-family:'Gloock',serif; color:#0b2c40;}
h1 {font-family:'Berkshire Swash',cursive !important; text-align:center;
 color:#0b2c40 !important; text-shadow:2px 2px 0 white;}
h3 {font-family:'Pixelify Sans',monospace !important; color:#0b2c40 !important;
 text-shadow:1px 1px 0 white;}
[data-testid="stAlertContainer"], [data-testid="stMetric"] {background:#1f5573;
 border:2px solid white; border-radius:16px; padding:14px;
 box-shadow:6px 6px 0 #0b2c40;}
.stApp [data-testid="stAlertContainer"] p,
.stApp [data-testid="stMetric"] p,
.stApp [data-testid="stMetricValue"] div {color:#eef9ff;}
.stApp button {background:#0b2c40; border:2px solid white; border-radius:30px;
 box-shadow:4px 4px 0 #4b5fb0;}
.stApp button p {color:white; font-family:'Pixelify Sans',monospace;}
[data-testid="stAlertContainer"] p {font-size:1.2rem;}
[data-testid="stAlertContainer"], [data-testid="stMetric"], .stApp button, h1
 {transition: transform 0.3s;}
[data-testid="stAlertContainer"]:hover, [data-testid="stMetric"]:hover,
.stApp button:hover, h1:hover {transform: translateY(-8px) scale(1.02);}
h1 {animation: float 3s ease-in-out infinite;}
@keyframes float {50% {translate: 0 -8px;}}
[data-testid="stAlertContainer"], [data-testid="stMetric"]
 {animation: rise 1s ease-out 1;}
@keyframes rise {from {opacity: 0; translate: 0 40px;} to {opacity: 1; translate: 0 0;}}
[data-testid="stImage"] {animation: slide 1.5s ease-out 1;}
@keyframes slide {from {opacity: 0; translate: 0 150px;} to {opacity: 1; translate: 0 0;}}
</style>
""", unsafe_allow_html=True)


def get_level(marks):
    if marks < 50:
        return "Low"
    elif marks < 75:
        return "Average"
    else:
        return "Good"


data = pd.read_csv("data.csv")
data["level"] = data["final"].apply(get_level)
features = ["hours", "attendance", "previous"]

tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(data[features], data["level"])

line = LinearRegression()
line.fit(data[features], data["final"])

if "page" not in st.session_state:
    st.session_state.page = "welcome"


def go(page):
    st.session_state.page = page


if st.session_state.page == "welcome":
    st.title("✦ Welcome to Predict Your Potential ✦")
    name = st.text_input("Kindly enter your name")
    if st.button("Continue ✦"):
        if name.strip() == "":
            st.warning("Please enter your name.")
        else:
            st.session_state.name = html.escape(name.strip())
            go("about")
            st.rerun()

elif st.session_state.page == "about":
    st.title("✦ Our Purpose ✦")
    st.info(ABOUT)
    st.button("Continue ✦", on_click=go, args=("details",))

elif st.session_state.page == "details":
    st.title("Hi " + st.session_state.name + "!")
    st.info("Let's predict how you are going to perform in the future.")
    previous = st.number_input("📝 Last exam percentage", 0.0, 100.0, 70.0)
    attendance = st.slider("🏫 Attendance (%)", 0, 100, 80)
    hours = st.slider("⏰ Study hours per day", 0.0, 12.0, 3.0, 0.5)
    if st.button("Predict Your Potential ✦"):
        student = pd.DataFrame([[hours, attendance, previous]], columns=features)
        marks = line.predict(student)[0]
        st.session_state.marks = max(0, min(100, marks))
        st.session_state.level = tree.predict(student)[0]
        go("result")
        st.rerun()
elif st.session_state.page == "final":
    left, middle, right = st.columns([1, 2, 1])
    with middle:
        st.image("15d81edbaea33bb3f18d2e0d7e95d30e.jpg")
    st.title("With hard work and consistency you'll rock this exam 🤩!!")
    st.button("Start again ✦", on_click=go, args=("welcome",))
else:
    marks = st.session_state.marks
    level = st.session_state.level

    messages = {
        "Low": "This is quite concerning, but you can do it! 😊",
        "Average": "You're halfway there, you just need more improvement. 💪",
        "Good": "You are doing great, you just need a little improvement. 🌟"
    }

    plans = {
        "Low": [
            "Identify your weak and strong subjects.",
            "In your weak subjects, identify all the weak points.",
            "Start by understanding the basic concepts of each topic.",
            "Then solve basic and easy questions to boost your confidence.",
            "Slowly start increasing your level.",
            "Take a weekly test to find where you need to work.",
            "Be consistent every day."
        ],
        "Average": [
            "Identify your weak and strong subjects.",
            "Make sure you know your basic concepts.",
            "Solve moderate level questions and PYQs to understand the patterns.",
            "Take weekly tests to identify your mistakes.",
            "Be consistent."
        ],
        "Good": [
            "Identify your weak and strong subjects, then your weak points.",
            "Solve as many questions as you can.",
            "Move on to a more difficult level.",
            "Practise sample papers as if you are giving an exam.",
            "Take a weekly test.",
            "Be consistent every day."
        ]
    }

    tips = [
        "📒 Keep a separate notebook for difficult questions and revise it.",
        "😴 Sleep well. A fresh mind helps you study effectively.",
        "🌈 Don't be demotivated. With consistency you will get there."
    ]

    st.title(st.session_state.name + "'s Result")
    st.metric("Expected marks", str(round(marks, 1)) + "%")
    st.progress(int(marks))
    st.subheader("Performance: " + level)
    st.info(messages[level])
    if level == "Good":
        st.balloons()

    st.subheader("How to Improve")
    for point in plans[level]:
        st.info("✦ " + point)

        st.subheader("Small Tips")
    for tip in tips:
        st.success(tip)

    st.button("Next ✦", on_click=go, args=("final",))

st.caption("A prediction is only an estimate, not a judgement of your ability.")

st.caption("A prediction is only an estimate, not a judgement of your ability.")
