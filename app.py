import html
import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Predict Your Potential", page_icon="✨")

ABOUT = ("Predict Your Potential uses your last percentage, attendance "
         "and study hours to estimate your performance and help you improve.")

# Design only (HTML and CSS)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Berkshire+Swash&family=Pixelify+Sans&family=Gloock&display=swap');
.stApp {background: radial-gradient(circle at 15% 45%,#b9c2ee 0,transparent 40%),
 radial-gradient(circle at 80% 60%,#d9efd9 0,transparent 40%), #c5e1e8; color:#14435c;}
.stApp p, .stApp li, .stApp label {font-family:'Gloock',serif; color:#14435c;}
h1 {font-family:'Berkshire Swash',cursive !important; text-align:center; color:#14435c !important;}
h3 {font-family:'Pixelify Sans',monospace !important; color:#14435c !important;}
.stApp button {background:#14435c; border:2px solid white; border-radius:30px;}
.stApp button p {color:white; font-family:'Pixelify Sans',monospace;}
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
    st.write("Let's predict how you are going to perform in the future.")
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
        st.write("✦ " + point)

    st.subheader("Small Tips")
    for tip in tips:
        st.success(tip)

    st.button("Try again ✦", on_click=go, args=("details",))

st.caption("A prediction is only an estimate, not a judgement of your ability.")
