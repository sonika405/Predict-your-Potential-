import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut, cross_val_score

st.set_page_config(page_title="Predict Your Potential", page_icon="🎓")

data = pd.read_csv("data.csv")

def level(marks):
    if marks < 50:
        return "Low"
    elif marks < 75:
        return "Average"
    return "Good"

data["level"] = data["final"].apply(level)
features = ["hours", "attendance", "previous"]
X = data[features]

tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(X, data["level"])
line = LinearRegression()
line.fit(X, data["final"])

st.title("🎓 Predict Your Potential")
st.write("Enter your study details to see your predicted performance.")

with st.form("details"):
    previous = st.number_input("Last exam percentage", 0.0, 100.0, 70.0)
    attendance = st.slider("Attendance (%)", 0, 100, 80)
    hours = st.slider("Study hours per day", 0.0, 12.0, 3.0, 0.5)
    clicked = st.form_submit_button("Predict Performance")

if clicked:
    student = pd.DataFrame([[hours, attendance, previous]], columns=features)
    marks = max(0, min(100, line.predict(student)[0]))
    result = tree.predict(student)[0]

    col1, col2 = st.columns(2)
    col1.metric("Expected marks", f"{marks:.1f}%")
    col2.metric("Performance level", result)
    st.progress(int(marks))

    st.subheader("Suggestions")
    tips = []
    if attendance < 75:
        tips.append("Try to raise your attendance above 75%.")
    if hours < 3:
        tips.append("Add some focused study time each day.")
    if previous < 60:
        tips.append("Revise your weak topics from the last exam.")
    if not tips:
        tips.append("Great habits. Keep practising sample papers.")
    for tip in tips:
        st.info(tip)

with st.expander("How does the model work?"):
    st.write("A Decision Tree predicts the level. Linear Regression predicts marks.")
    accuracy = cross_val_score(tree, X, data["level"], cv=LeaveOneOut()).mean()
    st.write(f"Decision Tree test accuracy: {accuracy:.0%} on {len(data)} records")
    st.bar_chart(pd.Series(tree.feature_importances_, index=features))

st.caption("A prediction is only an estimate, not a judgement of your ability.")
