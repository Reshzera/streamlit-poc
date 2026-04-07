import streamlit as st

st.set_page_config(page_title="Streamlit POC", page_icon="🚀", layout="centered")

st.title("Simple Streamlit POC")
st.caption("Quick demo with inputs, state, and basic visualization")

with st.sidebar:
    st.header("Settings")
    name = st.text_input("Your name", value="Visitor")
    level = st.slider("Interest level", min_value=1, max_value=10, value=7)
    show_table = st.checkbox("Show data table", value=True)

st.subheader("Summary")
st.write(f"Hello, **{name}**! Selected level: **{level}**")

st.subheader("Interaction")

if st.button("Generate message"):
    st.success("POC generated successfully. Streamlit is running!")

st.subheader("Visualization")
data = {
    "category": ["A", "B", "C", "D"],
    "value": [level, 5, 8, 3],
}
st.bar_chart(data, x="category", y="value")

if show_table:
    st.subheader("Table")
    st.dataframe(data, width='stretch')
