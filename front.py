import streamlit as st
import requests

st.title('hand classification app')

file = st.file_uploader("Upload an image",
                        type=['jpg', 'png', 'jpeg'])
if file and st.button('Predict'):
    st.image(file)
    response = requests.post(
    'http://127.0.0.1:8000/predict',
    files={'image': (file.name, file.getvalue(), file.type)}
)
    if response.ok:
        st.success(response.json())
    else:
        st.error('Error')