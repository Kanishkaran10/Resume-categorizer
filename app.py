import streamlit as st
import pickle
import re
import docx
import PyPDF2
import string

rf = pickle.load(open('ranfor.pkl', 'rb'))
le = pickle.load(open('encoder.pkl', 'rb'))
tfid = pickle.load(open('tfidf.pkl', 'rb'))

def data_cleaning(text):
    clean=text.lower()
    clean = re.sub(r'https?://\S+|www\.\S+', " ", clean)
    clean = re.sub(r'<[^>]+>', " ", clean)
    clean = re.sub(r'#\S+\s', " ", clean)
    clean = re.sub(r'@\S+'," ", clean)
    clean = re.sub(f'[{re.escape(string.punctuation)}]', " ", clean)
    clean = re.sub(r'[^\x00-\x7f]', " ", clean)
    clean = re.sub(r'\s+', ' ', clean)
    return clean

def pdf_text(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text=''
    for i in pdf_reader.pages:
        text+=i.extract_text()
    return text

def word_reader(file):
    word_reader = docx.Document(file)
    text =''
    for i in word_reader.paragraphs:
        text += i.text + '\n'
    return text

def text_reader(file):
    try:
        text = file.read().decode('utf-8')
    except UnicodeDecodeError:
        text=file.read().decode('latin-1')
    return text

def handle_file_extract(file):
    file_extract = file.name.split('.')[-1].lower()
    if file_extract == 'pdf':
        text = pdf_text(file)
    elif file_extract== 'docx':
        text = word_reader(file)
    elif file_extract == 'txt':
        text = text_reader(file)
    else:
        raise ValueError("Unsupported file type. Please upload a PDF, DOCX, or TXT file.")
    return text
def pred(vale):
    cleaned_text = data_cleaning(vale)
    vec_data = tfid.transform([cleaned_text])
    vector_data=vec_data.toarray()
    model = rf.predict(vector_data)
    encode = le.inverse_transform(model)
    return encode[0]
def main():
    st.set_page_config(page_title="Resume Category Prediction", page_icon="📄", layout="wide")
    st.title("Resume Category Prediction App")
    st.markdown("Upload Resume in Word, PDF, Text formate")
    file_upload=st.file_uploader("UpLoad Resume HERE", type=['docx', 'pdf', 'txt'])
    if file_upload is not None:
        try:
            resume_text = handle_file_extract(file_upload)
            print("sucessfully uploaded")
            if st.checkbox("show the extracted file", False):
                st.text_area("Extracted file", resume_text, height=300)
            st.subheader("Predict")
            cat = pred(resume_text)
            st.write(f"category of uploaded Resume is : {cat}")
        except Exception as e:
            st.error(f"Error processing{str(e)}")


if __name__ == "__main__":
    main()