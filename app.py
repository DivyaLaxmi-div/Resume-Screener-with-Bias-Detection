# import streamlit as st
# import pickle
# import pdfplumber
# import re
# from sklearn.metrics.pairwise import cosine_similarity

# # ---------------------------------
# # LOAD TRAINED MODEL FILES
# # ---------------------------------

# model = pickle.load(open("resume_model.pkl", "rb"))
# tfidf = pickle.load(open("tfidf_vectorizer.pkl", "rb"))
# le = pickle.load(open("label_encoder.pkl", "rb"))

# # ---------------------------------
# # TEXT CLEANING FUNCTION
# # ---------------------------------

# def cleanResume(text):

#     text = text.lower()

#     text = re.sub(r'http\S+', ' ', text)
#     text = re.sub(r'@\S+', ' ', text)
#     text = re.sub(r'[^a-zA-Z ]', ' ', text)
#     text = re.sub(r'\s+', ' ', text)

#     return text


# # ---------------------------------
# # EXTRACT TEXT FROM PDF
# # ---------------------------------

# def extract_pdf(uploaded_file):

#     text = ""

#     with pdfplumber.open(uploaded_file) as pdf:

#         for page in pdf.pages:

#             content = page.extract_text()

#             if content:
#                 text += content

#     return text


# # ---------------------------------
# # JOB ROLE PREDICTION
# # ---------------------------------

# def predict_resume(resume_text):

#     cleaned = cleanResume(resume_text)

#     vector = tfidf.transform([cleaned])

#     prediction = model.predict(vector)

#     category = le.inverse_transform(prediction)

#     return category[0]


# # ---------------------------------
# # KEYWORD / SKILL EXTRACTION
# # ---------------------------------

# def extract_keywords(text, top_n=20):

#     cleaned = cleanResume(text)

#     vector = tfidf.transform([cleaned])

#     feature_names = tfidf.get_feature_names_out()

#     scores = vector.toarray()[0]

#     word_scores = list(zip(feature_names, scores))

#     sorted_words = sorted(word_scores, key=lambda x: x[1], reverse=True)

#     keywords = [word for word, score in sorted_words[:top_n]]

#     return keywords


# # ---------------------------------
# # MATCHING SCORE
# # ---------------------------------

# def matching_score(resume_text, job_description):

#     cleaned_resume = cleanResume(resume_text)

#     cleaned_jd = cleanResume(job_description)

#     vectors = tfidf.transform([cleaned_resume, cleaned_jd])

#     similarity = cosine_similarity(vectors[0], vectors[1])[0][0]

#     score = round(similarity * 100, 2)

#     return score


# # ---------------------------------
# # STREAMLIT UI
# # ---------------------------------

# st.title("AI Resume Screening System")

# st.write("Upload resumes and compare them with a job description.")

# # Upload resumes
# resumes = st.file_uploader(
#     "Upload Resume(s)",
#     type=["pdf", "txt"],
#     accept_multiple_files=True
# )

# # Job description input
# job_description = st.text_area("Paste Job Description")


# if st.button("Analyze"):

#     if not resumes or job_description.strip() == "":
#         st.warning("Please upload resume(s) and provide job description")

#     else:

#         for resume in resumes:

#             st.subheader("Resume Analysis")

#             # --------------------------
#             # Extract resume text
#             # --------------------------

#             if resume.type == "application/pdf":
#                 resume_text = extract_pdf(resume)
#             else:
#                 resume_text = str(resume.read(), "utf-8")

#             # --------------------------
#             # Predict job role
#             # --------------------------

#             predicted_role = predict_resume(resume_text)

#             st.write("Predicted Job Role:", predicted_role)

#             # --------------------------
#             # Matching score
#             # --------------------------

#             score = matching_score(resume_text, job_description)

#             st.write("Matching Score:", score, "%")

#             # --------------------------
#             # Extract skills/keywords
#             # --------------------------

#             resume_skills = extract_keywords(resume_text)

#             jd_skills = extract_keywords(job_description)

#             # --------------------------
#             # Missing skills
#             # --------------------------

#             missing_skills = list(set(jd_skills) - set(resume_skills))

#             st.write("Extracted Resume Skills:", resume_skills)

#             st.write("Extracted Job Description Skills:", jd_skills)

#             st.write("Missing Skills:", missing_skills)

#             st.write("-----------------------------------")














import streamlit as st
import pickle
import pdfplumber
import re
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------
# LOAD TRAINED MODEL FILES
# ---------------------------------

model = pickle.load(open("resume_model.pkl", "rb"))
tfidf = pickle.load(open("tfidf_vectorizer.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))

# ---------------------------------
# MASTER SKILLS DATABASE
# (You can add more skills here)
# ---------------------------------

skills_db = [

# Programming Languages
"python","java","c","c++","javascript","typescript","r","matlab","go","swift","kotlin",

# Data Science
"machine learning","deep learning","data science","data analysis","statistics",
"data visualization","nlp","natural language processing","computer vision",
"time series","predictive modeling",

# Python Libraries
"numpy","pandas","matplotlib","seaborn","scikit learn","sklearn",
"tensorflow","keras","pytorch","xgboost","lightgbm",

# Databases
"sql","mysql","postgresql","mongodb","sqlite","oracle",

# Big Data
"hadoop","spark","pyspark","hive","kafka",

# Web Development
"html","css","bootstrap","react","angular","nodejs","flask","django",

# DevOps
"docker","kubernetes","jenkins","terraform","ansible",

# Cloud
"aws","azure","gcp","google cloud",

# ML Algorithms
"regression","classification","clustering","pca","knn","svm",
"decision tree","random forest","gradient boosting",

# Visualization
"tableau","power bi","excel","looker",

# Tools
"git","github","gitlab","linux","jira",

# Other Technologies
"api","rest api","microservices","etl","data warehouse","data mining"
]

# ---------------------------------
# TEXT CLEANING FUNCTION
# ---------------------------------

def cleanResume(text):

    text = text.lower()

    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'@\S+', ' ', text)
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)

    return text


# ---------------------------------
# EXTRACT TEXT FROM PDF
# ---------------------------------

def extract_pdf(uploaded_file):

    text = ""

    with pdfplumber.open(uploaded_file) as pdf:

        for page in pdf.pages:

            content = page.extract_text()

            if content:
                text += content

    return text


# ---------------------------------
# JOB ROLE PREDICTION
# ---------------------------------

def predict_resume(resume_text):

    cleaned = cleanResume(resume_text)

    vector = tfidf.transform([cleaned])

    prediction = model.predict(vector)

    category = le.inverse_transform(prediction)

    return category[0]


# ---------------------------------
# SKILL EXTRACTION
# ---------------------------------

def extract_skills(text):

    text = cleanResume(text)

    found_skills = []

    for skill in skills_db:

        if skill in text:
            found_skills.append(skill)

    return list(set(found_skills))


# ---------------------------------
# MATCHING SCORE
# ---------------------------------

def matching_score(resume_text, job_description):

    cleaned_resume = cleanResume(resume_text)

    cleaned_jd = cleanResume(job_description)

    vectors = tfidf.transform([cleaned_resume, cleaned_jd])

    similarity = cosine_similarity(vectors[0], vectors[1])[0][0]

    score = round(similarity * 100, 2)

    return score


# ---------------------------------
# STREAMLIT UI
# ---------------------------------

st.title("AI Resume Screening System")

st.write("Upload resume(s) and compare them with a job description.")

# Resume Upload
resumes = st.file_uploader(
    "Upload Resume(s)",
    type=["pdf","txt"],
    accept_multiple_files=True
)

# Job Description Input
job_description = st.text_area("Paste Job Description Here")


# ---------------------------------
# ANALYZE BUTTON
# ---------------------------------

if st.button("Analyze"):

    if not resumes or job_description.strip() == "":
        st.warning("Please upload resume(s) and provide job description")

    else:

        jd_skills = extract_skills(job_description)

        for resume in resumes:

            st.subheader("Resume Analysis")

            # Extract Resume Text
            if resume.type == "application/pdf":
                resume_text = extract_pdf(resume)
            else:
                resume_text = str(resume.read(), "utf-8")

            # Predict Job Role
            predicted_role = predict_resume(resume_text)

            st.write("Predicted Job Role:", predicted_role)

            # Matching Score
            score = matching_score(resume_text, job_description)

            st.write("Matching Score:", score,"%")
  
            # ---------------------------------
            # MATCHING SCORE PROGRESS BAR
            # ---------------------------------

            st.write("### Resume Matching Score")

            if score >= 75:
                color = "#4CAF50"   # Green
            elif score >= 50:
                color = "#FFC107"   # Yellow
            else:
                color = "#F44336"   # Red

            progress_bar = f"""
            <div style="width:100%; background-color:#e0e0e0; border-radius:10px;">
                <div style="
                    width:{score}%;
                    background-color:{color};
                    padding:12px;
                    border-radius:10px;
                    text-align:center;
                    color:white;
                    font-weight:bold;">
                    {score}%
                </div>
            </div>
            """

            st.markdown(progress_bar, unsafe_allow_html=True)



            # Extract Skills
            resume_skills = extract_skills(resume_text)

            # Missing Skills
            missing_skills = list(set(jd_skills) - set(resume_skills))

            # st.write("Extracted Resume Skills:", resume_skills)

            # st.write("Job Description Skills:", jd_skills)

            st.write("Missing Skills:", missing_skills)

            st.write("------------------------------------")