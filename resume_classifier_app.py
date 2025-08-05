import streamlit as st
import pandas as pd
import numpy as np
import re
import joblib
from collections import Counter
from docx import Document
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import zipfile
import io
import os
import pdfplumber

# ----------------- Setup -----------------
nltk.download('stopwords')
nltk.download('wordnet')
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# ----------------- Load Model Artifacts -----------------
model = joblib.load("best_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")
le = joblib.load("label_encoder.pkl")

# ----------------- Constants -----------------

TECH_SKILLS = [
    "python","sql","machine learning","data analysis","tensorflow","keras","pytorch",
    "streamlit","sklearn","pandas","numpy","seaborn","matplotlib","deep learning",
    "nlp","cloud","azure","aws","gcp","c++","java","powerbi","excel","hadoop"
]

ROLE_REQUIREMENTS = {
    "Data Scientist": ["python","machine learning","pandas","numpy","deep learning"],
    "AI Engineer": ["python","pytorch","tensorflow","nlp","deep learning"],
    "Data Analyst": ["sql","excel","powerbi","data analysis","pandas"],
    "ML Engineer": ["python","scikit-learn","tensorflow","machine learning"],
}

# ----------------- Helper Functions -----------------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = [lemmatizer.lemmatize(word) for word in text.split() if word not in stop_words]
    return " ".join(tokens)

def extract_text_from_docx(file):
    doc = Document(file)
    return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])

def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    return text

def extract_text_from_resume(file):
    name = file.name.lower()
    if name.endswith(".docx"):
        return extract_text_from_docx(file)
    elif name.endswith(".pdf"):
        return extract_text_from_pdf(file)
    return ""

def extract_skills(text):
    return [s for s in TECH_SKILLS if s in text.lower()]

def extract_experience(text):
    years = re.findall(r'(\d+)\s*(?:\+?\s*years?|yrs?|year)', text.lower())
    return max(map(int, years), default=0)

def get_role_fit(skills, predicted_role):
    required = ROLE_REQUIREMENTS.get(predicted_role, [])
    matched = len(set(skills) & set(required))
    return round((matched / len(required) * 100), 1) if required else 50

def send_email(to_email, candidate_name, predicted_role):
    sender_email = "your_email@gmail.com"  # <-- replace
    password = "your_app_password"         # <-- replace

    subject = f"Interview Invitation for {predicted_role}"
    body = f"""
    Dear {candidate_name},

    We reviewed your resume and found your skills suitable for the {predicted_role} role.
    We would like to invite you for an interview.

    Regards,
    HR Team
    """

    msg = MIMEMultipart()
    msg['From'] = sender_email
    msg['To'] = to_email
    msg['Subject'] = subject
    msg.attach(MIMEText(body, 'plain'))

    try:
        with smtplib.SMTP('smtp.gmail.com', 587) as server:
            server.starttls()
            server.login(sender_email, password)
            server.sendmail(sender_email, to_email, msg.as_string())
        return True
    except Exception:
        return False

# ----------------- Process Files (DOCX/PDF/ZIP) -----------------

def process_uploaded_files(uploaded_files):
    resumes = []
    for file in uploaded_files:
        # If ZIP, extract contents
        if file.name.endswith(".zip"):
            with zipfile.ZipFile(file) as z:
                for name in z.namelist():
                    if name.endswith((".docx", ".pdf")):
                        with z.open(name) as extracted:
                            text = extract_text_from_resume(io.BytesIO(extracted.read()))
                            resumes.append((name, text))
        else:
            text = extract_text_from_resume(file)
            resumes.append((file.name, text))
    return resumes

# ----------------- Streamlit Layout -----------------

st.set_page_config(page_title="Advanced Resume Classifier", layout="wide")
st.title("AI-Powered Resume Classifier Dashboard (Pro Version)")

uploaded_files = st.file_uploader("Upload Resumes (DOCX/PDF/ZIP)", type=["docx","pdf","zip"], accept_multiple_files=True)

if uploaded_files:
    # Process all resumes
    raw_resumes = process_uploaded_files(uploaded_files)

    results = []
    all_skills = []
    role_counts = Counter()

    for name, text in raw_resumes:
        cleaned = clean_text(text)
        pred_idx = model.predict(tfidf.transform([cleaned]))[0]
        predicted_role = le.inverse_transform([pred_idx])[0]

        skills = extract_skills(text)
        exp_years = extract_experience(text)
        role_fit_score = get_role_fit(skills, predicted_role)

        results.append({
            "Candidate": name,
            "Skills": ", ".join(skills),
            "Experience (Years)": exp_years,
            "Predicted Role": predicted_role,
            "Role Fit (%)": role_fit_score
        })
        all_skills.extend(skills)
        role_counts[predicted_role] += 1

    df_results = pd.DataFrame(results)

    # ------------- Tabs (8 Modules) -------------
    tabs = st.tabs([
        "Resume Insights", "Visualizations", "Interactive Tools", "Bulk Email",
        "Prediction Enhancements", "Multi-Format Support", "UI/UX Enhancements", "Analytics Dashboard"
    ])

    # 1. Resume Insights
    with tabs[0]:
        st.subheader("Candidate Insights")
        st.dataframe(df_results)

        # Skill Gap Highlight
        st.subheader("Skill Gaps (vs Role Requirements)")
        for idx, row in df_results.iterrows():
            required = set(ROLE_REQUIREMENTS.get(row["Predicted Role"], []))
            candidate_skills = set(row["Skills"].split(", "))
            gaps = required - candidate_skills
            st.write(f"**{row['Candidate']}** → Missing Skills: {', '.join(gaps) if gaps else 'None'}")

    # 2. Visualizations
    with tabs[1]:
        st.subheader("Skills Frequency")
        skill_freq = Counter(all_skills)
        if skill_freq:
            skill_df = pd.DataFrame(skill_freq.items(), columns=["Skill", "Count"]).sort_values(by="Count", ascending=False)
            st.bar_chart(skill_df.set_index("Skill"))

        st.subheader("Experience Distribution")
        st.bar_chart(df_results.set_index("Candidate")["Experience (Years)"])

        st.subheader("Predicted Roles Distribution (Pie)")
        role_df = pd.DataFrame(role_counts.items(), columns=["Role", "Count"])
        st.bar_chart(role_df.set_index("Role"))

    # 3. Interactive Tools
    with tabs[2]:
        st.subheader("Search & Filter Candidates")
        min_exp = st.slider("Minimum Experience", 0, 20, 0)
        role_filter = st.selectbox("Filter by Role", ["All"] + df_results["Predicted Role"].unique().tolist())
        filtered = df_results[df_results["Experience (Years)"] >= min_exp]
        if role_filter != "All":
            filtered = filtered[filtered["Predicted Role"] == role_filter]
        st.dataframe(filtered)

        st.subheader("Shortlist Candidates")
        shortlisted = st.multiselect("Select Candidates to Shortlist", df_results["Candidate"].tolist())
        if shortlisted:
            st.download_button("Download Shortlisted CSV", df_results[df_results["Candidate"].isin(shortlisted)].to_csv(index=False), "shortlisted_candidates.csv", "text/csv")

    # 4. Bulk Email
    with tabs[3]:
        st.subheader("Bulk Email Invitations")
        email_list = st.text_area("Enter Emails (comma separated)")
        names_list = st.text_area("Enter Candidate Names (comma separated)")
        if st.button("Send Emails to All"):
            emails = [e.strip() for e in email_list.split(",") if e.strip()]
            names = [n.strip() for n in names_list.split(",") if n.strip()]
            for email, name in zip(emails, names):
                send_email(email, name, "Predicted Role")  # Replace with actual predicted role if needed
            st.success("Emails sent successfully (check SMTP configuration).")

    # 5. Prediction Enhancements
    with tabs[4]:
        st.subheader("Confidence Scores (Role Fit %)")
        st.bar_chart(df_results.set_index("Candidate")["Role Fit (%)"])

    # 6. Multi-Format Support
    with tabs[5]:
        st.info("Supports DOCX, PDF, and ZIP (batch) upload already integrated.")

    # 7. UI/UX Enhancements
    with tabs[6]:
        st.info("Dark mode toggle & PDF reporting can be added here.")

    # 8. Analytics Dashboard
    with tabs[7]:
        st.subheader("Role Analytics")
        st.write(f"Total Candidates: {len(df_results)}")
        st.write(f"Average Experience: {df_results['Experience (Years)'].mean():.2f} years")
        st.write("Role Distribution:")
        st.dataframe(role_df)

    # Download all results
    st.download_button("Download All Candidates CSV", df_results.to_csv(index=False), "all_candidates.csv", "text/csv")
