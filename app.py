import re
from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from docx import Document
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

# A starter skill dictionary. Add skills relevant to your target jobs here.
SKILL_DICTIONARY = [
    "python", "java", "c", "c++", "javascript", "typescript",
    "html", "css", "react", "angular", "node.js", "express",
    "sql", "mysql", "sqlite", "mongodb", "postgresql",
    "pandas", "numpy", "matplotlib", "scikit-learn", "machine learning",
    "deep learning", "artificial intelligence", "data analysis",
    "data visualization", "power bi", "tableau", "excel",
    "git", "github", "docker", "aws", "azure",
    "communication", "teamwork", "leadership", "problem solving",
    "project management", "critical thinking", "time management",
    "spring boot", "rest api", "flask", "django", "streamlit",
    "nlp", "natural language processing", "tensorflow", "pytorch"
]

def extract_text(uploaded_file):
    """Extract text from a PDF or DOCX file held in memory."""
    file_bytes = uploaded_file.getvalue()
    filename = uploaded_file.name.lower()

    if filename.endswith(".pdf"):
        reader = PdfReader(BytesIO(file_bytes))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return "\n".join(pages)

    if filename.endswith(".docx"):
        document = Document(BytesIO(file_bytes))
        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
        # Also include text in tables, which are common in resumes.
        for table in document.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        paragraphs.append(cell.text)
        return "\n".join(paragraphs)

    raise ValueError("Unsupported file type. Please upload a PDF or DOCX file.")

def extract_email(text):
    match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    return match.group(0) if match else "Not found"

def extract_phone(text):
    # Simple international/Indian-friendly phone pattern; verify manually.
    matches = re.findall(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)", text)
    for value in matches:
        digits = re.sub(r"\D", "", value)
        if 10 <= len(digits) <= 13:
            return value.strip()
    return "Not found"

def extract_skills(text):
    normalized = text.lower()
    found = []
    for skill in SKILL_DICTIONARY:
        pattern = r"(?<![a-z0-9])" + re.escape(skill.lower()) + r"(?![a-z0-9])"
        if re.search(pattern, normalized):
            found.append(skill)
    return sorted(set(found))

def calculate_similarity(resume_text, job_text):
    """Calculate TF-IDF cosine similarity between resume and job description."""
    if not resume_text.strip() or not job_text.strip():
        return 0.0
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        matrix = vectorizer.fit_transform([resume_text, job_text])
        score = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
        return round(float(score) * 100, 1)
    except ValueError:
        return 0.0

def calculate_skill_match(resume_skills, required_skills):
    if not required_skills:
        return 0.0
    matched = set(resume_skills).intersection(required_skills)
    return round(len(matched) / len(set(required_skills)) * 100, 1)

def calculate_resume_quality(text, skills):
    """A transparent checklist-style score, not an ML prediction."""
    checks = {
        "Has a reasonable amount of text": len(text.split()) >= 100,
        "Contains an email address": extract_email(text) != "Not found",
        "Contains a phone number": extract_phone(text) != "Not found",
        "Mentions at least 3 recognized skills": len(skills) >= 3,
        "Mentions education": bool(re.search(r"\b(education|degree|bachelor|master|university|college)\b", text, re.I)),
        "Mentions experience or projects": bool(re.search(r"\b(experience|internship|projects|project)\b", text, re.I)),
    }
    score = round(sum(checks.values()) / len(checks) * 100)
    return score, checks

def make_suggestions(text, resume_skills, missing_skills, checks):
    suggestions = []
    if len(text.split()) < 100:
        suggestions.append("Your resume text looks short. Add relevant education, projects, experience, and skills where appropriate.")
    if extract_email(text) == "Not found":
        suggestions.append("Add a professional email address.")
    if extract_phone(text) == "Not found":
        suggestions.append("Add a contact phone number if you want recruiters to reach you.")
    if not re.search(r"\b(projects?|internship|experience)\b", text, re.I):
        suggestions.append("Add a Projects, Internship, or Experience section with your contributions and outcomes.")
    if not re.search(r"\b(education|degree|bachelor|master|university|college)\b", text, re.I):
        suggestions.append("Add an Education section with your qualification and institution.")
    if missing_skills:
        suggestions.append("If you genuinely have these job-related skills, include evidence of them in your resume: " + ", ".join(missing_skills[:12]) + ".")
    if not suggestions:
        suggestions.append("Your resume passed the basic checks. Tailor the wording and project evidence to each job description.")
    return suggestions

st.title("📄 AI Resume Analyzer")
st.write("Upload a resume and compare it with a job description to identify relevant skills and improvement areas.")
st.caption("Privacy note: this app processes the uploaded file in memory during the session. It does not save the original resume to disk.")

with st.sidebar:
    st.header("How to use")
    st.markdown(
        "1. Upload a PDF or DOCX resume.\n"
        "2. Paste a job description.\n"
        "3. Click **Analyze Resume**.\n"
        "4. Review the match, skills, and suggestions."
    )
    st.warning("Scanned/image-only PDFs may not contain extractable text. Use a text-based PDF or DOCX.")

col1, col2 = st.columns([1, 1])
with col1:
    resume_file = st.file_uploader("Upload your resume", type=["pdf", "docx"])
with col2:
    job_description = st.text_area(
        "Paste the job description",
        height=220,
        placeholder="Paste the job role, responsibilities, and required skills here..."
    )

analyze = st.button("🔍 Analyze Resume", type="primary", use_container_width=True)

if analyze:
    if resume_file is None:
        st.error("Please upload a PDF or DOCX resume.")
    elif not job_description.strip():
        st.error("Please paste a job description.")
    else:
        try:
            with st.spinner("Reading and analyzing your resume..."):
                resume_text = extract_text(resume_file)

            if not resume_text.strip():
                st.error("No selectable text was found. If this is a scanned PDF, convert it to a text-based PDF or DOCX and try again.")
            else:
                resume_skills = extract_skills(resume_text)
                job_skills = extract_skills(job_description)
                matched_skills = sorted(set(resume_skills).intersection(job_skills))
                missing_skills = sorted(set(job_skills) - set(resume_skills))

                similarity = calculate_similarity(resume_text, job_description)
                skill_match = calculate_skill_match(resume_skills, job_skills)
                quality_score, quality_checks = calculate_resume_quality(resume_text, resume_skills)
                suggestions = make_suggestions(resume_text, resume_skills, missing_skills, quality_checks)

                st.success("Resume analysis completed.")
                st.subheader("Analysis overview")
                m1, m2, m3 = st.columns(3)
                m1.metric("Text similarity", f"{similarity}%")
                m2.metric("Required skill match", f"{skill_match}%")
                m3.metric("Basic resume checklist", f"{quality_score}%")

                st.caption(
                    "These are screening aids, not hiring decisions. Text similarity is not the same "
                    "as candidate suitability, and the checklist score is rule-based."
                )

                st.subheader("Contact information detected")
                c1, c2 = st.columns(2)
                c1.write("**Email:** " + extract_email(resume_text))
                c2.write("**Phone:** " + extract_phone(resume_text))

                st.subheader("Skills analysis")
                s1, s2 = st.columns(2)
                with s1:
                    st.markdown("**Skills found in resume**")
                    if resume_skills:
                        st.write(", ".join(resume_skills))
                    else:
                        st.info("No skills from the built-in dictionary were detected.")
                with s2:
                    st.markdown("**Skills found in job description**")
                    if job_skills:
                        st.write(", ".join(job_skills))
                    else:
                        st.info("No skills from the built-in dictionary were detected in the job description.")

                st.markdown("**Matched skills**")
                st.success(", ".join(matched_skills) if matched_skills else "No matched skills detected.")
                st.markdown("**Potentially missing skills**")
                st.warning(", ".join(missing_skills) if missing_skills else "No missing skills detected from the built-in dictionary.")

                st.subheader("Resume checklist")
                for item, passed in quality_checks.items():
                    st.write(("✅ " if passed else "⚠️ ") + item)

                st.subheader("Suggestions to improve")
                for suggestion in suggestions:
                    st.write("• " + suggestion)

                chart_data = pd.DataFrame({
                    "Metric": ["Text similarity", "Skill match", "Resume checklist"],
                    "Score": [similarity, skill_match, quality_score]
                })
                fig, ax = plt.subplots()
                ax.bar(chart_data["Metric"], chart_data["Score"])
                ax.set_ylim(0, 100)
                ax.set_ylabel("Score (%)")
                ax.set_title("Resume analysis scores")
                plt.xticks(rotation=12)
                st.pyplot(fig)
                plt.close(fig)

                report = [
                    "AI RESUME ANALYZER - REPORT",
                    f"File: {resume_file.name}",
                    f"Text similarity: {similarity}%",
                    f"Required skill match: {skill_match}%",
                    f"Basic resume checklist: {quality_score}%",
                    "",
                    "RESUME SKILLS:",
                    ", ".join(resume_skills),
                    "",
                    "JOB DESCRIPTION SKILLS:",
                    ", ".join(job_skills),
                    "",
                    "MATCHED SKILLS:",
                    ", ".join(matched_skills),
                    "",
                    "POTENTIALLY MISSING SKILLS:",
                    ", ".join(missing_skills),
                    "",
                    "SUGGESTIONS:",
                    *[f"- {item}" for item in suggestions],
                    "",
                    "Note: This report is an automated aid, not a hiring decision."
                ]
                st.download_button(
                    "⬇️ Download analysis report",
                    data="\n".join(report),
                    file_name="resume_analysis_report.txt",
                    mime="text/plain"
                )

                with st.expander("View extracted resume text"):
                    st.text(resume_text[:12000])
                    if len(resume_text) > 12000:
                        st.caption("Only the first 12,000 characters are shown here.")
        except Exception as exc:
            st.error(f"Could not analyze this file: {exc}")

st.divider()
st.caption("Student project | Python • Streamlit • NLP • Scikit-learn")
