# AI Resume Analyzer and Job Recommendation System

A beginner-friendly Python + Streamlit project that extracts text from PDF/DOCX resumes, identifies skills, compares resume text with a job description using TF-IDF cosine similarity, and provides improvement suggestions.

## Features
- Upload PDF and DOCX resumes
- Extract text from uploaded files
- Detect email and phone number using patterns
- Identify skills using a starter skill dictionary
- Compare resume and job description using TF-IDF cosine similarity
- Calculate required-skill coverage
- Display missing and matched skills
- Show a transparent checklist-style resume score
- Provide improvement suggestions
- Download a text analysis report

## Project structure
```text
AI_Resume_Analyzer/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Requirements
- Python 3.10 or newer
- VS Code
- Internet connection for installing libraries

## Setup on macOS
1. Install Python from https://www.python.org/downloads/ if it is not already installed.
2. Open this project folder in VS Code.
3. In VS Code choose Terminal > New Terminal.
4. Check Python:
   ```bash
   python3 --version
   ```
5. Create a virtual environment:
   ```bash
   python3 -m venv .venv
   ```
6. Activate it:
   ```bash
   source .venv/bin/activate
   ```
7. Install packages:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
8. Run:
   ```bash
   python -m streamlit run app.py
   ```
9. Open the local URL shown in the terminal, usually http://localhost:8501 .

## How to use
1. Upload a text-based PDF or DOCX resume.
2. Paste the job description.
3. Click Analyze Resume.
4. Review the similarity, skill match, matched skills, missing skills, checklist, and suggestions.
5. Download the report.

## How the analysis works
- PDF text extraction: pypdf
- DOCX text extraction: python-docx
- Skill detection: keyword matching against the editable `SKILL_DICTIONARY` in `app.py`
- Job text similarity: Scikit-learn TF-IDF vectors and cosine similarity
- Resume checklist: transparent rule-based checks

Important: TF-IDF cosine similarity is a text similarity method, not a trained hiring model. Skill extraction depends on the dictionary and can miss synonyms or skills not listed. The checklist score is rule-based and does not measure a candidate's actual ability. Do not use this app to make automated hiring decisions.

## Privacy and limitations
The uploaded file is processed in memory and is not saved by this application. Do not upload confidential resumes to public services. Scanned/image-only PDFs may not yield text because OCR is not included. Contact details are extracted with simple patterns and should be checked manually.

## Testing checklist
- Upload a valid text-based PDF.
- Upload a valid DOCX.
- Try without uploading a resume.
- Try with an empty job description.
- Test a resume with no recognized skills.
- Confirm matched and missing skills are displayed.
- Download the analysis report.
- Try a scanned PDF and confirm the app explains when no text can be extracted.

## Future enhancements
- OCR for scanned resumes
- Expand skill dictionary and synonym mapping
- Resume section detection
- Compare against multiple job descriptions
- PDF report export
- Optional database and user accounts

## Author
Student project | Codomax Internship – Module 6
