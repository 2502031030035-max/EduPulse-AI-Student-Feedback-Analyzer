# AI Student Feedback Analyzer

## Project overview
This beginner-friendly project uses Natural Language Processing (NLP) and Machine Learning to classify student feedback into **Positive**, **Negative**, or **Neutral** categories.

## Concepts demonstrated
- NLP: text is converted into numeric features using TF-IDF.
- Machine Learning: Logistic Regression learns patterns from labelled examples.
- Model evaluation: a held-out test split is used to print accuracy and a classification report.
- User interface: Streamlit provides a simple interactive web app.
- Prompt engineering / GenAI extension: see the extension ideas below. The core project does not pretend to call a GenAI service.

## Folder structure
- `app.py` — interactive Streamlit application
- `train_model.py` — trains and saves the model
- `data/feedback.csv` — small sample dataset
- `requirements.txt` — Python dependencies
- `PROJECT_REPORT.md` — report content for submission
- `PRESENTATION_OUTLINE.md` — suggested presentation slides

## Run on your computer
1. Install Python 3.10 or newer.
2. Extract this ZIP file.
3. Open a terminal in the extracted `student_feedback_analyzer` folder.
4. Create and activate a virtual environment (recommended):
   - Windows: `py -m venv .venv` then `.venv\\Scripts\\activate`
   - macOS/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
5. Install dependencies: `pip install -r requirements.txt`
6. Train the model: `python train_model.py`
7. Start the app: `streamlit run app.py`
8. Open the local URL shown in the terminal (usually `http://localhost:8501`).

The app can also train the model automatically the first time it starts if the saved model file is missing.

## How to demonstrate
Try these sample inputs:
- Positive: "The trainer explains every topic clearly and the practical sessions are useful."
- Negative: "The class is confusing and the website keeps failing."
- Neutral: "The session covered the expected topics and I completed the activity."

## Important limitations
- The included dataset is small and manually prepared for demonstration.
- Real-world sentiment depends on context, sarcasm, language, and spelling.
- Do not use this demo model to make high-stakes decisions about students, teachers, or institutions.
- A high confidence score does not guarantee a correct prediction.

## Improvements
1. Collect more feedback with permission and remove personal information.
2. Add Gujarati/Hinglish examples and evaluate them separately.
3. Add charts showing sentiment distribution.
4. Add a GenAI feature using an approved model/API to summarize recurring feedback themes. If you add this, disclose the model and do not send personal data without permission.
5. Use IBM Bob or another vibe-coding assistant to ask for UI improvements, explain errors, and generate test cases. Review and test every change yourself.
