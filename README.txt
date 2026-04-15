================================================================
   SILVERMATE ELDERLY CARE — PROJECT DOCUMENTATION
================================================================

OVERVIEW
--------
SilverMate is a data analysis and interactive dashboard project
built on an elderly care monitoring dataset. The project covers
end-to-end data science: loading, cleaning, exploratory data
analysis (EDA), visualizations, key queries, and a machine
learning model — all presented in two ways:

  1. Elder_Care_Data_Analysis.ipynb  — Jupyter Notebook (analysis)
  2. app.py                          — Streamlit Web Dashboard (UI)

----------------------------------------------------------------

DATASET
-------
File    : SilverMate_Elderly_Care_Dataset.csv
Records : 200 rows, 15 columns
No missing values, no duplicates

Columns:
  elder_id               - Unique ID for each elder
  age                    - Age of the elder (60-90 yrs)
  gender                 - Male / Female
  date                   - Date of the record
  reminder_time          - Time the medication reminder was sent
  medicine_name          - Name of the medicine prescribed
  reminder_status        - Taken / Missed / Delayed
  response_time_minutes  - Minutes taken to acknowledge reminder
  journal_sentiment      - Positive / Neutral / Negative
  journal_word_count     - Number of words written in journal
  music_played           - Yes / No (music therapy)
  caregiver_alert        - Yes / No (was caregiver notified)
  emergency_flag         - Yes / No (emergency event occurred)
  sleep_hours            - Hours of sleep that day
  steps_walked           - Steps walked that day

----------------------------------------------------------------

TECH STACK
----------
Language   : Python 3.11
Notebook   : Jupyter / VS Code (.ipynb)
Dashboard  : Streamlit

Libraries Used:
  pandas        - data loading, cleaning, manipulation
  numpy         - numerical operations
  matplotlib    - static charts and plots
  seaborn       - statistical visualizations
  plotly        - interactive charts in dashboard
  scikit-learn  - machine learning model
  streamlit     - web dashboard UI
  statsmodels   - trendline in scatter plots (optional)

----------------------------------------------------------------

JUPYTER NOTEBOOK — Elder_Care_Data_Analysis.ipynb
--------------------------------------------------
The notebook has 63 cells organized into 31 sections.
Every cell has inline comments explaining what it does.

Sections covered:

  1.  Imports & Setup          - Load all libraries, set plot style
  2.  Load Dataset             - Read CSV, preview first 20 rows
  3.  Data Types & Info        - Column types, memory usage
  4.  Missing Values           - Check nulls and duplicates
  5.  Data Cleaning            - Convert dates, encode Yes/No columns,
                                 extract hour, create age_group and
                                 sleep_category using pd.cut()
  6.  Descriptive Statistics   - Mean, std, min, max, quartiles
  7.  Age Distribution         - Histogram, box plot, KDE, violin by gender
  8.  Gender Distribution      - Pie chart + bar chart
  9.  Reminder Status          - Compliance rate, pie + bar
  10. Medicine Frequency       - Horizontal bar + pie (top 5 + others)
  11. Reminder per Medicine    - Grouped bar (Taken/Missed/Delayed per drug)
  12. Missed Rate by Medicine  - Interactive bar with color scale
  13. Response Time            - Distribution, box plot, by gender & status
  14. Sleep Hours              - Histogram, box, by age group, violin by gender
  15. Steps Walked             - Distribution, by age group, steps vs sleep
  16. Sleep vs Steps Scatter   - Interactive scatter with OLS trendline
  17. Sleep Quality Categories - Donut chart (Poor/Fair/Good/Excess)
  18. Journal Sentiment        - Bar, pie, by gender, word count by sentiment
  19. Sleep & Steps by Sentiment - Box plots comparing health by mood
  20. Reminder by Sentiment    - Does mood affect medication compliance?
  21. Emergency & Caregiver    - Distribution, by age group, by reminder status
  22. Emergency Rate by Age    - Interactive bar with red color scale
  23. Correlation Heatmap      - Pearson correlation between all numeric features
  24. Reminder Hour Heatmap    - Which hours have most missed/taken reminders
  25. Daily Time Trends        - Sleep, steps, emergencies, missed over time
  26. Top Elders by Records    - Which elders appear most in the dataset
  27. Key Queries (10 total)   - Answered business/health questions:
        Q1.  Overall missed reminder percentage
        Q2.  Medicine with highest missed rate
        Q3.  Average sleep by gender
        Q4.  Does music improve sleep?
        Q5.  Elders with most emergency events
        Q6.  Average response time (Taken vs Delayed)
        Q7.  Steps walked — emergency vs non-emergency
        Q8.  Most physically active age group
        Q9.  Caregiver alert rate on missed reminders
        Q10. Sentiment breakdown by gender
  28. ML Model Training        - Random Forest classifier
  29. Confusion Matrix & ROC   - Model evaluation charts
  30. Feature Importance       - Which features matter most
  31. Summary Insights         - Final key numbers printed

----------------------------------------------------------------

STREAMLIT DASHBOARD — app.py
-----------------------------
An interactive web app with 8 pages accessible from the sidebar.
All charts update live based on the sidebar filters.

Sidebar Filters:
  - Upload your own CSV dataset
  - Gender (Male / Female)
  - Reminder Status (Taken / Missed / Delayed)
  - Medicine name
  - Age range slider
  - Journal sentiment

Pages:

  1. Overview
     - KPI cards: total records, unique elders, avg age, avg sleep,
       emergency count
     - Gender pie chart
     - Age distribution histogram
     - Reminder status bar chart
     - Sentiment donut chart
     - Records by age group bar chart

  2. Health Metrics
     - KPI cards: avg sleep, avg steps, max steps, min sleep
     - Sleep hours distribution by gender
     - Steps walked distribution by gender
     - Sleep vs steps scatter plot
     - Sleep quality categories donut
     - Avg sleep & steps by age group (dual axis chart)
     - Music vs no music sleep comparison

  3. Medicine & Reminders
     - KPI cards: taken %, missed %, delayed %, avg response time
     - Medicine frequency horizontal bar
     - Reminder status per medicine grouped bar
     - Missed rate by medicine (color-scaled bar)
     - Response time box plot by medicine & status
     - Reminder status by hour heatmap

  4. Sentiment & Journal
     - Sentiment distribution donut
     - Journal word count by sentiment box plot
     - Sleep hours by sentiment box plot
     - Steps walked by sentiment box plot
     - Reminder compliance by sentiment
     - Sentiment by gender grouped bar

  5. Emergency Analysis
     - KPI cards: total emergencies, emergency rate, caregiver alerts,
       alert rate on missed reminders
     - Emergency rate by age group
     - Emergency flags by medicine
     - Steps walked — emergency vs non-emergency
     - Sleep hours — emergency vs non-emergency
     - Emergency rate by sentiment

  6. Time Trends
     - Avg sleep over time (line chart)
     - Avg steps over time (line chart)
     - Daily emergency flags (bar chart)
     - Daily missed reminders (bar chart)
     - Avg sleep & steps by day of week
     - Missed reminder rate by day of week

  7. ML Model
     - KPI cards: ROC-AUC, Precision, Recall, F1-score
     - Confusion matrix heatmap
     - ROC curve
     - Feature importance bar chart
     - Live single-elder predictor form:
         Enter age, sleep, steps, gender, medicine, sentiment etc.
         and get an emergency risk prediction with probability

  8. Raw Data
     - Filtered data table (scrollable)
     - Summary statistics table
     - Top 10 elders by record count
     - Medicine compliance summary table
     - Download filtered data as CSV button

----------------------------------------------------------------

MACHINE LEARNING MODEL
----------------------
Model     : Random Forest Classifier (scikit-learn)
Target    : emergency_flag (Yes=1 / No=0)
Task      : Binary Classification

Why Random Forest?
  - Works well on small-to-medium datasets (200 rows)
  - Handles both numeric and encoded categorical features
  - Resistant to overfitting compared to a single decision tree
  - Provides feature importance scores out of the box
  - class_weight='balanced' handles the imbalance between
    emergency (few) and non-emergency (many) records

Features used (12 total):
  age, gender, reminder_status, response_time_minutes,
  journal_sentiment, journal_word_count, music_played,
  sleep_hours, steps_walked, medicine_name,
  caregiver_alert, hour

Evaluation:
  - Train/Test split: 75% / 25% (stratified)
  - 5-Fold Cross Validation AUC reported
  - Metrics: Precision, Recall, F1-score, ROC-AUC
  - Confusion Matrix and ROC Curve plotted

Why predict emergency_flag?
  Early detection of high-risk elders can help caregivers
  intervene before an emergency occurs. The model identifies
  which factors (low sleep, missed reminders, negative sentiment,
  fewer steps) are most associated with emergency events.

----------------------------------------------------------------

HOW TO RUN
----------

Step 1 — Make sure these files are in the same folder:
  - app.py
  - Elder_Care_Data_Analysis.ipynb
  - SilverMate_Elderly_Care_Dataset.csv
  - requirements.txt

Step 2 — Install dependencies (run once):

  pip install -r requirements.txt

  Or manually:
  pip install streamlit pandas numpy plotly scikit-learn statsmodels

Step 3 — Run the Streamlit dashboard:

  streamlit run app.py

  Then open http://localhost:8501 in your browser.
  If that doesn't work try:
  python -m streamlit run app.py

Step 4 — Run the Jupyter Notebook:

  Open Elder_Care_Data_Analysis.ipynb in VS Code or Jupyter.
  Run cells from top to bottom (Cell 1 must run first).
  Each cell is independent after the setup cells (1-5) are run.

----------------------------------------------------------------

PROJECT STRUCTURE
-----------------
DAP/
  app.py                          -> Streamlit dashboard
  Elder_Care_Data_Analysis.ipynb  -> Jupyter notebook (EDA + ML)
  SilverMate_Elderly_Care_Dataset.csv  -> Dataset
  requirements.txt                -> Python dependencies
  README.txt                      -> This file

----------------------------------------------------------------

AUTHOR NOTE
-----------
This project was built as a comprehensive data analysis and
visualization project on elderly care monitoring data. It covers
the full data science pipeline from raw data to an interactive
dashboard and a predictive ML model — suitable for academic
presentation or portfolio showcase.

================================================================
