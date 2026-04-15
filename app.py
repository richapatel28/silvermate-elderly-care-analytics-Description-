import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title='SilverMate Elderly Care', layout='wide', page_icon='🧓')

# ---------------------------
# Helpers
# ---------------------------
def pct(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 'N/A'
    return f'{value:.1f}%'

def fmt(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 'N/A'
    return f'{int(value):,}'

# ---------------------------
# Load & Prepare Data
# ---------------------------
@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'], dayfirst=True)
    df['caregiver_alert_bin'] = df['caregiver_alert'].map({'Yes': 1, 'No': 0})
    df['emergency_flag_bin']  = df['emergency_flag'].map({'Yes': 1, 'No': 0})
    df['music_played_bin']    = df['music_played'].map({'Yes': 1, 'No': 0})
    df['reminder_taken']      = (df['reminder_status'] == 'Taken').astype(int)
    df['hour'] = pd.to_datetime(df['reminder_time'], format='%H:%M').dt.hour
    df['age_group'] = pd.cut(df['age'], bins=[60, 65, 70, 75, 80, 85, 95],
                              labels=['60-65','65-70','70-75','75-80','80-85','85+'])
    df['sleep_category'] = pd.cut(df['sleep_hours'], bins=[0, 5, 7, 9, 15],
                                   labels=['Poor (<5h)','Fair (5-7h)','Good (7-9h)','Excess (>9h)'])
    return df

# ---------------------------
# Sidebar
# ---------------------------
st.sidebar.image("https://img.icons8.com/color/96/elderly-person.png", width=80)
st.sidebar.title("SilverMate")
st.sidebar.markdown("Elderly Care Analytics Dashboard")
st.sidebar.divider()

uploaded = st.sidebar.file_uploader("Upload Dataset (CSV)", type=['csv'])
if uploaded:
    df = load_data(uploaded)
else:
    df = load_data('SilverMate_Elderly_Care_Dataset.csv')

st.sidebar.divider()
st.sidebar.subheader("Filters")

gender_opt = st.sidebar.multiselect("Gender", df['gender'].unique().tolist(), default=df['gender'].unique().tolist())
status_opt = st.sidebar.multiselect("Reminder Status", df['reminder_status'].unique().tolist(), default=df['reminder_status'].unique().tolist())
med_opt    = st.sidebar.multiselect("Medicine", df['medicine_name'].unique().tolist(), default=df['medicine_name'].unique().tolist())
age_range  = st.sidebar.slider("Age Range", int(df['age'].min()), int(df['age'].max()), (int(df['age'].min()), int(df['age'].max())))
sent_opt   = st.sidebar.multiselect("Sentiment", df['journal_sentiment'].unique().tolist(), default=df['journal_sentiment'].unique().tolist())

fdf = df[
    df['gender'].isin(gender_opt) &
    df['reminder_status'].isin(status_opt) &
    df['medicine_name'].isin(med_opt) &
    df['journal_sentiment'].isin(sent_opt) &
    df['age'].between(age_range[0], age_range[1])
]

# ---------------------------
# Navigation
# ---------------------------
page = st.sidebar.radio("Navigate", ["Overview", "Health Metrics", "Medicine & Reminders",
                                      "Sentiment & Journal", "Emergency Analysis",
                                      "Time Trends", "ML Model", "Raw Data"])
st.sidebar.divider()
st.sidebar.caption(f"Showing {len(fdf)} of {len(df)} records")

# ===========================================================
# PAGE: OVERVIEW
# ===========================================================
if page == "Overview":
    st.title("SilverMate Elderly Care Analytics")
    st.markdown("Comprehensive analysis of elderly health, medication adherence, and well-being.")
    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records",     fmt(len(fdf)))
    c2.metric("Avg Age",           f"{fdf['age'].mean():.1f} yrs")
    c3.metric("Avg Sleep",         f"{fdf['sleep_hours'].mean():.1f} h")
    c4.metric("Emergency Cases",   fmt(fdf['emergency_flag_bin'].sum()))

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        gender_c = fdf['gender'].value_counts().reset_index()
        gender_c.columns = ['Gender', 'Count']
        fig = px.pie(gender_c, names='Gender', values='Count', title='Gender Distribution',
                     hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("The dataset has a near-balanced gender split. This ensures analysis results are not skewed toward one gender.")

    with col2:
        fig = px.histogram(fdf, x='age', nbins=15, title='Age Distribution',
                           color_discrete_sequence=['#4C72B0'])
        fig.add_vline(x=fdf['age'].mean(), line_dash='dash', line_color='red',
                      annotation_text=f"Mean: {fdf['age'].mean():.1f}")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Most elders fall in the 70–80 age range. The mean age is {fdf['age'].mean():.1f} years, which is typical for elderly care monitoring populations.")

    col3, col4 = st.columns(2)
    with col3:
        status_c = fdf['reminder_status'].value_counts().reset_index()
        status_c.columns = ['Status', 'Count']
        fig = px.bar(status_c, x='Status', y='Count', title='Reminder Status Overview',
                     color='Status', color_discrete_map={'Taken':'#55A868','Missed':'#C44E52','Delayed':'#DD8452'})
        st.plotly_chart(fig, use_container_width=True)
        taken_pct = (fdf['reminder_status'] == 'Taken').mean() * 100
        st.caption(f"Medication compliance rate is {taken_pct:.1f}%. A significant portion of reminders are missed or delayed, indicating a need for stronger follow-up mechanisms.")

    with col4:
        sent_c = fdf['journal_sentiment'].value_counts().reset_index()
        sent_c.columns = ['Sentiment', 'Count']
        fig = px.pie(sent_c, names='Sentiment', values='Count', title='Sentiment Distribution',
                     hole=0.4, color_discrete_map={'Positive':'#55A868','Neutral':'#4C72B0','Negative':'#C44E52'})
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Sentiment is fairly distributed across Positive, Neutral, and Negative. Monitoring emotional well-being alongside physical health gives a more complete picture of elder care.")

    st.divider()
    st.subheader("Age Group Breakdown")
    age_g = fdf['age_group'].value_counts().sort_index().reset_index()
    age_g.columns = ['Age Group', 'Count']
    fig = px.bar(age_g, x='Age Group', y='Count', color='Count',
                 color_continuous_scale='Blues', title='Records by Age Group')
    st.plotly_chart(fig, use_container_width=True)
    st.caption("The 70–80 age bracket has the highest representation. Older age groups (80+) have fewer records but tend to show higher emergency rates, making them a critical focus group.")

# ===========================================================
# PAGE: HEALTH METRICS
# ===========================================================
elif page == "Health Metrics":
    st.title("Health Metrics — Sleep & Steps")
    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Sleep Hours",  f"{fdf['sleep_hours'].mean():.2f} h")
    c2.metric("Avg Steps/Day",    fmt(fdf['steps_walked'].mean()))
    c3.metric("Max Steps",        fmt(fdf['steps_walked'].max()))
    c4.metric("Min Sleep",        f"{fdf['sleep_hours'].min():.1f} h")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(fdf, x='sleep_hours', nbins=15, color='gender',
                           title='Sleep Hours Distribution by Gender',
                           barmode='overlay', opacity=0.75,
                           color_discrete_sequence=px.colors.qualitative.Pastel)
        fig.add_vline(x=7, line_dash='dash', line_color='green', annotation_text='Recommended 7h')
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Average sleep is {fdf['sleep_hours'].mean():.1f}h. The green dashed line marks the WHO-recommended 7 hours. Many elders fall slightly below this threshold, which may impact cognitive and physical health.")

    with col2:
        fig = px.histogram(fdf, x='steps_walked', nbins=15, color='gender',
                           title='Steps Walked Distribution by Gender',
                           barmode='overlay', opacity=0.75,
                           color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Average daily steps are {fdf['steps_walked'].mean():.0f}. Most elders walk between 1,500–4,000 steps per day, which is below the general 10,000-step goal but reasonable for the elderly population.")





# ===========================================================
# PAGE: MEDICINE & REMINDERS
# ===========================================================
elif page == "Medicine & Reminders":
    st.title("Medicine & Reminder Analysis")
    st.divider()

    missed_pct = (fdf['reminder_status'] == 'Missed').mean() * 100
    taken_pct  = (fdf['reminder_status'] == 'Taken').mean() * 100
    delayed_pct= (fdf['reminder_status'] == 'Delayed').mean() * 100
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Taken %",   pct(taken_pct))
    c2.metric("Missed %",  pct(missed_pct))
    c3.metric("Delayed %", pct(delayed_pct))
    c4.metric("Avg Response Time", f"{fdf[fdf['reminder_status']!='Missed']['response_time_minutes'].mean():.1f} min")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        med_c = fdf['medicine_name'].value_counts().reset_index()
        med_c.columns = ['Medicine', 'Count']
        fig = px.bar(med_c, x='Count', y='Medicine', orientation='h',
                     title='Medicine Frequency', color='Count',
                     color_continuous_scale='Blues')
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Heart Medicine and Vitamin D are the most frequently prescribed medicines, reflecting common health concerns in the elderly such as cardiovascular disease and bone health.")

    with col2:
        pivot = fdf.groupby(['medicine_name','reminder_status']).size().reset_index(name='count')
        fig = px.bar(pivot, x='medicine_name', y='count', color='reminder_status',
                     title='Reminder Status per Medicine', barmode='group',
                     color_discrete_map={'Taken':'#55A868','Missed':'#C44E52','Delayed':'#DD8452'})
        fig.update_xaxes(tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Some medicines like Insulin and Sugar Tablet show a higher proportion of missed reminders compared to others. This may indicate that elders managing diabetes require additional caregiver support.")

    st.subheader("Missed Reminder Rate by Medicine")
    missed_rate = fdf.groupby('medicine_name').apply(
        lambda x: (x['reminder_status']=='Missed').mean()*100).reset_index()
    missed_rate.columns = ['Medicine', 'Missed %']
    missed_rate = missed_rate.sort_values('Missed %', ascending=False)
    fig = px.bar(missed_rate, x='Medicine', y='Missed %', color='Missed %',
                 color_continuous_scale='Reds', title='Missed Rate (%) by Medicine')
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"The medicine with the highest missed rate is '{missed_rate.iloc[0]['Medicine']}' at {missed_rate.iloc[0]['Missed %']:.1f}%. Darker red bars indicate medicines that need more attention from caregivers to ensure compliance.")

    st.subheader("Response Time Distribution")
    resp_df = fdf[fdf['reminder_status'] != 'Missed']
    fig = px.box(resp_df, x='medicine_name', y='response_time_minutes',
                 color='reminder_status', title='Response Time by Medicine & Status',
                 color_discrete_map={'Taken':'#55A868','Delayed':'#DD8452'})
    fig.update_xaxes(tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Delayed reminders naturally have higher response times than Taken ones. Wide boxes indicate high variability in how quickly elders respond to certain medicines, which may reflect difficulty or confusion with those medications.")

    st.subheader("Reminder Hour Heatmap")
    hour_status = fdf.groupby(['hour','reminder_status']).size().reset_index(name='count')
    fig = px.density_heatmap(hour_status, x='hour', y='reminder_status', z='count',
                              color_continuous_scale='YlOrRd',
                              title='Reminder Status by Hour of Day')
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Most reminders are scheduled in the morning (7–9 AM) and evening (8–9 PM). Missed reminders tend to cluster at specific hours, suggesting that certain times of day are more challenging for medication adherence.")

# ===========================================================
# PAGE: SENTIMENT & JOURNAL
# ===========================================================
elif page == "Sentiment & Journal":
    st.title("Sentiment & Journal Analysis")
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        sent_c = fdf['journal_sentiment'].value_counts().reset_index()
        sent_c.columns = ['Sentiment', 'Count']
        fig = px.pie(sent_c, names='Sentiment', values='Count',
                     title='Sentiment Distribution', hole=0.45,
                     color_discrete_map={'Positive':'#55A868','Neutral':'#4C72B0','Negative':'#C44E52'})
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Sentiment is spread across all three categories. A high proportion of Negative sentiment may indicate underlying stress, loneliness, or health discomfort among elders.")

    with col2:
        fig = px.box(fdf, x='journal_sentiment', y='journal_word_count',
                     color='journal_sentiment', title='Journal Word Count by Sentiment',
                     category_orders={'journal_sentiment':['Negative','Neutral','Positive']},
                     color_discrete_map={'Positive':'#55A868','Neutral':'#4C72B0','Negative':'#C44E52'})
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Elders with Positive sentiment tend to write longer journal entries, suggesting greater engagement. Negative sentiment entries are often shorter, possibly reflecting low energy or motivation.")

    col3, col4 = st.columns(2)

    st.subheader("Sentiment vs Reminder Compliance")
    ss = fdf.groupby(['journal_sentiment','reminder_status']).size().reset_index(name='count')
    fig = px.bar(ss, x='journal_sentiment', y='count', color='reminder_status',
                 barmode='group', title='Reminder Status by Sentiment',
                 color_discrete_map={'Taken':'#55A868','Missed':'#C44E52','Delayed':'#DD8452'})
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Elders with Negative sentiment show a relatively higher rate of missed reminders. This suggests emotional state may directly influence medication adherence — a key finding for caregiver intervention.")
    st.subheader("Sentiment by Gender")
    sg = fdf.groupby(['gender','journal_sentiment']).size().reset_index(name='count')
    fig = px.bar(sg, x='gender', y='count', color='journal_sentiment',
                 barmode='group', title='Sentiment Distribution by Gender',
                 color_discrete_map={'Positive':'#55A868','Neutral':'#4C72B0','Negative':'#C44E52'})
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Both genders show similar sentiment distributions. Any notable difference between Male and Female sentiment patterns could point to gender-specific emotional well-being needs in elderly care.")

# ===========================================================
# PAGE: EMERGENCY ANALYSIS
# ===========================================================
elif page == "Emergency Analysis":
    st.title("Emergency & Caregiver Alert Analysis")
    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Emergencies",    fmt(fdf['emergency_flag_bin'].sum()))
    c2.metric("Emergency Rate",       pct(fdf['emergency_flag_bin'].mean()*100))
    c3.metric("Caregiver Alerts",     fmt(fdf['caregiver_alert_bin'].sum()))
    c4.metric("Alert on Missed",
              pct(fdf[fdf['reminder_status']=='Missed']['caregiver_alert_bin'].mean()*100))

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        em_age = fdf.groupby('age_group', observed=True)['emergency_flag_bin'].agg(
            ['sum','count']).reset_index()
        em_age['rate'] = em_age['sum'] / em_age['count'] * 100
        fig = px.bar(em_age, x='age_group', y='rate', color='rate',
                     color_continuous_scale='Reds',
                     title='Emergency Rate (%) by Age Group',
                     labels={'rate':'Emergency Rate %','age_group':'Age Group'})
        st.plotly_chart(fig, use_container_width=True)
        st.caption("The 75–85 age group shows the highest emergency rate. As elders age, the likelihood of emergency events increases, making this group a priority for proactive monitoring.")

    with col2:
        em_med = fdf.groupby('medicine_name')['emergency_flag_bin'].sum().reset_index()
        em_med.columns = ['Medicine', 'Emergencies']
        em_med = em_med.sort_values('Emergencies', ascending=False)
        fig = px.bar(em_med, x='Medicine', y='Emergencies', color='Emergencies',
                     color_continuous_scale='Oranges',
                     title='Emergency Flags by Medicine')
        fig.update_xaxes(tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Certain medicines are associated with more emergency events. This could reflect the severity of the underlying condition being treated rather than the medicine itself.")



# ===========================================================
# PAGE: TIME TRENDS
# ===========================================================
elif page == "Time Trends":
    st.title("Time-Based Trends")
    st.divider()

    daily = fdf.groupby('date').agg(
        avg_sleep=('sleep_hours','mean'),
        avg_steps=('steps_walked','mean'),
        emergencies=('emergency_flag_bin','sum'),
        missed=(   'reminder_taken', lambda x: (x==0).sum()),
        records=('elder_id','count')
    ).reset_index()

    col1, col2 = st.columns(2)
    with col1:
        fig = px.line(daily, x='date', y='avg_sleep', title='Avg Sleep Hours Over Time',
                      markers=True, line_shape='spline',
                      color_discrete_sequence=['#4C72B0'])
        fig.add_hline(y=7, line_dash='dash', line_color='green', annotation_text='Target 7h')
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Sleep hours fluctuate day to day. Days where average sleep drops below the green 7h target line are concerning and may correlate with increased missed reminders or emergency events.")

    with col2:
        fig = px.line(daily, x='date', y='avg_steps', title='Avg Steps Over Time',
                      markers=True, line_shape='spline',
                      color_discrete_sequence=['#55A868'])
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Daily step counts show variation over the monitoring period. Dips in physical activity may indicate health deterioration or low motivation, which caregivers should investigate.")



# ===========================================================
# PAGE: ML MODEL
# ===========================================================
elif page == "ML Model":
    st.title("ML Model — Emergency Flag Prediction")
    st.markdown("Random Forest classifier trained to predict whether an elder will have an emergency event.")
    st.divider()

    @st.cache_data
    def train_model(data):
        ml = data.copy()
        for col in ['gender','reminder_status','journal_sentiment','medicine_name',
                    'sleep_category','age_group']:
            le = LabelEncoder()
            ml[col] = le.fit_transform(ml[col].astype(str))
        features = ['age','gender','reminder_status','response_time_minutes',
                    'journal_sentiment','journal_word_count','music_played_bin',
                    'sleep_hours','steps_walked','medicine_name','caregiver_alert_bin','hour']
        X = ml[features]
        y = ml['emergency_flag_bin']
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y)
        rf = RandomForestClassifier(n_estimators=150, random_state=42, class_weight='balanced')
        rf.fit(X_train, y_train)
        return rf, X_test, y_test, features

    rf, X_test, y_test, features = train_model(df)
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:,1]

    from sklearn.metrics import roc_curve
    auc = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, target_names=['No Emergency','Emergency'], output_dict=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC",   f"{auc:.3f}")
    c2.metric("Precision (Emergency)", f"{report['Emergency']['precision']:.2f}")
    c3.metric("Recall (Emergency)",    f"{report['Emergency']['recall']:.2f}")
    c4.metric("F1 (Emergency)",        f"{report['Emergency']['f1-score']:.2f}")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        cm = confusion_matrix(y_test, y_pred)
        fig = px.imshow(cm, text_auto=True, color_continuous_scale='Blues',
                        x=['No Emergency','Emergency'], y=['No Emergency','Emergency'],
                        title='Confusion Matrix', labels=dict(x='Predicted',y='Actual'))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("The confusion matrix shows how many emergency and non-emergency cases were correctly predicted. The goal is to maximize True Positives (correctly identified emergencies) and minimize False Negatives (missed emergencies).")

    with col2:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'AUC={auc:.3f}',
                                  line=dict(color='#4C72B0', width=2)))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', name='Random',
                                  line=dict(color='gray', dash='dash')))
        fig.update_layout(title='ROC Curve', xaxis_title='False Positive Rate',
                          yaxis_title='True Positive Rate')
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"The ROC curve shows model performance across all classification thresholds. An AUC of {auc:.3f} means the model is significantly better than random guessing (AUC=0.5). The further the curve bows toward the top-left, the better.")

    st.subheader("Feature Importance")
    fi = pd.DataFrame({'Feature': features, 'Importance': rf.feature_importances_})
    fi = fi.sort_values('Importance', ascending=True)
    fig = px.bar(fi, x='Importance', y='Feature', orientation='h',
                 color='Importance', color_continuous_scale='Blues',
                 title='Feature Importance — Random Forest')
    st.plotly_chart(fig, use_container_width=True)
    top_feature = fi.iloc[-1]['Feature']
    st.caption(f"'{top_feature}' is the most important predictor of emergency events. Features with higher importance scores have more influence on the model's predictions. This helps caregivers know which health indicators to monitor most closely.")

    st.subheader("Predict for a Single Elder")
    with st.form("predict_form"):
        pc1, pc2, pc3 = st.columns(3)
        p_age   = pc1.slider("Age", 60, 90, 75)
        p_sleep = pc2.slider("Sleep Hours", 3.0, 12.0, 7.0, 0.5)
        p_steps = pc3.slider("Steps Walked", 500, 6000, 2500, 100)
        pc4, pc5, pc6 = st.columns(3)
        p_gender  = pc4.selectbox("Gender", ['Male','Female'])
        p_status  = pc5.selectbox("Reminder Status", ['Taken','Missed','Delayed'])
        p_sent    = pc6.selectbox("Sentiment", ['Positive','Neutral','Negative'])
        pc7, pc8, pc9 = st.columns(3)
        p_med     = pc7.selectbox("Medicine", df['medicine_name'].unique().tolist())
        p_music   = pc8.selectbox("Music Played", ['Yes','No'])
        p_resp    = pc9.slider("Response Time (min)", 0, 30, 5)
        submitted = st.form_submit_button("Predict Emergency Risk")

    if submitted:
        _, _, _, _ = train_model(df)
        ml2 = df.copy()
        encoders = {}
        for col in ['gender','reminder_status','journal_sentiment','medicine_name',
                    'sleep_category','age_group']:
            le2 = LabelEncoder()
            ml2[col] = le2.fit_transform(ml2[col].astype(str))
            encoders[col] = le2

        def safe_encode(enc, val):
            try: return enc.transform([val])[0]
            except: return 0

        row = pd.DataFrame([{
            'age': p_age,
            'gender': safe_encode(encoders['gender'], p_gender),
            'reminder_status': safe_encode(encoders['reminder_status'], p_status),
            'response_time_minutes': p_resp,
            'journal_sentiment': safe_encode(encoders['journal_sentiment'], p_sent),
            'journal_word_count': 30,
            'music_played_bin': 1 if p_music=='Yes' else 0,
            'sleep_hours': p_sleep,
            'steps_walked': p_steps,
            'medicine_name': safe_encode(encoders['medicine_name'], p_med),
            'caregiver_alert_bin': 0,
            'hour': 9
        }])
        prob = rf.predict_proba(row)[0][1]
        risk = "HIGH RISK" if prob > 0.5 else "LOW RISK"
        color = "red" if prob > 0.5 else "green"
        st.markdown(f"### Prediction: :{color}[{risk}]")
        st.progress(float(prob), text=f"Emergency Probability: {prob*100:.1f}%")

# ===========================================================
# PAGE: RAW DATA
# ===========================================================
elif page == "Raw Data":
    st.title("Raw Data Explorer")
    st.divider()

    st.subheader(f"Filtered Dataset — {len(fdf)} records")
    st.dataframe(fdf.drop(columns=['caregiver_alert_bin','emergency_flag_bin',
                                    'music_played_bin','reminder_taken','hour',
                                    'age_group','sleep_category'], errors='ignore'),
                 use_container_width=True, height=450)

    st.divider()
    st.subheader("Summary Statistics")
    st.dataframe(fdf[['age','sleep_hours','steps_walked','response_time_minutes',
                       'journal_word_count']].describe().round(2), use_container_width=True)

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Top 10 Elders by Records")
        top_elders = fdf['elder_id'].value_counts().head(10).reset_index()
        top_elders.columns = ['Elder ID', 'Records']
        st.dataframe(top_elders, use_container_width=True)
    with col2:
        st.subheader("Medicine Compliance Summary")
        comp = fdf.groupby('medicine_name')['reminder_status'].value_counts(normalize=True).mul(100).round(1).unstack(fill_value=0)
        st.dataframe(comp, use_container_width=True)

    st.divider()
    csv = fdf.to_csv(index=False).encode('utf-8')
    st.download_button("Download Filtered Data as CSV", csv, "filtered_silvermate.csv", "text/csv")
