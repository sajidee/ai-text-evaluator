import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import re

# Set page config at the very beginning
st.set_page_config(
    page_title="AI Text Evaluator",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Helper function to count syllables in a word (Heuristic)
def count_syllables_word(word):
    word = word.lower()
    # Remove punctuation
    word = re.sub(r'[^\w\s]', '', word)
    vowels = "aeiouy"
    count = 0
    if not word:
        return 0
    if word[0] in vowels:
        count += 1
    for index in range(1, len(word)):
        if word[index] in vowels and word[index - 1] not in vowels:
            count += 1
    if word.endswith("e"):
        count -= 1
    if count <= 0:
        count = 1
    return count

def calculate_readability_metrics(text):
    """
    Computes text metrics including word counts, sentence counts,
    vocabulary diversity, and Flesch Reading Ease.
    """
    # Clean text and split words
    words = re.findall(r'\b\w+\b', text.lower())
    total_words = len(words)
    
    # Split sentences (using . ! ?)
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    total_sentences = len(sentences)
    
    if total_words == 0:
        return {
            "words": 0, "sentences": 0, "avg_word_len": 0.0,
            "ttr": 0.0, "syllables": 0, "flesch_score": 0.0, "grade_level": "N/A"
        }
        
    if total_sentences == 0:
        total_sentences = 1
        
    # Average word length (characters)
    total_chars = sum(len(w) for w in words)
    avg_word_len = total_chars / total_words
    
    # Vocabulary diversity (Type-Token Ratio)
    unique_words = len(set(words))
    ttr = (unique_words / total_words) * 100
    
    # Syllables
    total_syllables = sum(count_syllables_word(w) for w in words)
    
    # Flesch Reading Ease Formula
    # 206.835 - 1.015 * (words / sentences) - 84.6 * (syllables / words)
    flesch_score = 206.835 - 1.015 * (total_words / total_sentences) - 84.6 * (total_syllables / total_words)
    # Clip reading score to 0 - 100 range
    flesch_score = max(0.0, min(100.0, flesch_score))
    
    # Determine grade level interpretation
    if flesch_score >= 90:
        grade = "Easy (5th Grade)"
    elif flesch_score >= 80:
        grade = "Easy (6th Grade)"
    elif flesch_score >= 70:
        grade = "Fairly Easy (7th Grade)"
    elif flesch_score >= 60:
        grade = "Standard (8th-9th Grade)"
    elif flesch_score >= 50:
        grade = "Fairly Difficult (High School)"
    elif flesch_score >= 30:
        grade = "Difficult (College Level)"
    else:
        grade = "Very Difficult (Graduate Level)"
        
    return {
        "words": total_words,
        "sentences": total_sentences,
        "avg_word_len": avg_word_len,
        "ttr": ttr,
        "syllables": total_syllables,
        "flesch_score": flesch_score,
        "grade_level": grade
    }

# Function to auto-train the model if not found
def load_model_artifacts():
    model_path = "style_model.pkl"
    vec_path = "style_vectorizer.pkl"
    
    if not os.path.exists(model_path) or not os.path.exists(vec_path):
        st.warning("⚠️ Style classification weights not found! Training a model in the background. Please wait...")
        from train import train_model
        train_model()
        st.success("🎉 Model trained successfully!")
        
    model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    return model, vectorizer

# Load model and vectorizer
model, vectorizer = load_model_artifacts()
style_names = ["Academic", "Professional", "Creative", "Casual"]

# Inject Custom Google Fonts (Inter) and CSS for Glassmorphism & UI Customizations
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Main Layout Customizations */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Header Styles */
    .title-container {
        text-align: center;
        margin-bottom: 2.5rem;
    }
    
    .gradient-title {
        font-size: 2.8rem !important;
        font-weight: 800;
        background: linear-gradient(135deg, #3B82F6 0%, #8B5CF6 50%, #EC4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    
    .subtitle {
        font-size: 1.1rem;
        color: #9CA3AF;
        font-weight: 400;
    }
    
    /* Glassmorphic Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 16px;
        padding: 24px;
        border: 1px rgba(255, 255, 255, 0.08) solid;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.25);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        margin-bottom: 20px;
    }
    
    .glass-card:hover {
        transform: translateY(-2px);
        border-color: rgba(139, 92, 246, 0.4);
        transition: all 0.3s ease;
    }
    
    /* Custom Badges */
    .style-badge-acad {
        display: inline-block; padding: 6px 14px; border-radius: 50px; font-weight: 600;
        background-color: rgba(59, 130, 246, 0.15); color: #60A5FA; border: 1px solid rgba(59, 130, 246, 0.3);
    }
    .style-badge-pro {
        display: inline-block; padding: 6px 14px; border-radius: 50px; font-weight: 600;
        background-color: rgba(16, 185, 129, 0.15); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .style-badge-crea {
        display: inline-block; padding: 6px 14px; border-radius: 50px; font-weight: 600;
        background-color: rgba(236, 72, 153, 0.15); color: #F472B6; border: 1px solid rgba(236, 72, 153, 0.3);
    }
    .style-badge-casu {
        display: inline-block; padding: 6px 14px; border-radius: 50px; font-weight: 600;
        background-color: rgba(245, 158, 11, 0.15); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.3);
    }
    
    /* Streamlit UI Overrides */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #3B82F6 0%, #8B5CF6 100%);
        color: white; border: none; border-radius: 8px;
        padding: 10px 24px; font-weight: 600;
        transition: all 0.2s ease-in-out;
    }
    div.stButton > button:first-child:hover {
        transform: scale(1.02);
        box-shadow: 0 4px 15px rgba(139, 92, 246, 0.4);
    }
    </style>
""", unsafe_allow_html=True)

# Layout Title
st.markdown("""
<div class="title-container">
    <div class="gradient-title">AI Text Evaluator</div>
    <div class="subtitle">An intelligent engine to analyze writing style, readability score, and lexical richness.</div>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/144/checked-laptop.png", width=90)
    st.markdown("### Model Architecture")
    st.info("🧠 **Evaluator Engine**\n* **Classifier:** Multinomial Logistic Regression\n* **Text Representation:** TF-IDF Bi-grams\n* **Readability Analyzer:** Syllable-based Flesch Index\n* **Lexical Complexity:** Type-Token Ratio metric")
    
    st.markdown("---")
    st.markdown("### Pre-loaded Templates")
    samples = {
        "Academic Abstract": "This paper investigates the correlation between quantum dynamics and macro-molecular frameworks. The experimental results demonstrate a statistically significant variance, elucidating the underlying methodology.",
        "Business Strategy Memo": "Please find attached the updated project roadmap. We need to align on these deliverables before Friday's sync at your earliest convenience to streamline operations.",
        "Literary Narrative": "The golden horizon shimmered softly under the fading starlight. With a heavy heart, she clutched the ancient diary, watching the whispering forest echo silently in the wind.",
        "Casual Conversation": "Hey guys! What's up? Tbh I'm super excited about the game this weekend. Let's grab coffee or something later to chat!"
    }
    for title, text in samples.items():
        if st.button(title):
            st.session_state.eval_text_input = text

# Main Page Tabs
tab_single, tab_bulk, tab_insights = st.tabs([
    "🔍 Text Analyzer", 
    "📁 Bulk File Evaluator", 
    "📊 Model Vocabulary Weights"
])

# ================= TAB 1: SINGLE TEXT ANALYZER =================
with tab_single:
    st.markdown("### Single Document Inspection")
    st.write("Enter writing or copy-paste text below to generate an AI evaluation report.")
    
    default_text = st.session_state.get("eval_text_input", "")
    text_area_input = st.text_area(
        "Enter text to evaluate:", 
        value=default_text, 
        height=130,
        placeholder="Analyze research, drafts, business emails, stories, or chat notes..."
    )
    
    if st.button("Evaluate Text", key="eval_btn"):
        if not text_area_input.strip():
            st.warning("Please input some text to analyze.")
        else:
            # 1. Run Classification Model
            text_tfidf = vectorizer.transform([text_area_input])
            pred_class_idx = model.predict(text_tfidf)[0]
            probs = model.predict_proba(text_tfidf)[0]
            
            style_pred = style_names[pred_class_idx]
            confidence = probs[pred_class_idx] * 100
            
            # Badge styles
            badges = [
                "style-badge-acad",
                "style-badge-pro",
                "style-badge-crea",
                "style-badge-casu"
            ]
            badge_class = badges[pred_class_idx]
            
            # 2. Run Readability Analytics
            metrics = calculate_readability_metrics(text_area_input)
            
            # Layout the results
            col_results1, col_results2 = st.columns([1, 1.2], gap="large")
            
            with col_results1:
                # Style Prediction card
                st.markdown(f"""
                <div class="glass-card">
                    <h3 style="margin-top:0; color:white;">Writing Style Report</h3>
                    <p style="color:#9CA3AF; margin-bottom: 5px;">Predominant Style Class:</p>
                    <div class="{badge_class}">{style_pred}</div>
                    <br/><br/>
                    <p style="color:#9CA3AF; margin-bottom: 5px;">Classifier Confidence:</p>
                    <h2 style="color:white; margin:0;">{confidence:.1f}%</h2>
                    <p style="color:#6B7280; font-size:0.85rem; margin-top:5px;">Based on Logistic Regression multinomial probabilities.</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Plotly style probabilities horizontal bar chart
                fig_style_probs = go.Figure(go.Bar(
                    x=probs * 100,
                    y=style_names,
                    orientation='h',
                    marker=dict(
                        color=['#3B82F6', '#10B981', '#EC4899', '#F59E0B'],
                        line=dict(color='rgba(255,255,255,0.1)', width=1)
                    )
                ))
                fig_style_probs.update_layout(
                    title={'text': "Style Match Breakdown (%)", 'font': {'size': 16, 'color': 'white'}},
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font={'color': 'white', 'family': 'Inter'},
                    margin=dict(l=80, r=20, t=40, b=20),
                    height=200,
                    xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", range=[0, 100]),
                    yaxis=dict(autorange="reversed")
                )
                st.plotly_chart(fig_style_probs, use_container_width=True)
                
            with col_results2:
                # Text metrics grid
                st.markdown("### Readability & Complexity")
                
                c_m1, c_m2, c_m3 = st.columns(3)
                with c_m1:
                    st.metric("Total Words", f"{metrics['words']}")
                with c_m2:
                    st.metric("Avg Word Length", f"{metrics['avg_word_len']:.1f} ch")
                with c_m3:
                    st.metric("Lexical Richness", f"{metrics['ttr']:.1f}%")
                    
                # Readability card
                st.markdown(f"""
                <div class="glass-card" style="border-left: 5px solid #8B5CF6;">
                    <h4 style="margin: 0; color: white;">Flesch Reading Ease</h4>
                    <p style="margin: 5px 0 0 0; font-size: 1.25rem; font-weight: 700; color: #C084FC;">{metrics['flesch_score']:.1f} / 100</p>
                    <p style="margin: 3px 0 0 0; color: #E9D5FF; font-weight: 500;">Reading Level: {metrics['grade_level']}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Reading Ease Gauge
                gauge_color = "#3B82F6"
                if metrics['flesch_score'] < 30:
                    gauge_color = "#EF4444" # difficult
                elif metrics['flesch_score'] < 60:
                    gauge_color = "#F59E0B" # moderate
                else:
                    gauge_color = "#10B981" # easy
                    
                fig_gauge = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = metrics['flesch_score'],
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Readability Gauge Index", 'font': {'size': 18, 'color': 'white'}},
                    number = {'font': {'color': 'white', 'size': 32}},
                    gauge = {
                        'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#9CA3AF"},
                        'bar': {'color': gauge_color},
                        'bgcolor': "rgba(255, 255, 255, 0.05)",
                        'borderwidth': 2,
                        'bordercolor': "rgba(255, 255, 255, 0.1)",
                        'steps': [
                            {'range': [0, 30], 'color': 'rgba(239, 68, 68, 0.1)'},
                            {'range': [30, 60], 'color': 'rgba(245, 158, 11, 0.1)'},
                            {'range': [60, 100], 'color': 'rgba(16, 185, 129, 0.1)'}
                        ]
                    }
                ))
                fig_gauge.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font={'color': "white", 'family': "Inter"},
                    height=240,
                    margin=dict(l=20, r=20, t=40, b=20)
                )
                st.plotly_chart(fig_gauge, use_container_width=True)

# ================= TAB 2: BULK FILE EVALUATOR =================
with tab_bulk:
    st.markdown("### Batch Document Evaluator")
    st.write("Upload a CSV or Excel dataset containing text entries to analyze style properties and complexity metrics at scale.")
    
    uploaded_file = st.file_uploader("Upload CSV / Excel File", type=["csv", "xlsx"])
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith(".csv"):
                df_bulk = pd.read_csv(uploaded_file)
            else:
                df_bulk = pd.read_excel(uploaded_file)
                
            st.success(f"Loaded spreadsheet containing **{len(df_bulk)}** records.")
            
            columns = df_bulk.columns.tolist()
            selected_col = st.selectbox("Select Text Column:", columns)
            
            if st.button("Evaluate Entire File", key="bulk_eval_btn"):
                text_series = df_bulk[selected_col].astype(str).fillna("")
                
                # Transform & Predict
                vec_texts = vectorizer.transform(text_series)
                preds = model.predict(vec_texts)
                probs = model.predict_proba(vec_texts)
                
                pred_styles = [style_names[p] for p in preds]
                confidences = [probs[idx][p] * 100 for idx, p in enumerate(preds)]
                
                # Calculate complexity scores
                words_list = []
                flesch_scores = []
                lexical_richness = []
                grade_levels = []
                
                for text in text_series:
                    m = calculate_readability_metrics(text)
                    words_list.append(m["words"])
                    flesch_scores.append(m["flesch_score"])
                    lexical_richness.append(m["ttr"])
                    grade_levels.append(m["grade_level"])
                    
                # Append to dataframe
                df_bulk["AI_Writing_Style"] = pred_styles
                df_bulk["Style_Confidence_Percent"] = confidences
                df_bulk["Word_Count"] = words_list
                df_bulk["Flesch_Reading_Ease"] = flesch_scores
                df_bulk["Lexical_Diversity_Percent"] = lexical_richness
                df_bulk["Readability_Grade_Level"] = grade_levels
                
                st.markdown("---")
                st.markdown("### Evaluated Dataset Preview (Top 10)")
                st.dataframe(df_bulk.head(10))
                
                # Visualization Columns
                col_chart1, col_chart2 = st.columns(2)
                
                with col_chart1:
                    # Pie chart
                    counts = df_bulk["AI_Writing_Style"].value_counts().reset_index()
                    counts.columns = ["Style", "Count"]
                    colors_map = {"Academic": "#3B82F6", "Professional": "#10B981", "Creative": "#EC4899", "Casual": "#F59E0B"}
                    
                    fig_pie = px.pie(
                        counts, values="Count", names="Style",
                        title="Writing Style Distribution",
                        color="Style", color_discrete_map=colors_map
                    )
                    fig_pie.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        font={'color': 'white', 'family': 'Inter'}
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
                    
                with col_chart2:
                    # Histogram
                    fig_hist = px.histogram(
                        df_bulk, x="Flesch_Reading_Ease",
                        nbins=20, title="Readability Score Distribution",
                        color_discrete_sequence=["#8B5CF6"]
                    )
                    fig_hist.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font={'color': 'white', 'family': 'Inter'},
                        xaxis=dict(showgrid=False),
                        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)")
                    )
                    st.plotly_chart(fig_hist, use_container_width=True)
                    
                # Download Button
                csv_data = df_bulk.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download AI Evaluation Report (CSV)",
                    data=csv_data,
                    file_name=f"evaluated_{uploaded_file.name}",
                    mime="text/csv"
                )
        except Exception as e:
            st.error(f"Error executing bulk processing: {e}")

# ================= TAB 3: MODEL INSIGHTS =================
with tab_insights:
    st.markdown("### Vocabulary Style Coefficients")
    st.write("Understand what words trigger positive classifications for each writing style class. The bar graphs below display the highest model feature coefficients.")
    
    try:
        feature_names = np.array(vectorizer.get_feature_names_out())
        coefs = model.coef_ # Dimensions: (4, num_features)
        
        # Display coefficients for each category
        selected_style = st.selectbox("Select Writing Style to Inspect Weights:", style_names)
        style_idx = style_names.index(selected_style)
        
        coef_vals = coefs[style_idx]
        top_indices = np.argsort(coef_vals)[-20:]
        
        df_style_weights = pd.DataFrame({
            "Word": feature_names[top_indices],
            "Weight": coef_vals[top_indices]
        }).sort_values(by="Weight", ascending=True)
        
        color_maps = ["#3B82F6", "#10B981", "#EC4899", "#F59E0B"]
        chart_color = color_maps[style_idx]
        
        fig_coef = px.bar(
            df_style_weights, x="Weight", y="Word", orientation='h',
            title=f"Highest Weighted Vocabulary terms for: {selected_style}",
            color_discrete_sequence=[chart_color]
        )
        fig_coef.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': 'white', 'family': 'Inter'},
            xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(showgrid=False)
        )
        st.plotly_chart(fig_coef, use_container_width=True)
        
        st.markdown("---")
        st.markdown("### Cross-Style Word Checker")
        st.write("Type a word to evaluate its mathematical coefficients across all four writing styles.")
        
        word_query = st.text_input("Inspect Vocabulary Word:", "methodology", placeholder="e.g. alignment, whispered, yo...")
        if word_query:
            word_clean = word_query.strip().lower()
            if word_clean in vectorizer.vocabulary_:
                vocab_idx = vectorizer.vocabulary_[word_clean]
                word_weights = [model.coef_[i][vocab_idx] for i in range(4)]
                
                df_word_weights = pd.DataFrame({
                    "Writing Style": style_names,
                    "Coefficient Weight": word_weights
                })
                
                fig_word = px.bar(
                    df_word_weights, x="Writing Style", y="Coefficient Weight",
                    color="Writing Style", color_discrete_map=dict(zip(style_names, color_maps)),
                    title=f"Style Coefficient Distribution for Word: '{word_clean}'"
                )
                fig_word.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font={'color': 'white', 'family': 'Inter'},
                    xaxis=dict(showgrid=False),
                    yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)")
                )
                st.plotly_chart(fig_word, use_container_width=True)
            else:
                st.info(f"🔍 '{word_clean}' was not found in the classifier's training vocabulary.")
    except Exception as e:
        st.error(f"Error computing weights insights: {e}")
