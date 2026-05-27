import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def generate_style_dataset():
    """
    Generates a diverse multi-class writing style dataset.
    Classes:
    - 0: Academic (Scientific, research-oriented, passive, precise jargon)
    - 1: Professional (Business emails, meetings, updates, polite, actionable)
    - 2: Creative (Descriptive, literary, sensory, figurative language)
    - 3: Casual (Chat slang, abbreviations, enthusiastic, informal)
    """
    np.random.seed(42)
    
    # Vocabulary & template tokens
    academic_nouns = ["methodology", "empirical evidence", "statistical significance", "framework", "variables", "quantum dynamics", "correlation", "hypothesis", "literature review", "paradigm shift", "sample population", "data acquisition"]
    academic_verbs = ["investigates", "elucidates", "demonstrates", "corroborates", "delineates", "synthesizes", "postulates", "quantifies"]
    academic_adjectives = ["unprecedented", "methodological", "heterogeneous", "homogeneous", "empirical", "substantive", "systematic"]
    
    pro_nouns = ["project roadmap", "deliverables", "stakeholder meeting", "operational efficiency", "action items", "Q3 objective", "market share", "performance metrics", "synergy", "client feedback"]
    pro_verbs = ["align on", "optimize", "streamline", "leverage", "facilitate", "coordinate", "schedule", "implement"]
    pro_times = ["by Friday's sync", "next quarter", "ASAP", "at your earliest convenience", "during the kickoff meeting"]
    
    creative_nouns = ["whispering forest", "fading starlight", "silent castle", "cobblestone street", "candlelit chamber", "ancient diary", "restless waves", "golden horizon", "velvet sky", "crimson roses"]
    creative_verbs = ["shimmered", "drifted", "echoed", "wept", "danced", "clutched", "glimmered", "haunted", "bloomed"]
    creative_adverbs = ["softly", "mournfully", "vibrantly", "silently", "gently", "secretly", "wildly", "elegantly"]
    
    casual_greetings = ["hey guys", "yo", "what's up", "omg", "btw", "tbh", "ngl"]
    casual_phrases = ["just hanging out", "that was super cool", "let's chill", "totally agree", "no worries at all", "are you serious", "that's crazy", "haha literally", "so fun"]
    casual_nouns = ["coffee", "movie", "weekend", "dinner", "game", "show"]
    
    data = []
    
    # 1. Generate Academic (~300 sentences)
    for i in range(300):
        noun1 = np.random.choice(academic_nouns)
        noun2 = np.random.choice(academic_nouns)
        verb = np.random.choice(academic_verbs)
        adj = np.random.choice(academic_adjectives)
        
        templates = [
            f"This study {verb} the relationship between {noun1} and {noun2}.",
            f"The experimental results demonstrate a {adj} increase in the measured {noun1}.",
            f"Furthermore, our research corroborates the {adj} framework proposed in recent literature.",
            f"We utilize a systematic {noun1} to quantify the behavior of the {noun2}.",
            f"Consequently, the empirical data supports the initial {adj} hypothesis.",
            f"A comprehensive analysis indicates that {noun1} is highly correlated with {noun2}.",
            f"This paradigm shift explains why the {noun1} exhibits {adj} variations."
        ]
        data.append((np.random.choice(templates), 0)) # Class 0: Academic
        
    # 2. Generate Professional (~300 sentences)
    for i in range(300):
        noun = np.random.choice(pro_nouns)
        verb = np.random.choice(pro_verbs)
        time = np.random.choice(pro_times)
        
        templates = [
            f"Please find attached the updated {noun} for your review.",
            f"We need to {verb} the {noun} {time}.",
            f"Thank you for reaching out; let's schedule a meeting to {verb} the details.",
            f"Our primary objective is to {verb} operations and improve the {noun}.",
            f"Please let me know if you have any questions regarding the {noun}.",
            f"The team is working diligently to meet the {noun} target {time}.",
            f"We appreciate your feedback and look forward to implementing these {noun} changes."
        ]
        data.append((np.random.choice(templates), 1)) # Class 1: Professional
        
    # 3. Generate Creative (~300 sentences)
    for i in range(300):
        noun = np.random.choice(creative_nouns)
        verb = np.random.choice(creative_verbs)
        adv = np.random.choice(creative_adverbs)
        
        templates = [
            f"The {noun} {verb} {adv} under the cold autumn moon.",
            f"With a heavy heart, she watched the {noun} fade into the distance.",
            f"A sudden shadow {verb} through the {noun}, breaking the silence.",
            f"He opened the door to reveal a {noun} that {verb} in the dim light.",
            f"The wind {verb} {adv}, whispering tales of a forgotten era.",
            f"A beautiful tapestry of colors {verb} across the {noun}.",
            f"Her laughter {verb} like silver bells, filling the {noun} with warmth."
        ]
        data.append((np.random.choice(templates), 2)) # Class 2: Creative
        
    # 4. Generate Casual (~300 sentences)
    for i in range(300):
        greet = np.random.choice(casual_greetings)
        phrase = np.random.choice(casual_phrases)
        noun = np.random.choice(casual_nouns)
        
        templates = [
            f"{greet}! How is it going? Want to grab a {noun} later?",
            f"Haha yeah, {phrase}, we should check out that new {noun} soon.",
            f"Ngl that was a {phrase} experience, highly recommend.",
            f"{greet}, are you free this weekend? Let's get together for {noun}.",
            f"Just chilling at home, let me know when you wanna chat, {greet}!",
            f"No worries at all, we can sync about that {noun} tomorrow.",
            f"Tbh I'm super excited about the new {noun}, it looks so cool!"
        ]
        data.append((np.random.choice(templates), 3)) # Class 3: Casual

    # Add hand-crafted real-world texts for validation robustness
    real_world_texts = [
        ("The thermodynamic principles governing this system necessitate a meticulous calculation of entropy changes.", 0),
        ("Prior research has documented similar anomalies in control group samples.", 0),
        ("Please confirm your attendance for the quarterly business review by EOD.", 1),
        ("We should leverage our core competencies to optimize value delivery to stakeholders.", 1),
        ("Her eyes were deep pools of emerald mystery, hiding secrets she would never tell.", 2),
        ("The old grandfather clock ticked slowly, counting down the last seconds of summer.", 2),
        ("hey man what are you up to tonight? wanna get pizza and watch the game?", 3),
        ("omg no way! that's so crazy, literally crying laughing right now.", 3)
    ]
    for text, label in real_world_texts:
        data.append((text, label))
        
    df = pd.DataFrame(data, columns=["text", "label"])
    return df

def train_model():
    print("Step 1: Generating style classification dataset...")
    df = generate_style_dataset()
    print(f"Dataset generated! Total samples: {len(df)}")
    for i, name in enumerate(["Academic", "Professional", "Creative", "Casual"]):
        print(f"  - {name}: {len(df[df['label'] == i])}")
        
    print("\nStep 2: Splitting dataset into training and testing...")
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )
    
    print("\nStep 3: Building text vectorization pipeline (TF-IDF)...")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    print("\nStep 4: Training Multinomial Logistic Regression model...")
    model = LogisticRegression(C=1.5, max_iter=1000, multi_class='multinomial')
    model.fit(X_train_tfidf, y_train)
    
    print("\nStep 5: Evaluating model performance...")
    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Overall Accuracy: {accuracy:.4f}")
    
    style_names = ["Academic", "Professional", "Creative", "Casual"]
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=style_names))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Save the artifacts
    print("\nStep 6: Serializing model artifacts to disk...")
    os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
    joblib.dump(model, "style_model.pkl")
    joblib.dump(vectorizer, "style_vectorizer.pkl")
    print("Saved style_model.pkl and style_vectorizer.pkl successfully!")

if __name__ == "__main__":
    train_model()
