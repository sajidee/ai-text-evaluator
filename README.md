# AI Text Evaluator 📝

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An elegant and interactive Machine Learning dashboard built in Python using `scikit-learn` and `Streamlit` to evaluate writing style categories, readability scores, and vocabulary richness. 

This repository implements a complete self-contained data science workflow:
1. **Data Synthesis**: Programmatic synthesis of text samples spanning Academic, Professional, Creative, and Casual styles.
2. **Text Representation**: Feature extraction using TF-IDF (bi-gram vocabulary).
3. **ML Classifier**: A multinomial Logistic Regression model trained to identify writing styles.
4. **Readability Metrics Engine**: Local computation of average word length, Type-Token Ratio (lexical diversity), and Flesch Reading Ease score via a syllable-counting heuristic.
5. **Dashboard UI**: A beautiful, modern interface with interactive Plotly probability distributions, metrics grids, speedometers, batch-processing support, and model weights inspection.

---

## ⚡ Features

- **🔍 Live Document Inspection**: Type or paste any block of text to instantly classify it into one of four styles: *Academic*, *Professional*, *Creative*, or *Casual*, along with model confidence.
- **📈 Readability Metrics**: Computes structural statistics and a real-time **Flesch Reading Ease score** (0 to 100) using a native, offline syllable-counting algorithm.
- **📁 Bulk Dataset Processing**: Upload CSV or Excel files, run text evaluations at scale, visualize aggregate metrics (distribution pie charts and histograms), and download the annotated file.
- **📊 Vocabulary Style Coefficients**: Explore which words carry the most positive mathematical weight for each writing style, and test custom keywords to see their classification impacts.
- **🚀 Zero-Configuration Startup**: Auto-trains the classifier on launch if the model artifacts do not exist, ensuring immediate usability.

---

## 🛠️ Tech Stack

- **Core Language**: Python 3.8+
- **Machine Learning**: `scikit-learn`, `joblib`
- **Data Engineering**: `pandas`, `numpy`
- **Visual Analytics**: `plotly`
- **Web UI Framework**: `streamlit`

---

## 🚀 Installation & Running

### 1. Prerequisites
Verify you have Python 3.8+ installed:
```bash
python --version
```

### 2. Navigate to the Directory
Move into the project folder:
```bash
cd ai-evaluator
```

### 3. Create a Virtual Environment (Recommended)
Create and activate an isolated virtual environment:

* **Windows (PowerShell)**:
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  ```
* **macOS / Linux**:
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### 4. Install Dependencies
Install all required libraries using the package manifest:

```bash
pip install -r requirements.txt
```

### 5. Start the Web App
Run the Streamlit application:

```bash
streamlit run app.py
```

The web dashboard will automatically open in your default browser at `http://localhost:8501`.

---

## 🏋️ Pipeline Execution & Retraining

To manually execute the training script, regenerate data, and output metrics and confusion matrices in the console, run:

```bash
python train.py
```

### Example Console Output
```text
Step 1: Generating style classification dataset...
Dataset generated! Total samples: 1208
  - Academic: 302
  - Professional: 302
  - Creative: 302
  - Casual: 302

Step 2: Splitting dataset into training and testing...
Step 3: Building text vectorization pipeline (TF-IDF)...
Step 4: Training Multinomial Logistic Regression model...
Step 5: Evaluating model performance...
Overall Accuracy: 0.9959

Classification Report:
              precision    recall  f1-score   support

    Academic       1.00      0.98      0.99        60
Professional       0.98      1.00      0.99        61
    Creative       1.00      1.00      1.00        60
      Casual       1.00      1.00      1.00        61

    accuracy                           1.00       242
   macro avg       1.00      1.00      1.00       242
weighted avg       1.00      1.00      1.00       242

Confusion Matrix:
[[59  1  0  0]
 [ 0 61  0  0]
 [ 0  0 60  0]
 [ 0  0  0 61]]

Step 6: Serializing model artifacts to disk...
Saved style_model.pkl and style_vectorizer.pkl successfully!
```

---

## 📁 Repository Map

```
.
├── .gitignore              # Ignores local weights and virtual environments
├── requirements.txt        # PIP dependencies manifest
├── README.md               # User manual and documentation
├── train.py                # Pipeline logic (Generates data, trains, evaluates, serializes)
├── app.py                  # Streamlit visual dashboard
├── style_model.pkl         # Serialized Logistic Regression model weights
└── style_vectorizer.pkl    # Serialized TF-IDF vectorizer weights
```

---

## 📝 License
This project is licensed under the MIT License - see the LICENSE file for details.

Developed with 🧠 by [sajidee](https://github.com/sajidee).
