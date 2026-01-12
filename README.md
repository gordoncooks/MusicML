# 🎵 MusicGenre ML

## 📌 Overview

**MusicGenre ML** is a beginner-friendly machine learning project built with **Python** and **Jupyter Notebooks**.  
The project demonstrates two main concepts:

- Data exploration using a real-world video game sales dataset with **pandas**
- Training a simple machine learning model that recommends a **music genre based on age and gender**

This project is intended as a learning resource to understand the full ML workflow:
data loading, cleaning, training, prediction, evaluation, and model persistence.

---

## 🧰 Technologies Used

- Python 3  
- Jupyter Notebook  
- pandas  
- scikit-learn  
- joblib  

---

## 📁 Project Structure

```txt
MusicML
│
├── DATA
│   ├── vgsales.csv
│   └── music.csv
│
├── Documentation.md
├── VideoGameData.ipynb
├── MusicML.ipynb
├── README.md
└── requirements.txt
```

---

## 📊 Datasets

### 🎮 Video Game Sales Dataset

- **Source:** Kaggle – Video Game Sales Dataset  
- **Purpose:** Data exploration and understanding real-world datasets  
- **File:** `DATA/vgsales.csv`

Used to practice:
- Loading CSV files
- Viewing dataset shape
- Checking statistics
- Detecting missing values

---

### 🎧 Music Genre Dataset

- **Source:** Included in project (synthetic data)
- **Purpose:** Train a classification model

**Features:**
- `age`
- `gender` (1 = male, 0 = female)

**Target:**
- `genre`

**File:** `DATA/music.csv`

> ⚠️ Note: This dataset is intentionally small and not realistic. It is only for learning purposes.

---

## ⚙️ Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/gordoncooks/MusicGenre-ML.git
cd MusicGenre-ML
```

### 2. (Optional) Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate   # Linux / macOS
venv\Scripts\activate      # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install pandas scikit-learn joblib jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open and run:

- `VideoGameData.ipynb`
- `MusicML.ipynb`

---

## 📓 Notebooks

### 📘 VideoGameData.ipynb

Covers:

- Reading CSV files with pandas
- Viewing dataset dimensions
- Using `describe()` for statistics
- Identifying missing values
- Viewing raw arrays with `.values`

**Goal:** Learn basic data inspection using a real dataset.

---

### 🎼 MusicML.ipynb

Covers:

- Loading and cleaning data
- Removing invalid rows
- Separating features and targets
- Training a Decision Tree classifier
- Making predictions
- Evaluating accuracy
- Saving and loading models

**Goal:** Demonstrate a complete beginner ML pipeline.

---

## 💾 Model Persistence

Trained models are saved using **joblib** so they can be reused without retraining.

Example output file:

```txt
Models/Music-Recommender.joblib
```

This allows instant predictions after loading the saved model.

---

## 📚 Documentation

For full step-by-step explanations and learning notes, see:

👉 `Documentation.md`

The README provides only an overview, while the documentation file explains each step in detail.

---

## 🎯 Intended Audience

This project is suitable for:

- Beginners learning Machine Learning
- Students practicing pandas and scikit-learn
- Introductory ML coursework and demos

It is **not intended for production or real recommendation systems**.

---

## 🤝 Contributing

Contributions are welcome.

You may:

- Improve datasets
- Add new models
- Improve explanations
- Refactor notebooks

Fork the repo and submit a pull request.

---

## 📄 License

This project is provided for educational purposes.  
You are free to use and modify it for learning or teaching.
