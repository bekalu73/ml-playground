# ML Playground

A personal learning workspace for building machine learning foundations, combining hands-on Python data science notebooks, quick-reference cheat sheets, and study notes aligned with [ML Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp).

---

## About & My Story

Before diving into machine learning, I spent my time building full-stack web applications as a **MERN stack developer** (MongoDB, Express, React, Node.js). In web development, almost everything runs on explicit rules: you design the schema, write the API endpoints, handle state, and define every edge case by hand.

Over time, I became curious about the other side of software: systems that do not just follow hard-coded rules, but learn patterns directly from data. Instead of jumping straight into complex models, I decided to learn machine learning the same way I learned full-stack engineering: from the ground up, by coding, experimenting, and writing things down in plain language.

This repository is my public notebook for that transition:

- **`00-python-data-foundations/`**: Hands-on Jupyter notebooks, exercises, and cheat sheets for core Python data libraries (NumPy, Pandas, Matplotlib, Seaborn, scikit-learn) and virtual environments (`venv`).
- **`01-intro/`**: Study notes covering foundational ML concepts, workflows (CRISP-DM), model selection, and supporting math such as linear algebra.

*(New modules, notebooks, and projects will be added here over time.)*

---

## Tools & Libraries

- **Language & Environment:** Python 3, `venv`, Jupyter Notebook
- **Data & Math:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** scikit-learn

---

## Getting Started

1. **Clone the repository:**

   ```bash
   git clone https://github.com/bekalu73/ml-playground.git
   cd ml-playground
   ```

2. **Create and activate a virtual environment:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # macOS / Linux
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

   > For notebooks using Pandas, Seaborn, scikit-learn, or Jupyter:
   >
   > ```bash
   > pip install pandas seaborn scikit-learn jupyter
   > ```

4. **Launch Jupyter:**

   ```bash
   jupyter notebook
   ```
