# MusicGenre ML

This project demonstrates how to build a simple machine learning (ML) application using **Python** and **Jupyter Notebook**.  
We start by exploring real-world data using the pandas library with a video game sales dataset.  
After that, we build and train a small machine learning model using a prepared `music.csv` file that links age and gender to music genres.  
Please note that the music dataset is **synthetic (made-up)** and is used only for learning purposes.

---

## Project Setup

### Project Structure

```txt
MusicML
|
|___ DATA
|    |___ vgsales.csv
|    |___ music.csv
|
|___ Documentation.md
|___ MusicML.ipynb
|___ README.md
|___ requirements.txt
|___ VideoGameData.ipynb
```

This structure separates datasets, notebooks, and documentation to keep the project organized and easy to navigate.

---

### Jupyter Notebook

<p align='justify'>
You can use VS Code with the Jupyter extension installed, or you can install Jupyter directly on your computer. Either option is fine, as long as you are able to run Jupyter Notebooks.
</p>

<p align='justify'>
Jupyter Notebook is ideal for machine learning projects because it allows you to combine code, results, and explanations in the same document. This makes it easier to test ideas step by step, view outputs immediately, and understand how each part of the process works. It also supports sharing complete workflows, which helps with learning, collaboration, and reproducibility.
</p>

Create a Jupyter Notebook called `VideoGameData.ipynb`.

---

### Dataset (Video Game Sales)

<p align='justify'>
We will use real-world data from <a href="https://www.kaggle.com">Kaggle</a>. You will need to create a free account. After logging in, open the <b>Datasets</b> section from the sidebar and search for <b>video game sales</b>. Apply the <b>Datasets</b> filter.
</p>

<p align='justify'>
Look for the dataset with a red and black cover image by <a href="https://www.kaggle.com/gregorut/datasets">GregorySmith</a>. Open the dataset page, click the download button in the top-right corner, and select <b>Download dataset as zip</b>. Extract the zip file and place the CSV file inside the <b>DATA</b> folder of your project.
</p>

You should now have the following file in your project:

`DATA/vgsales.csv`

Your project setup is now complete.

---

## Importing and Viewing the Dataset

### Importing

We will now import the video game dataset into Jupyter.  
Create your first code cell and add the following code:

```py
import pandas as pd
df = pd.read_csv('DATA/vgsales.csv')
df.shape
```

This code uses pandas to load the CSV file into a DataFrame.  
The `df.shape` attribute returns the number of rows and columns in the dataset, helping us understand its size.

---

#### What is an Attribute?

An **attribute** is a value that belongs to an object and can be accessed directly without calling it like a function.  
For example, `.values` and `.shape` are attributes of a pandas DataFrame. They return stored information, so they are accessed without parentheses.

Example:  
`df.values` ✔  
`df.values()` ✘

---

### Viewing Basic Information

Create a second code cell and run:

```py
df.describe()
```

This displays summary statistics for all numeric columns, including count, mean, minimum, and maximum values.  
It helps identify missing or inconsistent data.

From the output, we can see that:

- The `Rank` column has 16,598 values
- The `Year` column has fewer values

This tells us that some rows are missing year information, which may affect model training if not handled correctly.

---

### Viewing the Data as a 2D Array

Create a third code cell and run:

```py
df.values
```

This returns the DataFrame as a two-dimensional array:

```txt
array([[1, 'Wii Sports', 'Wii', ..., 3.77, 8.46, 82.74],
       [2, 'Super Mario Bros.', 'NES', ..., 6.81, 0.77, 40.24],
       [3, 'Mario Kart Wii', 'Wii', ..., 3.79, 3.31, 35.82],
       ...,
       [16598, 'SCORE International Baja 1000: The Official Game', 'PS2',
        ..., 0.0, 0.0, 0.01],
       [16599, 'Know How 2', 'DS', ..., 0.0, 0.0, 0.01],
       [16600, 'Spirits & Spells', 'GBA', ..., 0.0, 0.0, 0.01]],
      shape=(16598, 11), dtype=object)
```

The first bracket represents the full dataset, while each inner bracket represents one row.

---

## Music Genre Machine Learning Model

We will now build a model that predicts music genre based on:

- Age
- Gender

Create a new Jupyter Notebook called `MusicML.ipynb`.

---

### Music Dataset

The dataset is already included in the project under the `DATA` folder.  
This dataset is not real and is used only for learning.

Gender values:
- `1` = Male
- `0` = Female

---

### Importing the Music Dataset

Create a new code cell and run:

```py
import pandas as pd
music_df = pd.read_csv('DATA/music.csv')
music_df
```

Some values are marked as `NaN`, which means the data is missing and must be cleaned before training.

---

### Cleaning the Data

We remove rows with missing values using `dropna()`:

```py
music_df_cleaned = music_df.dropna()
music_df_cleaned
```

This ensures the model only trains on valid data.

---

### Separating Input and Output

<p align='justify'>
Separating features (inputs) from targets (outputs) allows the model to learn how input values relate to expected results. This also helps prevent data leakage when evaluating model accuracy.
</p>

Create a new code cell:

```py
features = music_df_cleaned.drop(columns="genre")
features
```

Now extract the target values:

```py
targets = music_df_cleaned["genre"]
targets
```

---

### Building the Model

<p align='justify'>
In machine learning, an algorithm defines how patterns are learned from data and how predictions are made. Instead of coding algorithms manually, we use reliable implementations from libraries such as <b>scikit-learn</b>.
</p>

Install scikit-learn if needed:

```cmd
pip install scikit-learn
```

---

### Running the Model with New Inputs

```py
predictions = model.predict([[21,1],[22,0]])
predictions
```

Example output:

```cmd
array(['HipHop', 'Dance'], dtype=object)
```

This means:
- A 21-year-old male is predicted to prefer HipHop
- A 22-year-old female is predicted to prefer Dance

---

### Calculating Model Accuracy

To properly evaluate performance, we split the data into training and testing sets.

```py
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

features_train, features_test, targets_train, targets_test = train_test_split(features, targets, test_size=0.2) # 0.2 refers to 20%

model.fit(features_train, targets_train)

predictions_test = model.predict(features_test)
score = accuracy_score(targets_test, predictions_test)
score
```

Accuracy values range from:
- `1.0` = 100%
- `0.5` = 50%

Expected output:

```cmd
1.0
```

---

### Saving and Loading the Model

Install joblib if required:

```cmd
pip install joblib
```

Saving the model allows it to be reused without retraining.

```py
import joblib

joblib.dump(model, 'Models/Music-Recommender.joblib')
loaded_model = joblib.load('Models/Music-Recommender.joblib')
predictions_with_load_model = loaded_model.predict([[21,1]])
predictions_with_load_model
```

This is useful for real applications where training should not happen every time the program runs.

---

## Conclusion

This project introduces the core steps of machine learning:

- Loading data
- Cleaning data
- Training a model
- Testing accuracy
- Saving trained models

It provides a simple but complete example of how ML workflows operate in practice.  
Feel free to improve the dataset, experiment with different models, or expand the project further.


---

## Note on AI Assistance

ChatGPT was used to help improve the wording, structure, and clarity of documentation files.  
No changes were made to any code blocks, and ChatGPT did not design, modify, or influence the program logic or implementation.  
All code, project structure, and technical decisions remain the responsibility of the project author.