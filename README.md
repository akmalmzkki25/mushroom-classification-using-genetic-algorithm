# mushroom-classification-using-genetic-algorithm

Mushroom classification with a neural network whose weights are optimised by a genetic algorithm instead of gradient descent. The notebook combines a genetic algorithm with a conventional machine-learning classifier.

## What the notebook does

`mushroom_classification.ipynb` is organised as follows:

- **Dataset preparation** - reads `mushrooms.csv` with pandas, one-hot encodes the categorical features, standardises them and splits the data into training and test sets (70/30).
- **Neural network architecture** - a hand-written network in NumPy with sigmoid and ReLU activation functions and helpers that convert weight matrices to vectors and back.
- **Genetic algorithm** - a `GeneticAlgorithm` class with weight initialisation, fitness evaluation by accuracy, mating-pool selection, crossover and mutation across a number of generations.
- **Evaluation** - predictions on the test split, with accuracy as the fitness and reporting function.

## Tech stack

- Python, Jupyter Notebook
- NumPy, pandas, scikit-learn
- matplotlib

## Running it

Open the notebook in Jupyter or Google Colab and run the cells in order. It expects a `mushrooms.csv` file next to it (the mushroom dataset is not included in this repository).
