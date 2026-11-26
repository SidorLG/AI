# Car Evaluation: Rule-Based AI

This project compares two rule-based classifiers on the UCI Car Evaluation dataset: a manually specified rule set and a greedy rule-induction decision list.

## Dataset

- **car.data** contains 1,728 labelled examples.
- **car.names** describes six categorical features: buying, maint, doors, persons, lug_boot and safety.
- Target classes: **unacc**, **acc**, **good** and **vgood**.

## Methods and evaluation

The handcrafted classifier applies explicit domain rules. The induced classifier searches feature-value conditions and builds an ordered list of rules from the training data. Evaluation uses a stratified 80/20 train/test split with random seed 42.

## Run in VS Code

1. Open this project folder in VS Code and select a Python interpreter.
2. Open **Run and Debug** (Ctrl+Shift+D).
3. Choose **Rule-based car evaluation** and press **F5**.

The launch configuration in **.vscode/launch.json** runs **car_rule.py** with **car.data** and writes outputs to **results/**. The program uses Python’s standard library and requires no additional packages.

## Results

| Classifier | Accuracy | Macro-F1 | Balanced accuracy |
|---|---:|---:|---:|
| Handcrafted rules | 0.7601 | 0.5541 | 0.6065 |
| Induced decision list | 0.9711 | 0.9623 | 0.9852 |

The confusion matrices are in **results/confusion_matrices.csv**, the induced rules in **results/induced_rules.txt**, and the full metrics in **results/metrics.json**.

## Scope

These scores describe prediction of the dataset’s labels. They do not establish real-world vehicle quality or consumer preference.