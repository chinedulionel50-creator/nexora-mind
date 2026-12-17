# Nexora Mind — ML model card

## Intended use
The Random Forest classifier suggests one of five study-planning strategies from task-load features and optional self-reported energy/pressure values. It is a productivity aid, not a medical or mental-health tool.

## Data and labels
The current benchmark contains 1,800 programmatically generated scenarios. Strategy labels are assigned by explicit product-design rules. A fixed random seed and stratified 75/25 train/test split are used. The held-out set contains 450 scenarios. This is a synthetic benchmark, not a sample of students and not an independent human-labelled dataset.

## Evaluation
The app reports held-out accuracy, macro precision, macro recall, macro F1, a confusion matrix, feature importance, and a majority-class DummyClassifier baseline. These metrics measure agreement with the synthetic rule labels only. They do not establish real-world usefulness, fairness, clinical validity, or student outcomes.

## Live inference
The Insights page includes a profile simulator that sends seven bounded feature values to the trained Random Forest and displays its predicted planning strategy and class probability distribution. The displayed probabilities are model outputs and should not be interpreted as calibrated certainty.

## Limitations and next steps
- Validate with consented, appropriately governed real-world usability research before making outcome claims.
- Review class balance, subgroup performance, calibration, and drift before deployment at scale.
- Do not use the model to diagnose, screen, or make high-stakes decisions about students.
- Synthetic labels encode the project's own planning rules, so high scores can reflect recovery of those rules rather than learning general student behaviour.
