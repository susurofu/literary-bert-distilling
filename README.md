# Distilling Literary Sentiment from LLM Annotations into an Ordinal BERT Model

This is a repository for a preprint "Distilling Literary Sentiment from LLM Annotations into an Ordinal BERT Model.", the version 2 of this paper.
The code for version 1 may be found in the separate brach of this repository.

This repo contains:
1. sentiment_data:

"guten_sentiment_dec-9-10-40.csv" - dataset with training data. It is identical to the dataset[https://huggingface.co/datasets/susurofu/synthetic-sentiment-dataset-pg-gemma4-v2], which is available at Hugging Face. The train size configurations use first 1000, 5000, 10000, 15000, and 20000 rows of these dataset.

"9 - Hemingway, Ernest - The Old Man and the Sea.csv" conatins scores from Gemma 4 31B teacher models.

"annotator_2_arc.pkl", "annotator_2_arc.pkl", "human_average_arc.pkl" contain human annotations from Bizzoni and Feldkamp's study.

"machine_arcs.pkl" contains RoBERTa models sentiment scores from the same study of Bizzoni and Feldkamp

2. training_scripts

Contains training scripts which we used to train 3 classes of models.
Three architectures, BERT with ordinal regression, conventional regression, and milticlass sentiment classifications were trained for 20 seeds each on the dataset of 1000, 5000, 10000, 15000, and 20000 pairs of sentences and predicted sentiment. 

Indeed, there was applied a split into 10% for test and 10% for validation, so only 80% of claimed rows came into effective training data. Training checkpoints and models' weights were saved during training but based on the training validation, the best model was saved and chekpoint weighs and optimizer were removed.

These final models were saved in "best-models". The current GitHub repo does not contain the weighs of the models.

3. results

This folder contains inferences of the trained models on Hemingway's sentences and their comparison against humman annotation and RoBERTa models. Also, it includes the code for the analysis of these results and auxilarry code we used to prepare tables for the paper. As documented in the paper, we measured 95% confidence interval avarage MAE and correlation (Kendall's tau) for all sentences and for only non-neutral sentences. The inference time was also measured and saved in the respective folder.

4. hf_upload

This folder contains the scripts to select best models on balacned MAE and correlation performance and the script to release these models. Currently, we released only best models of each size of ordinal architecture. The convential regression models we consider not worthy to release to the platform due to questionable practical use. We can release classification models upon request, however, considering that ordinal models provide a particular interest in the light of this studies.

## Training different BERT heads

- `model_trainer.py`: cumulative ordinal regression with binary cross-entropy.
- `model_trainer_classifier.py`: regular multiclass classification with cross-entropy and argmax predictions.
- `model_trainer_regression.py`: a single linear regression output trained with MAE (L1) loss.

All three expose `ModelTrainer` with the same data preparation, stratified splits, training parameters, evaluation, checkpoint saving, and per-epoch timing/metric history in `training_details.json`.

Each training run also appends start and finish timestamps (with the local timezone offset) and elapsed seconds to a separate `training.log` in its output directory. This measures the training loop, including in-training evaluation and checkpoint saving.

`trainer.train()` displays a training/validation loss plot in notebooks, refreshed in place at the same logging and evaluation events as the existing metrics table. The latest plot is also saved as `<output_dir>/loss_curve.png`, including when training from a script. Plotting requires `matplotlib`; use `trainer.train(plot_losses=False)` to disable it. Values are available in `trainer.loss_history`. To see more frequent updates, set smaller `logging_steps` and `eval_steps` (and matching `save_steps` when loading the best model).

```python
from model_trainer_classifier import ModelTrainer as ClassifierTrainer
from model_trainer_regression import ModelTrainer as RegressionTrainer

trainer = ClassifierTrainer(  # Use RegressionTrainer here for MAE regression.
    base_model="google-bert/bert-base-uncased",
    dataset="9 - Hemingway, Ernest - The Old Man and the Sea.csv",
    num_classes=10,
)
trainer.set_training_parameters(num_train_epochs=3)
trainer.train()
trainer.save_best_models()
```

After successfully exporting the model, `save_best_models()` (also available as
`save_best_model()`) removes model weights, weight shard indexes, and optimizer
tensors from temporary `checkpoint-*` directories for all three trainers. It keeps
the exported model, checkpoint logs and metadata, `trainer_state.json`,
`training_details.json`, `training.log`, and loss plots. Run
`evaluate_interim_models()` before saving: cleaned checkpoints cannot be evaluated
or used to resume training. Use `trainer.save_best_models(cleanup_checkpoints=False)`
to retain complete checkpoints.

Labels remain on the original integer scale `1..num_classes` for every trainer. The classifier converts them to zero-based indices internally for cross-entropy. For regression, `num_classes` specifies the label range; the head always has one output. Regression MAE/RMSE/Spearman use raw continuous predictions; accuracy, within-one accuracy, and quadratic kappa use rounded predictions clipped to the label range. Classification metrics use the argmax class. The best checkpoint is selected by validation MAE by default for all three trainers.

Load saved models with the corresponding class: `BertForOrdinalRegression`, `BertForMulticlassClassification`, or `BertForMAERegression` from its trainer module. Each variant has a separate default output directory.

## Inference for the new heads

```python
from sentiment_inference_classifier import ClassifierBertInference
from sentiment_inference_regression import RegressionBertInference

sentences = ["A wonderful day!", "A terrible experience."]
classifier = ClassifierBertInference("bert_sentiment_classifier/best_model")
labels = classifier.predict(sentences, output_file="results/classifier_predictions.json")

regressor = RegressionBertInference("bert_sentiment_regression_mae/best_model")
scores = regressor.predict(sentences, output_file="results/regression_predictions.json")
```

Both accept `max_len`, `batch_size`, and `device` just like `OrdinalBertInference`. Classifier predictions are integer labels in `1..num_classes` and JSON uses `sentiment_label`. Regression predictions are raw continuous scores, without rounding or clipping, and JSON uses `sentiment_score`. Outputs preserve input order, and `output_file` is optional.


## Trained models.
Models can be accessed via the links below:

- **BERT-large**: [`susurofu/literary-ordinal-bert-sentiment-en-large`](https://huggingface.co/susurofu/literary-ordinal-bert-sentiment-en-large) (340M)
- **BERT-base**: [`susurofu/literary-ordinal-bert-sentiment-en-base`](https://huggingface.co/susurofu/literary-ordinal-bert-sentiment-en-base) (110M)
- **BERT-medium**: [`susurofu/literary-ordinal-bert-sentiment-en-medium`](https://huggingface.co/susurofu/literary-ordinal-bert-sentiment-en-medium) (41.7M)
- **BERT-small**: [`susurofu/literary-ordinal-bert-sentiment-en-small`](https://huggingface.co/susurofu/literary-ordinal-bert-sentiment-en-small) (29.1M)
- **BERT-mini**: [`susurofu/literary-ordinal-bert-sentiment-en-mini`](https://huggingface.co/susurofu/literary-ordinal-bert-sentiment-en-mini) (11.3M)
- - **BERT-tiny**: [`susurofu/literary-ordinal-bert-sentiment-en-tiny`](https://huggingface.co/susurofu/literary-ordinal-bert-sentiment-en-tiny) (11.3M)


The model's page contains their evaluation metrics against the annotated Hemingway's novel and popular RoBERTa models.

## Training dataset 
Training dataset is available via this link: [`susurofu/synthetic-sentiment-dataset-pg-gemma4`](https://huggingface.co/datasets/susurofu/synthetic-sentiment-dataset-pg-gemma4-v1).
This is the extended version of the dataset used in v1.


## Credentials

The human-annotated sentences of E. Hemingway's *The Old Man and the Sea" and sentiment scores for roberta_twt and roberta_twt_xlm are taken from Yuri Bizzoni and Pascale Feldkamp. 2024. Sentiment
analysis for literary texts: Hemingway as a case-
study. *Journal of Data Mining & Digital Humanities*,
NLP4DH:1–20.


