from model_trainer_classifier import ModelTrainer

import pandas as pd
from tqdm.auto import tqdm

seeds = [
    903162, 8717, 757386, 624937, 830788,
    736147, 296773, 644061, 958784, 103173,
    915687, 786131, 600110, 831374, 588352,
    589351, 586973, 943538, 986394, 782340,
]

learning_size = 16151
report_learning_size = 15000

sentiment_df = pd.read_csv(
    "sentiment_data/guten_sentiment_dec-9-10-40.csv"
)

base_models = {
    "large": "google-bert/bert-large-uncased",
    "base": "google-bert/bert-base-uncased",
    "medium": "google/bert_uncased_L-8_H-512_A-8",
    "small": "google/bert_uncased_L-4_H-512_A-8",
    "mini": "google/bert_uncased_L-4_H-256_A-4",
    "tiny": "google/bert_uncased_L-2_H-128_A-2",
}

for model_name, base_model in base_models.items():
    print(f"\nTraining classifier: {model_name}")

    for seed in tqdm(seeds, desc=model_name):
        try:
            print(f"\nTraining {model_name}, seed={seed}")

            trainer = ModelTrainer(
                base_model=base_model,
                dataset=sentiment_df.iloc[:learning_size],
                num_classes=10,
                max_len=256,
                output_dir=(
                    f"classifier_models/{report_learning_size}/"
                    f"{model_name}-{seed}"
                ),
                seed=seed,
            )

            df = trainer.read_validate_data()

            parameters = dict(
                num_train_epochs=5,
                per_device_train_batch_size=32,
                per_device_eval_batch_size=128,

                bf16=True,
                fp16=False,

                disable_tqdm=False,
                logging_strategy="steps",
                logging_steps=10,
                logging_first_step=True,
                eval_strategy="epoch",
                save_strategy="epoch",
                #learning_rate = 0.5e-4,

                dataloader_num_workers=0,
                dataloader_persistent_workers=False,
                dataloader_prefetch_factor=None,

                load_best_model_at_end=True,
                metric_for_best_model="mae",
                greater_is_better=False,
            )

            # Preserve your separate settings for tiny.
            if model_name == "tiny":
                parameters.update(
                    num_train_epochs=10,
                    gradient_accumulation_steps=1,
                    learning_rate=1e-4,
                    warmup_steps=0,
                    weight_decay=0.01,
                    max_grad_norm=1.0,
                    save_total_limit=10,
                    early_stopping_patience=8,
                    dataloader_pin_memory=False,
                    logging_first_step=False,
                )

            trainer.set_training_parameters(**parameters)
            trainer.tokenize_dataset()

            trainer.train(
                evaluate_test=False,
                plot_losses=True,
            )

            # Evaluate the selected model once training finishes.
            results = trainer.evaluate(split="test")

            print("Test MAE:", results["test_mae"])
            print("Test RMSE:", results["test_rmse"])
            print("Test Accuracy:", results["test_accuracy"])

            # Must run before saving triggers checkpoint cleanup.
            checkpoints = trainer.evaluate_interim_models()
            print(checkpoints)

            trainer.save_best_models(
                best_model_dir=(
                    f"best_models/classifier/{report_learning_size}/"
                    f"{model_name}-{seed}"
                )
            )

        except Exception as e:
            print(
                f"Error for model={model_name}, seed={seed}: {e}"
            )
            continue