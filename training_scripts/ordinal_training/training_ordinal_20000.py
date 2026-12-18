from model_trainer import ModelTrainer

import pandas as pd
import tqdm as tqdm

seeds = [903162,
 8717,
 757386,
 624937,
 830788,
 736147,
 296773,
 644061,
 958784,
 103173,
 915687,
 786131,
 600110,
 831374,
 588352,
 589351,
 586973,
 943538,
 986394,
 782340]

learning_size = 21509
report_learning_size = 20000



sentiment_df = pd.read_csv("sentiment_data/guten_sentiment_dec-9-10-40.csv")

base_models = {
    #"large": "google-bert/bert-large-uncased",
    "base": "google-bert/bert-base-uncased",
    "medium": "google/bert_uncased_L-8_H-512_A-8",
    "small": "google/bert_uncased_L-4_H-512_A-8",
    "mini": "google/bert_uncased_L-4_H-256_A-4"
}
remaining_models = {"large": "google-bert/bert-large-uncased"} # complete unfinished models
remaining_seeds = [986394, 782340]


for m in remaining_models.keys():
    print(m)
    base_model = remaining_models[m]
    for seed in tqdm.tqdm(remaining_seeds):
        try:
            print(f"\n{seed} seed is being trained")

            trainer = ModelTrainer(
                base_model=base_model,
                dataset=sentiment_df[:learning_size],
                num_classes=10,
                max_len=256,
                output_dir=f"ordinal_models/{report_learning_size}/{m}-{seed}",
                seed=seed
            )

            df = trainer.read_validate_data()
            #print(df.head())

            trainer.set_training_parameters(
                    num_train_epochs=10,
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
                
                    dataloader_num_workers=0,
                    dataloader_persistent_workers=False,
                    dataloader_prefetch_factor=None,

                    load_best_model_at_end=True,
                    metric_for_best_model="mae",
                    greater_is_better=False,
                )
            
            trainer.tokenize_dataset()
            trainer.train(evaluate_test=False, plot_losses=True)

            results = trainer.evaluate(split="test")

            print("Test MAE:", results["test_mae"])
            print("Test RMSE:", results["test_rmse"])
            print("Test Accuracy:", results["test_accuracy"])

            checkpoints = trainer.evaluate_interim_models()
            #print(checkpoints)
            
            trainer.save_best_models(
                best_model_dir=f"best_models/ordinal/{report_learning_size}/{m}-{seed}"

            )
            print("\n\n\n")
        except Exception as e:
            print(f"Error occurred for seed {seed} and model {m}: {e}")
            continue


for m in base_models.keys():
    print(m)
    base_model = base_models[m]
    for seed in tqdm.tqdm(seeds):
        try:
            print(f"\n{seed} seed is being trained")

            trainer = ModelTrainer(
                base_model=base_model,
                dataset=sentiment_df[:learning_size],
                num_classes=10,
                max_len=256,
                output_dir=f"ordinal_models/{report_learning_size}/{m}-{seed}",
                seed=seed
            )

            df = trainer.read_validate_data()
            #print(df.head())

            trainer.set_training_parameters(
                    num_train_epochs=10,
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
                
                    dataloader_num_workers=0,
                    dataloader_persistent_workers=False,
                    dataloader_prefetch_factor=None,

                    load_best_model_at_end=True,
                    metric_for_best_model="mae",
                    greater_is_better=False,
                )
            
            trainer.tokenize_dataset()
            trainer.train(evaluate_test=False, plot_losses=True)

            results = trainer.evaluate(split="test")

            print("Test MAE:", results["test_mae"])
            print("Test RMSE:", results["test_rmse"])
            print("Test Accuracy:", results["test_accuracy"])

            checkpoints = trainer.evaluate_interim_models()
            #print(checkpoints)
            
            trainer.save_best_models(
                best_model_dir=f"best_models/ordinal/{report_learning_size}/{m}-{seed}"

            )
            print("\n\n\n")
        except Exception as e:
            print(f"Error occurred for seed {seed} and model {m}: {e}")
            continue

# training tiny in a separate case
for seed in tqdm.tqdm(seeds):
    try:
        print(f"\n{seed} seed is being trained")

        trainer = ModelTrainer(
            base_model="google/bert_uncased_L-2_H-128_A-2",
            dataset=sentiment_df[:learning_size],
            num_classes=10,
            max_len=256,
            output_dir=f"ordinal_models/{report_learning_size}/tiny-{seed}",
            seed=seed
        )

        df = trainer.read_validate_data()
        print(df.head())

        trainer.set_training_parameters(
            num_train_epochs=20,

            per_device_train_batch_size=32,
            per_device_eval_batch_size=128,
            gradient_accumulation_steps=1,

            learning_rate=1e-4,
            warmup_steps=0,
            weight_decay=0.01,
            max_grad_norm=1.0,

            bf16=True,
            fp16=False,

            eval_strategy="epoch",
            save_strategy="epoch",
            logging_steps=10,
            save_total_limit=10,

            load_best_model_at_end=True,
            metric_for_best_model="mae",
            greater_is_better=False,
            early_stopping_patience=8,

            dataloader_num_workers=0,
            dataloader_persistent_workers=False,
            dataloader_prefetch_factor=None,
            dataloader_pin_memory=False,
            
        )
        
        trainer.tokenize_dataset()
        trainer.train(evaluate_test=False, plot_losses=True)

        results = trainer.evaluate(split="test")

        print("Test MAE:", results["test_mae"])
        print("Test RMSE:", results["test_rmse"])
        print("Test Accuracy:", results["test_accuracy"])

        checkpoints = trainer.evaluate_interim_models()
        print(checkpoints)
        
        trainer.save_best_models(
            best_model_dir=f"best_models/ordinal/{report_learning_size}/tiny-{seed}"

        )
        print("\n\n\n")
    except Exception as e:
        print(f"Error occurred for seed {seed}: {e}")
        continue
    
    