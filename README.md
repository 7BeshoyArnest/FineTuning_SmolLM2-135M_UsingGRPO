# Fine-Tuning SmolLM-135M-Instruct with GRPO

Fine-tuning a small language model with Group Relative Policy Optimization (GRPO) and LoRA, then serving it with FastAPI and a Streamlit app.

Live demo (Streamlit): https://7beshoyarnest-finetuning-smollm2-135m-u-streamlit-appapp-3zmsha.streamlit.app/

## Project overview

This project fine-tunes `HuggingFaceTB/SmolLM-135M-Instruct` with GRPO from the `trl` library, using LoRA for parameter-efficient training. The task is length-controlled summarization: the reward function pushes completions toward a target length.

The training notebook follows the GRPO tutorial from the Hugging Face course (Ben Burtenshaw and Maxime Labonne). The deployment part (FastAPI backend, Streamlit app, Docker) is added on top.

The fine-tuned model is published on the Hugging Face Hub as `7beshoyarnest/fine_tuned_SmolGRPO-135M_using_GRPO`.

## Key concepts

- GRPO: a reinforcement learning method that samples several completions per prompt and optimizes on their relative rewards.
  
- LoRA: trains small adapter matrices instead of all weights.
  
- TRL: provides the `GRPOTrainer`.
  
- FastAPI: inference API.
  
- Streamlit: web UI.
  
- Weights & Biases: experiment tracking.

## Project structure

```
FineTuning_SmolLM2-135M_UsingGRPO/

├── grpo_finetune.ipynb        # training notebook (GRPO + LoRA)

├── grpo_finetune.pdf          # PDF export of the notebook

├── api/main.py                # FastAPI inference backend

├── streamlit_app/app.py       # Streamlit frontend

├── training_metrics/          # reward and step-time plots

├── streamlit_app.png          # app screenshot

├── Dockerfile

├── requirements.txt

├── requirements-docker.txt

└── URLs.txt
```

## Dataset

`mlabonne/smoltldr` (https://huggingface.co/datasets/mlabonne/smoltldr): prompts paired with short summaries.

| Split | Samples |

| --- | --- |

| Train | 2,000 |

| Validation | 200 |

| Test | 200 |

Only the train split is used for GRPO training in the notebook.

## Model

- Base model: `HuggingFaceTB/SmolLM-135M-Instruct` (https://huggingface.co/HuggingFaceTB/SmolLM-135M-Instruct)
  
- Method: LoRA + GRPO
  
- Trainable parameters: 4,884,480 of 139,399,488 (3.5%)

## Training details

LoRA: `r=16`, `lora_alpha=32`, `target_modules="all-linear"`, task type `CAUSAL_LM`.

Reward function. It rewards completions whose length in characters (not tokens) is close to 50:

```python
def reward_len(completions, **kwargs):
    return [-abs(50 - len(completion)) for completion in completions]
```

GRPO configuration:

| Setting | Value |

| --- | --- |

| Learning rate | 2e-5 |

| Batch size per device | 8 |

| Gradient accumulation steps | 2 |

| Max prompt length | 512 |

| Max completion length | 96 |

| Generations per prompt | 8 |

| Epochs | 1 |

| Precision | bf16 |

| Optimizer | AdamW (`adamw_torch`) |

| Logging | Weights & Biases |

## Experiment tracking

Runs were logged to Weights & Biases (reward, loss and generation statistics): https://wandb.ai/beshoyarnest01-minia-university/GRPO

Reward and step-time plots are in `training_metrics/`.

## Benchmark result

Evaluated with TPN Bench (https://bench.trueperformancenetwork.com/) and lm-evaluation-harness (https://github.com/EleutherAI/lm-evaluation-harness).

| Benchmark | Metric | Score |

| --- | --- | --- |

| ARC-Challenge | Normalized accuracy | 27.99% |

- Test samples: 1,172
  
- Model revision: `9b01868`
  
- Mode: plain prompts, vLLM backend
  
- Full report: https://bench.trueperformancenetwork.com/orders/04250ff2-c3a8-4752-89e7-449944ebf542

This score is for the fine-tuned model only. No base-model comparison was run, so it does not show whether GRPO helped or hurt. The reward in this project targets output length, not benchmark accuracy.

## Run locally

FastAPI backend:

```bash
pip install -r requirements.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

`POST /generate` takes a JSON body with `prompt` (and optional `max_new_tokens`) and returns `generated_text`.

Streamlit app:

```bash
streamlit run streamlit_app/app.py
```

The Streamlit app starts the FastAPI backend inside its own process, so one command runs both.

Docker:

```bash
docker build -t grpo-smollm -f Dockerfile .
docker run -p 8501:8501 --name grpo-smollm-container grpo-smollm
```

## Use cases

- Length-controlled summarization demos
  
- Learning GRPO and TRL on a small model

## Limitations and next steps

- The reward counts characters and only targets length; it does not measure summary quality.
  
- No before/after evaluation against the base model yet.
  
- Backend and frontend are not deployed separately.

## Author

Beshoy Arnest. GitHub: https://github.com/7BeshoyArnest. LinkedIn: https://www.linkedin.com/in/beshoy-arnest-a3548a23a/


Beshoy Arnest. GitHub: https://github.com/7BeshoyArnest. LinkedIn: https://www.linkedin.com/in/beshoy-arnest-a3548a23a/
