# LoRA Fine-Tuning vs. Zero-Shot Classification

## 1. Project Overview

This project evaluates whether parameter-efficient fine-tuning using Low-Rank Adaptation (LoRA) improves customer-message classification for a community-based rice exporter.

The fine-tuned model is compared with a zero-shot baseline using the same held-out test dataset.

## 2. Classification Categories

The system classifies incoming messages into five categories:

- Order_Inquiry
- Shipment_Delay
- Export_Documentation
- Rice_Quality
- Payment_Issue

## 3. Dataset

- Total messages: 1,000
- Training samples: 700
- Validation samples: 150
- Test samples: 150
- Classes: 5
- Samples per class: 200

The dataset contains synthetic, template-based customer messages. Therefore, the results should be interpreted as an experimental evaluation rather than proof of real-world performance.

## 4. Model and Training Setup

- Base model: Qwen/Qwen2.5-0.5B-Instruct
- Fine-tuning method: LoRA
- LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.1
- Target modules: q_proj and v_proj
- Training epochs: 3
- GPU environment: Google Colab Tesla T4

### Learning-rate experiments

Two learning rates were evaluated: 0.0002 and 0.00005. The model trained with a learning rate of 0.0002 achieved the stronger validation result and was selected for the final test evaluation.

## 5. Test Results

| Metric | Zero-Shot Baseline | LoRA Fine-Tuned |
|---|---:|---:|
| Accuracy | 34.00% | 100.00% |
| Macro-F1 | 0.3365 | 1.0000 |
| Total inference time | 31.64 s | 64.54 s |
| Average inference time | 0.211 s/message | 0.430 s/message |
| Fine-tuning time | Not applicable | 109.57 s |

The LoRA model improved test accuracy by 66 percentage points on this dataset. However, its measured inference time was higher than that of the zero-shot baseline.

## 6. Error Analysis

The zero-shot baseline produced 99 incorrect predictions out of 150 test messages. Twenty-five incorrect predictions were selected for initial manual review.

Initial review categories:

- Invalid prediction format: 10
- Shipment-related wording causing category confusion: 9
- Ambiguous wording or semantic category confusion: 6

These categories are preliminary manual annotations and should be checked against each individual message before final submission.

## 7. Key Findings

1. The zero-shot baseline struggled to consistently map messages to the required class labels.
2. LoRA fine-tuning substantially improved classification results on the synthetic test set.
3. Fine-tuning required approximately 109.57 seconds in the recorded training run.
4. The fine-tuned model had higher measured inference latency in this experiment.
5. The perfect test score requires cautious interpretation because the dataset uses synthetic, template-based messages.

## 8. Limitations and Future Work

The dataset is synthetic and may contain repeated wording patterns across the train, validation, and test splits. This may inflate evaluation scores and limit generalization to genuine customer messages.

Future work should include collecting independently written, anonymized customer messages; testing on a separate real-world dataset; reviewing all error annotations; and measuring inference latency under identical hardware and timing conditions.

## 9. Conclusion

This experiment demonstrates the potential of LoRA fine-tuning to improve classification on a controlled dataset. Further evaluation on independently collected customer messages is necessary before considering the system ready for operational use.