# LoRA Fine-Tuning vs Zero-Shot Classification
## Rice Exporter Customer Message Classification

### 1. Project Overview
This project compares a zero-shot language-model baseline with a
LoRA fine-tuned transformer for classifying customer messages for
a community-based rice exporter.

### 2. Classification Categories
- Shipment_Delay
- Payment_Issue
- Rice_Quality
- Export_Documentation
- Order_Inquiry

### 3. Dataset
- Total messages: 1,000
- Training set: 700
- Validation set: 150
- Test set: 150
- Input columns: text, label

The dataset is synthetic and template-based. Results should not be
interpreted as proof of equivalent performance on real customer data.

### 4. Model and Training
- Base model: Qwen/Qwen2.5-0.5B-Instruct
- Fine-tuning method: LoRA
- LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.1
- Epochs: 3
- Learning rates tested: 2e-4 and 5e-5
- Training hardware: Google Colab Tesla T4 GPU

### 5. Results

| Metric | Zero-Shot Baseline | LoRA (2e-4) |
|---|---:|---:|
| Test Accuracy | 0.3400 | 1.0000 |
| Test Macro-F1 | 0.3365 | 1.0000 |
| Total Test Inference Time | 31.64 sec | 64.54 sec |
| Average Time per Message | 0.211 sec | 0.430 sec |
| Training Time | Not applicable | 109.57 sec |

Validation results:
- Learning rate 2e-4: Accuracy 1.00, Macro-F1 1.0000
- Learning rate 5e-5: Accuracy 0.96, Macro-F1 0.9602
- Training time at 5e-5: 94.77 seconds

### 6. Error Analysis
The zero-shot baseline correctly classified 51 of 150 test messages
and incorrectly classified 99. The first 25 incorrect predictions
were selected for initial manual review.

Initial review of those 25 examples:
- Invalid prediction format: 10
- Shipment-related wording/category confusion: 9
- Ambiguous wording or semantic category confusion: 6

These are initial human-assigned categories and should be verified
against the individual messages before final submission.

### 7. Key Findings
On this test split, LoRA achieved higher accuracy and Macro-F1 than
the zero-shot baseline, with longer inference time per message.
The results are specific to this dataset and experimental setup.

### 8. Limitations
- The dataset is synthetic and template-based, not real customer data.
- Similar templates across random splits may cause pattern leakage.
- Perfect test performance does not guarantee real-world accuracy.
- Evaluation on diverse, independently collected customer messages
  is required before making production claims.

### 9. Main Output Files
- train.csv
- validation.csv
- test.csv
- zero_shot_predictions.csv
- lora_test_predictions.csv
- zero_shot_worst25_reviewed.csv
- final_model_comparison.csv
- accuracy_comparison.png
- rice_lora_lr2e4_adapter.zip

### 10. Future Improvements
- Evaluate on real, anonymized customer messages.
- Add more varied examples and independently collected test data.
- Review classification errors and invalid outputs.
- Measure inference speed under consistent hardware conditions.
