# Stanford Dogs Classification — EfficientNet-B0

This repository contains an implementation of a dog-breed classification model trained on the Stanford Dogs Dataset (120 breeds).  
The goal of this project is to build a high-accuracy classifier using transfer learning, evaluate multiple architectures, and eventually support open-set (“Unknown breed”) prediction.

This repository currently includes the EfficientNet-B0 baseline model, training pipeline, and milestone reports.

---

## Project Structure

project/  
• data/  
 • Images/  
 • train_list.mat  
 • test_list.mat  
• train_efficientnet_b0.py  
• Milestone1.pdf  
• Milestone2.pdf  
• README.md  

---

## Dataset: Stanford Dogs (120 Classes)

• Train samples: 8,178  
• Validation samples: 2,044  
• Total classes: 120  
• Source: ImageNet dog subset  
• Input size: 224×224  

Dataset folder structure:

data/  
• Images/  
• train_list.mat  
• test_list.mat  

---

## Model: EfficientNet-B0 (Transfer Learning Baseline)

### Architecture
• Pretrained EfficientNet_B0_Weights.DEFAULT  
• Frozen convolutional feature extractor  
• Custom classifier head: Dropout(0.4) → Linear(in_features → 120)

### Training Configuration
• Optimizer: Adam  
• Loss: Cross-Entropy  
• Epochs: 30  
• Batch size: 32  
• LR schedule: StepLR (decay ×0.1 every 7 epochs)

---

## Training Results (EfficientNet-B0)

**Best Validation Accuracy:** 77.81% (Epoch 25)  
**Final Validation Loss:** ~1.52  
**Training Time:** ~1 hour (GPU-dependent)

### Training Behavior
• Rapid accuracy gain in the first few epochs  
• Validation loss stabilizes around epochs 10–15  
• Slight overfitting after epoch 20  
• Stable convergence with scheduled LR decay

Output plots generated automatically:  
• efficientnet_b0_training_plots.png  
• efficientnet_b0_training_plots.pdf  

---

## 🚀 How to Run the Model

### 1. Load required modules (example: BU SCC)
module load python3/3.8.10  
module load pytorch/1.13.1  

### 2. Run training
python3 train_efficientnet_b0.py  

### Output files
• efficientnet_b0_best.pth — best model weights  
• PNG and PDF plots showing training curves  

---

## 🔍 Next Steps

• Fine-tune deeper EfficientNet blocks instead of freezing all feature layers  
• Add stronger training augmentation (Mixup, CutMix, RandAugment)  
• Add per-class metrics such as confusion matrix and per-breed accuracy  

---

## 📝 Milestones

### Milestone 1
• Project goal  
• Dataset justification  
• Initial plan  

### Milestone 2
• Working training pipeline  
• EfficientNet-B0 results  
• Improvement roadmap  

---

## ✨ Author

**Jihye Lee**  
Boston University — Computer Science  
GitHub: https://github.com/jihyeleekr
