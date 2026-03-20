GameShot Classifier
An end-to-end computer vision project that classifies gaming screenshots by game title and scores their aesthetic quality.
Features

24 game classes — EfficientNet-B0 fine-tuned on 26,000+ screenshots
99.2% validation accuracy using 2-phase transfer learning
Aesthetic quality scorer — sharpness, exposure, and composition signals
Grad-CAM visualizations — see what the model focuses on

How to use

Upload any gaming screenshot
Get instant game identification with confidence scores
See the aesthetic quality breakdown
View the Grad-CAM heatmap showing model attention

Model Details

Architecture: EfficientNet-B0 (timm)
Training: 2-phase fine-tuning (frozen backbone warmup → full fine-tune)
Dataset: HuggingFace Gameplay_Images + Steam CDN + Reddit
Augmentation: Albumentations (flip, brightness, hue, blur, dropout)
