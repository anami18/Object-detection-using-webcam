"""
YOLOv8 Model Builder and Fine-Tuning Script
-------------------------------------------
This script builds the YOLOv8 model, fine-tunes it on the COCO dataset,
and evaluates its performance metrics.

Prerequisites:
    pip install ultralytics
"""

import os
import subprocess
import sys

# Ensure ultralytics is installed
try:
    import ultralytics
    from ultralytics import YOLO
except ImportError:
    print("Installing the required 'ultralytics' library...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics"])
    from ultralytics import YOLO

def build_and_train():
    print("=== Step 1: Building the Model ===")
    # Initialize the YOLOv8 model using pre-trained nano weights ('yolov8n.pt').
    # This acts as our base CNN model for object detection.
    model = YOLO('yolov8n.pt')
    print("Model built successfully.")
    
    print("\n=== Step 2: Fine-Tuning (Training) ===")
    # Fine-tune the model on the COCO128 dataset.
    # The framework will automatically download 'coco128.yaml' and the images if not found locally.
    print("Starting training process...")
    results = model.train(
        data='coco128.yaml',         # Dataset config file
        epochs=10,                   # Number of training epochs (increase to 50+ for better accuracy)
        imgsz=640,                   # Image size
        batch=16,                    # Batch size
        project='yolo_build_run',    # Output directory for weights and logs
        name='finetuned_model',      # Sub-directory name
        device='cpu'                 # Use '0' instead of 'cpu' if you have an NVIDIA GPU
    )
    print("Training complete. Weights saved in 'yolo_build_run/finetuned_model/weights'.")
    
    print("\n=== Step 3: Evaluation ===")
    # Evaluate the newly trained model on the validation split
    metrics = model.val()
    
    print("\n--- Final Model Metrics ---")
    print(f"mAP@50-95: {metrics.box.map:.4f}")
    print(f"mAP@50:    {metrics.box.map50:.4f}")

if __name__ == '__main__':
    build_and_train()