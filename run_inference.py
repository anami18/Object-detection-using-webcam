"""
YOLOv8 Inference and Export Script
----------------------------------
Run this script AFTER your model has finished training.
It loads your custom fine-tuned weights to make predictions
on new images/video, and exports the model for deployment.
"""

import os
from ultralytics import YOLO

def run_inference_and_export():
    # 1. Locate your trained weights
    # By default, ultralytics saves the best weights from your training run here:
    custom_weights_path = 'yolo_build_run/finetuned_model/weights/best.pt'
    
    if not os.path.exists(custom_weights_path):
        print(f"Error: Could not find weights at {custom_weights_path}")
        print("Please ensure your training finished successfully first.")
        return

    print(f"=== Loading Custom Model from {custom_weights_path} ===")
    model = YOLO(custom_weights_path)
    
    print("\n=== Step 1: Running Inference on a Sample Image ===")
    # We will use one of the images from the coco128 dataset as a test
    sample_image = 'datasets/coco128/images/train2017/000000000081.jpg'
    
    if os.path.exists(sample_image):
        print(f"Predicting objects in {sample_image}...")
        # conf=0.5 means it will only show boxes where the model is 50%+ confident
        # save=True saves a copy of the image with the boxes drawn on it
        results = model.predict(source=sample_image, conf=0.5, save=True)
        
        # Print where the annotated image was saved
        print(f"Success! Annotated image saved to: {results[0].save_dir}")
    else:
        print("Sample image not found. You can replace 'sample_image' with the path to any local image (e.g., 'my_photo.jpg').")

    print("\n=== Running Live Webcam Inference ===")
    print("Note: A new window will pop up. Press 'q' on your keyboard to close it when you are done.")
    # source="0" targets your computer's default webcam. 
    # show=True opens the live video feed on your screen.
    model.predict(source="0", show=True, conf=0.5)

    print("\n=== Step 2: Exporting the Model for Deployment ===")
    # If you want to deploy this model to a web server, mobile app, or edge device,
    # it's best to export it from a PyTorch (.pt) file to an ONNX (.onnx) file.
    # ONNX runs faster in production environments.
    print("Exporting model to ONNX format...")
    export_path = model.export(format='onnx')
    print(f"Model successfully exported to: {export_path}")

if __name__ == '__main__':
    run_inference_and_export()
    