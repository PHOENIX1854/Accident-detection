import gradio as gr
import cv2
import tempfile
import os
import pandas as pd
from ultralytics import YOLO
import time

# Define the object classes
class_names = [
    'Bicycle', 
    'Bicycle crashes into another bicycle', 
    'Bicycle crashes into an object', 
    'Bicycle crashes into a person', 
    'Car', 
    'Car crashes into a bicycle', 
    'Car crashes into another car', 
    'Car crashes into an object', 
    'Car crashes into a person', 
    'Person'
]

def yolov10_inference(image, video, model_id, image_size, conf_threshold):
    model = YOLO('/Users/adityasharma/Desktop/A/project/fog/fae/best.pt')
    
    # Create a list to store the results table
    results_table = []

    # Handle image input
    if image:
        start_time = time.time()  # Start time for inference
        results = model.predict(source=image, imgsz=image_size, conf=conf_threshold)
        inference_time = time.time() - start_time  # Calculate inference time
        annotated_image = results[0].plot()
        
        # Initialize counters for each category
        category_counts = {class_name: 0 for class_name in class_names}

        # Count detected objects and map them to classes
        object_count = len(results[0].boxes)
        detected_classes = []
        for i in range(object_count):
            class_idx = int(results[0].boxes[i].cls)  # Get class index of the detected object
            detected_class = class_names[class_idx]
            detected_classes.append(detected_class)  # Map index to class name
            category_counts[detected_class] += 1  # Increment the counter for this class
        
        # Filter out categories with zero count
        filtered_category_counts = {k: v for k, v in category_counts.items() if v > 0}

        # Append results to the table
        results_table.append({
            "Frame": 1,
            "Detected Classes": ", ".join(detected_classes),
            "Category Counts": str(filtered_category_counts),
            "Inference Time (s)": inference_time
        })
        
        # Save the results table to a CSV file
        results_df = pd.DataFrame(results_table)
        output_table_path = tempfile.mktemp(suffix=".csv")
        results_df.to_csv(output_table_path, index=False)
        
        # Save the annotated image to a file
        output_image_path = tempfile.mktemp(suffix=".jpg")
        cv2.imwrite(output_image_path, annotated_image)
        
        return annotated_image[:, :, ::-1], output_image_path, output_table_path  # Return image and paths
    
    # Handle video input
    else:
        video_path = tempfile.mktemp(suffix=".webm")
        with open(video_path, "wb") as f:
            with open(video, "rb") as g:
                f.write(g.read())

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Create a temporary file for the output video
        output_video_path = tempfile.mktemp(suffix=".webm")
        out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'vp80'), fps, (frame_width, frame_height))

        frame_counter = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_counter += 1
            start_time = time.time()  # Start time for inference
            results = model.predict(source=frame, imgsz=image_size, conf=conf_threshold)
            inference_time = time.time() - start_time  # Calculate inference time
            annotated_frame = results[0].plot()
            out.write(annotated_frame)

            # Initialize counters for each category
            category_counts = {class_name: 0 for class_name in class_names}

            # Count detected objects and map them to classes
            object_count = len(results[0].boxes)
            detected_classes = []
            for i in range(object_count):
                class_idx = int(results[0].boxes[i].cls)  # Get class index of the detected object
                detected_class = class_names[class_idx]
                detected_classes.append(detected_class)  # Map index to class name
                category_counts[detected_class] += 1  # Increment the counter for this class
            
            # Filter out categories with zero count
            filtered_category_counts = {k: v for k, v in category_counts.items() if v > 0}
            
            # Append results to the table
            results_table.append({
                "Frame": frame_counter,
                "Detected Classes": ", ".join(detected_classes),
                "Category Counts": str(filtered_category_counts),
                "Inference Time (s)": inference_time
            })

        cap.release()
        out.release()

        # Save the results table to a CSV file
        results_df = pd.DataFrame(results_table)
        output_table_path = tempfile.mktemp(suffix=".csv")
        results_df.to_csv(output_table_path, index=False)

        return None, output_video_path, output_table_path  # Return video path and results table path


def yolov10_inference_for_examples(image, model_path, image_size, conf_threshold):
    annotated_image, _, _ = yolov10_inference(image, None, model_path, image_size, conf_threshold)
    return annotated_image


def app():
    with gr.Blocks():
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Image", visible=True)
                video = gr.Video(label="Video", visible=False)
                input_type = gr.Radio(
                    choices=["Image", "Video"],
                    value="Image",
                    label="Input Type",
                )
                model_id = gr.Dropdown(
                    label="Model",
                    choices=[
                        "yolov10n",
                        "yolov10s",
                        "yolov10m",
                        "yolov10b",
                        "yolov10l",
                        "yolov10x",
                        "yolov11n",
                    ],
                    value="/Users/adityasharma/Desktop/A/project/fog/fae/best.pt",
                )
                image_size = gr.Slider(
                    label="Image Size",
                    minimum=320,
                    maximum=1280,
                    step=32,
                    value=640,
                )
                conf_threshold = gr.Slider(
                    label="Confidence Threshold",
                    minimum=0.0,
                    maximum=1.0,
                    step=0.05,
                    value=0.25,
                )
                yolov10_infer = gr.Button(value="Detect Objects")

            with gr.Column():
                output_image = gr.Image(type="numpy", label="Annotated Image", visible=True)
                output_video = gr.Video(label="Annotated Video", visible=False)
                output_table = gr.File(label="Detection Results Table", visible=True)

        def update_visibility(input_type):
            image = gr.update(visible=True) if input_type == "Image" else gr.update(visible=False)
            video = gr.update(visible=False) if input_type == "Image" else gr.update(visible=True)
            output_image = gr.update(visible=True) if input_type == "Image" else gr.update(visible=False)
            output_video = gr.update(visible=False) if input_type == "Image" else gr.update(visible=True)

            return image, video, output_image, output_video

        input_type.change(
            fn=update_visibility,
            inputs=[input_type],
            outputs=[image, video, output_image, output_video],
        )

        def run_inference(image, video, model_id, image_size, conf_threshold, input_type):
            if input_type == "Image":
                return yolov10_inference(image, None, model_id, image_size, conf_threshold)
            else:
                return yolov10_inference(None, video, model_id, image_size, conf_threshold)


        yolov10_infer.click(
            fn=run_inference,
            inputs=[image, video, model_id, image_size, conf_threshold, input_type],
            outputs=[output_image, output_video, output_table],
        )


gradio_app = gr.Blocks()
with gradio_app:
    gr.HTML(
        """
    <h1 style='text-align: center'>
    ACCIDENT DETECTION
    </h1>
    """)
    
    with gr.Row():
        with gr.Column():
            app()
if __name__ == '__main__':
    gradio_app.launch(share=True)
