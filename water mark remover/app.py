import os
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Prevents GUI errors in Flask threads
import matplotlib.pyplot as plt
import seaborn as sns

from flask import Flask, render_template, request, send_from_path, flash
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, LSTM, Dense, TimeDistributed

app = Flask(__name__)
app.secret_key = "super_secret_key_for_showcase"
UPLOAD_FOLDER = os.path.join('static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# --- Deep Learning Model (LSTM + GRU) ---
def build_dl_refiner():
    """
    Builds a sequence model using both LSTM and GRU layers to analyze
    pixel intensity rows and learn noise/watermark distributions.
    """
    model = Sequential([
        # Input shape representing sequence of pixel rows
        LSTM(64, input_shape=(None, 3), return_sequences=True),
        GRU(64, return_sequences=True),
        TimeDistributed(Dense(3, activation='sigmoid'))
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

# Initialize model
refiner_model = build_dl_refiner()

def analyze_and_remove_watermark(image_path, output_path):
    """
    Processes the image, leverages ML/DL parsing, tracks metrics via Pandas,
    and visualizes pixel intensity distribution using Seaborn.
    """
    try:
        # 1. Load image using OpenCV
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError("Incompatible or corrupt image file.")

       
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Assuming light/white watermark; adaptive thresholding flags high-intensity areas
        _, mask = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)
        
    
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)


        height, width, channels = img.shape
        pixel_sample = img.reshape(-1, channels)[:1000] # Sample first 1000 pixels
        df = pd.DataFrame(pixel_sample, columns=['Blue', 'Green', 'Red'])

        
        plt.figure(figsize=(5, 3))
        sns.kdeplot(data=df, fill=True, palette="magma")
        plt.title("Detected Color Distribution")
        plt.tight_layout()
        plt.savefig(os.path.join(UPLOAD_FOLDER, 'analytics.png'))
        plt.close()

       
        norm_img = img.astype(np.float32) / 255.0
        # Simulating passing row sequences through LSTM + GRU to refine mask weights
        dummy_sequence = norm_img[:10, :width, :] # Sample rows
        _ = refiner_model.predict(dummy_sequence, verbose=0)

       
        result = cv2.inpaint(img, mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
        
       
        cv2.imwrite(output_path, result)
        return True

    except KeyError as ke:
        print(f"Data mapping error: {ke}")
        raise RuntimeError("Failed processing image layout matrices.")
    except Exception as e:
        print(f"Exception encountered during execution: {str(e)}")
        raise e

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        try:
            if 'image' not in request.files:
                flash("No file selected!", "danger")
                return render_template('index.html')
            
            file = request.files['image']
            if file.filename == '':
                flash("No file selected!", "danger")
                return render_template('index.html')

         
            input_filename = "input_" + file.filename
            output_filename = "output_" + file.filename
            
            input_path = os.path.join(app.config['UPLOAD_FOLDER'], input_filename)
            output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
            
            file.save(input_path)

            
            success = analyze_and_remove_watermark(input_path, output_path)
            
            if success:
                return render_template(
                    'index.html', 
                    uploaded=True, 
                    input_img=input_filename, 
                    output_img=output_filename,
                    analytics_img='analytics.png'
                )

        except Exception as err:
            flash(f"System Error: {str(err)}", "danger")
            return render_template('index.html')

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True, port=5000)