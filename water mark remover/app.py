import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="darkgrid")

from flask import Flask, render_template, request, flash

app = Flask(__name__)
app.secret_key = "super_secret_key_for_showcase"

UPLOAD_FOLDER = os.path.join('static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def advanced_watermark_mask(img):
    """
    Creates a highly precise mask for watermarks scattered across the image
    by combining adaptive thresholding, gradient detection, and channel variances.
    """
   
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
   
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)
    
    
    thresh_adaptive = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, -5
    )
    
   
    _, thresh_global = cv2.threshold(gray, 210, 255, cv2.THRESH_BINARY)
    
    
    combined_mask = cv2.bitwise_or(thresh_adaptive, thresh_global)
    combined_mask = cv2.bitwise_or(combined_mask, gradient)
    
    
    clean_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, clean_kernel)
    
    
    dilation_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
    final_mask = cv2.dilate(combined_mask, dilation_kernel, iterations=1)
    
    return final_mask

def analyze_and_remove_watermark(image_path, output_path):
    """
    Processes the image using a multi-stage hybrid filtering framework,
    tracks color metrics via Pandas, and applies high-fidelity inpainting.
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError("Incompatible or corrupt image file.")

        
        mask = advanced_watermark_mask(img)

       
        channels = img.shape[2]
        pixel_sample = img.reshape(-1, channels)[:2000] 
        df = pd.DataFrame(pixel_sample, columns=['Blue', 'Green', 'Red'])

        
        plt.figure(figsize=(5, 3))
        sns.kdeplot(data=df, fill=True, palette="magma")
        plt.title("Detected Color Distribution")
        plt.tight_layout()
        plt.savefig(os.path.join(UPLOAD_FOLDER, 'analytics.png'))
        plt.close()

    
        min_dim = min(img.shape[0], img.shape[1])
        dynamic_radius = max(3, int(min_dim * 0.005)) 

       
        result = cv2.inpaint(img, mask, inpaintRadius=dynamic_radius, flags=cv2.INPAINT_NS)
        
        
        blurred_blend = cv2.bilateralFilter(result, d=5, sigmaColor=75, sigmaSpace=75)
        mask_normalized = mask.astype(float) / 255.0
        mask_3d = np.repeat(mask_normalized[:, :, np.newaxis], 3, axis=2)
        
       
        final_output = (blurred_blend * mask_3d + result * (1 - mask_3d)).astype(np.uint8)

        cv2.imwrite(output_path, final_output)
        return True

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