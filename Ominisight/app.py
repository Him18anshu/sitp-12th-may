import os
from flask import Flask, render_template, request, jsonify
from models_engine import OmniSightEngine

app = Flask(__name__)


UPLOAD_FOLDER = os.path.join('static', 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

try:
    engine = OmniSightEngine()
except Exception as e:
    print(f"CRITICAL ERROR: Failed to instantiate AI engines: {str(e)}")
    engine = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process_input():
   
    try:
        if not engine:
            raise RuntimeError("The backend AI computational engine is uninitialized.")
            
        user_text = request.form.get('analysis_text', '').strip()
        if not user_text:
            return jsonify({"status": "error", "message": "Input validation failed. Text field cannot be empty."}), 400
            
        # Ensure target system storage path exists via OS
        if not os.path.exists(app.config['UPLOAD_FOLDER']):
            os.makedirs(app.config['UPLOAD_FOLDER'])
            
        
        results = engine.pipeline_exec(user_text, app.config['UPLOAD_FOLDER'])
        
        return jsonify({"status": "success", "data": results})

    except ValueError as ve:
        return jsonify({"status": "error", "message": f"Mathematical processing constraint: {str(ve)}"}), 422
    except RuntimeError as re:
        return jsonify({"status": "error", "message": f"Server Core Exception: {str(re)}"}), 500
    except Exception as e:
        return jsonify({"status": "error", "message": f"An unhandled execution trace occurred: {str(e)}"}), 500

if __name__ == '__main__':
   
    app.run(host='0.0.0.0', port=5000, debug=True)