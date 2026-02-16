## cell 1
!pip install -q ultralytics==8.3.0 roboflow gradio pytesseract opencv-python pillow supervision
!apt-get update && apt-get install -y -q tesseract-ocr libtesseract-dev

import torch
from torch.serialization import add_safe_globals
import ultralytics.nn.tasks
add_safe_globals([ultralytics.nn.tasks.DetectionModel])

print("All installed & fixed!")

## cell 2
import os
os.kill(os.getpid(), 9)

## cell 3
import os
import sqlite3
import cv2
import numpy as np
from ultralytics import YOLO
from roboflow import Roboflow
from PIL import Image as PILImage
import pytesseract
from datetime import datetime
import matplotlib.pyplot as plt
from IPython.display import display, HTML, IFrame
import gradio as gr

## cell 4
from google.colab import drive
drive.mount('/content/drive')

## cell 5
project_dir = "/content/drive/MyDrive/Indian_ANPR_Final"
os.makedirs(project_dir, exist_ok=True)
os.makedirs(f"{project_dir}/models", exist_ok=True)

## cell 6
db_path = f"{project_dir}/plates.db"
conn = sqlite3.connect(db_path, check_same_thread=False)
c = conn.cursor()
c.execute('''
    CREATE TABLE IF NOT EXISTS plates (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        plate_text TEXT,
        confidence REAL,
        timestamp TEXT,
        image_name TEXT
    )
''')
conn.commit()
conn.close()
print("Database initialized")

## cell 7
rf = Roboflow(api_key="wrp8ADcUhcQ43UTTtmm4")
project = rf.workspace("license-plate-detection-khhkb").project("indian-license-plate-detection-6tmbr")
dataset = project.version(1).download("yolov8")

dataset_path = dataset.location
print(f"Dataset ready: {dataset_path}")

## cell 8
import shutil

model_path = f"{project_dir}/models/indian_plate_best.pt"

if os.path.exists(model_path):
    print("Loading saved model...")
    model = YOLO(model_path)
else:
    print("Training YOLOv8 (30 epochs)...")
    model = YOLO("yolov8s.pt")
    model.train(
        data=f"{dataset_path}/data.yaml",
        epochs=30,
        imgsz=640,
        batch=16,
        name="indian_anpr",
        device=0,
        patience=10
    )

    best = "runs/detect/indian_anpr/weights/best.pt"
    if os.path.exists(best):
        shutil.copy(best, model_path)
    else:
        shutil.copy("runs/detect/indian_anpr/weights/last.pt", model_path)
    print(f"Model saved: {model_path}")

model = YOLO(model_path)
print("YOLOv8 Model Ready!")

## cell 9
import cv2
import numpy as np
import pytesseract
import re

def deskew_image(image):
    """Deskew image to improve OCR accuracy"""
    coords = np.column_stack(np.where(image > 0))
    if len(coords) == 0:
        return image
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated

def enhance_plate_image(img):
    """Apply multiple enhancement techniques for better OCR"""
    if img is None or img.size == 0:
        return None

    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Resize to standard height for consistency
        h, w = gray.shape
        target_height = 120
        if h < target_height:
            scale = target_height / h
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        # Bilateral filter to reduce noise while keeping edges sharp
        gray = cv2.bilateralFilter(gray, 11, 17, 17)

        return gray
    except Exception as e:
        print(f"Enhancement error: {e}")
        return None

def validate_indian_plate(text):
    """Validate if text matches Indian license plate patterns including new BH series"""
    if not text or len(text) < 6:
        return False

    clean = text.replace(" ", "").upper()

    # Indian plate patterns:
    # 1. Standard format: AA##AA#### or AA##AAA#### (e.g., DL01AB1234, KA05MJK6789)
    # 2. BH format: ##BH####A or ##BH####AA (e.g., 21BH1234PA, 24BH7169D)

    patterns = [
        r'^[A-Z]{2}\d{2}[A-HJ-NP-Z]{1}\d{1,4}$',        # AA##A#### (series with 1 letter)
        r'^[A-Z]{2}\d{2}[A-HJ-NP-Z]{2}\d{1,4}$',        # AA##AA#### (series with 2 letters)
        r'^[A-Z]{2}\d{2}[A-HJ-NP-Z]{3}\d{1,4}$',        # AA##AAA#### (series with 3 letters)
        r'^\d{2}BH\d{4}[A-HJ-NP-Z]{1}$',                # ##BH####A (BH series with 1 letter)
        r'^\d{2}BH\d{4}[A-HJ-NP-Z]{2}$',                # ##BH####AA (BH series with 2 letters)
    ]

    for pattern in patterns:
        if re.match(pattern, clean):
            return True

    return False

def correct_ocr_character(char, position, context):
    """
    Correct OCR character based on position in plate

    Position guide for standard format (AA##AA####):
    0-1: State code (letters)
    2-3: RTO code (digits)
    4-6: Series code (letters, 1-3 chars, no I/O)
    7-10: Unique number (digits)

    Position guide for BH format (##BH####AA):
    0-1: Year (digits)
    2-3: BH literal
    4-7: Unique number (digits)
    8-9: Category (letters, 1-2 chars, no I/O)
    """

    # Common OCR confusions
    letter_to_digit = {
        'O': '0', 'Q': '0', 'D': '0', 'U': '0',
        'I': '1', 'l': '1', '|': '1',
        'Z': '2', 'z': '2',
        'S': '5', 's': '5',
        'G': '6', 'g': '6',
        'T': '7', 't': '7',
        'B': '8', 'b': '8'
    }

    digit_to_letter = {
        '0': 'O',
        '1': 'I',
        '2': 'Z',
        '3': 'B',
        '5': 'S',
        '6': 'G',
        '8': 'B'
    }

    # BH series detection
    is_bh_series = 'BH' in context or (len(context) >= 2 and context[:2].isdigit())

    if is_bh_series:
        # BH Series format: ##BH####AA
        if position < 2:  # Year (digits)
            return letter_to_digit.get(char, char)
        elif position >= 2 and position < 4:  # BH literal
            if char in ['8', '3']:
                return 'B'
            if char in ['4', 'H']:
                return 'H'
            return char
        elif position >= 4 and position < 8:  # Unique number (digits)
            return letter_to_digit.get(char, char)
        else:  # Category letters (no I/O)
            if char in ['0', '1']:
                return digit_to_letter.get(char, char)
            if char in ['I', 'O']:  # Not allowed in series
                if char == 'I':
                    return 'J'  # Convert to nearby letter
                else:
                    return 'P'
            return char
    else:
        # Standard format: AA##AA####
        if position < 2:  # State code (letters)
            if char.isdigit():
                return digit_to_letter.get(char, char)
            return char
        elif position >= 2 and position < 4:  # RTO code (digits)
            return letter_to_digit.get(char, char)
        elif position >= 4 and position < 7:  # Series code (letters, no I/O)
            if char.isdigit():
                corrected = digit_to_letter.get(char, char)
            else:
                corrected = char
            # Avoid I and O in series
            if corrected == 'I':
                return 'J'
            elif corrected == 'O':
                return 'P'
            return corrected
        else:  # Unique number (digits)
            return letter_to_digit.get(char, char)

    return char

def extract_and_correct_text(raw_text):
    """Extract plate text and apply intelligent corrections"""
    if not raw_text:
        return []

    # Clean and prepare
    text = raw_text.upper().strip()
    text = re.sub(r'[^A-Z0-9]', '', text)  # Remove all non-alphanumeric

    if len(text) < 6:
        return []

    candidates = []

    # Strategy 1: Look for BH series pattern
    bh_pattern = r'\d{2}BH\d{4}[A-Z]{1,2}'
    for match in re.finditer(bh_pattern, text):
        candidate = match.group()
        corrected = ""
        for i, char in enumerate(candidate):
            corrected += correct_ocr_character(char, i, candidate)
        if validate_indian_plate(corrected):
            candidates.append(corrected)

    # Strategy 2: Look for standard format
    std_pattern = r'[A-Z]{2}\d{2}[A-Z]{1,3}\d{1,4}'
    for match in re.finditer(std_pattern, text):
        candidate = match.group()
        corrected = ""
        for i, char in enumerate(candidate):
            corrected += correct_ocr_character(char, i, candidate)
        if validate_indian_plate(corrected):
            candidates.append(corrected)

    # Strategy 3: Try sliding window for plates buried in noise
    for start in range(len(text)):
        for length in range(7, 13):  # Plates are 7-12 chars
            if start + length > len(text):
                break

            substring = text[start:start + length]

            # Try to identify format
            corrected = ""
            is_bh = False

            # Check if it looks like BH series
            if len(substring) >= 4 and substring[2:4] == 'BH':
                is_bh = True
            elif len(substring) >= 4:
                # Try correcting to BH
                maybe_bh = substring[:2]
                maybe_bh += correct_ocr_character(substring[2], 2, substring)
                maybe_bh += correct_ocr_character(substring[3], 3, substring)
                if maybe_bh[2:4] == 'BH':
                    is_bh = True

            for i, char in enumerate(substring):
                context = substring if is_bh else substring
                corrected += correct_ocr_character(char, i, context)

            if validate_indian_plate(corrected):
                candidates.append(corrected)

    # Remove duplicates while preserving order
    seen = set()
    unique_candidates = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique_candidates.append(c)

    return unique_candidates

def format_plate_number(plate_text):
    """Format plate number with proper spacing"""
    clean = plate_text.replace(" ", "").upper()

    # BH series: ## BH #### AA
    if 'BH' in clean and clean[2:4] == 'BH':
        year = clean[:2]
        number = clean[4:8]
        category = clean[8:]
        return f"{year} BH {number} {category}"

    # Standard format: AA ## AA ####
    state = clean[:2]
    rto = clean[2:4]

    # Find where series ends and number begins
    series_end = 4
    for i in range(4, len(clean)):
        if clean[i].isdigit():
            series_end = i
            break

    series = clean[4:series_end]
    number = clean[series_end:]

    return f"{state} {rto} {series} {number}"

def ocr_plate(img):
    """Enhanced OCR with multiple strategies specifically for Indian plates"""
    if img is None or img.size == 0:
        return "EMPTY"

    try:
        enhanced = enhance_plate_image(img)
        if enhanced is None:
            return "EMPTY"

        all_ocr_results = []

        # Multiple preprocessing approaches
        preprocessed_images = []

        # Method 1: Otsu thresholding
        _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        preprocessed_images.append(('otsu', otsu))
        preprocessed_images.append(('otsu_inv', cv2.bitwise_not(otsu)))

        # Method 2: Adaptive thresholding
        adaptive = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, 11, 2)
        preprocessed_images.append(('adaptive', adaptive))
        preprocessed_images.append(('adaptive_inv', cv2.bitwise_not(adaptive)))

        # Method 3: Multiple binary thresholds
        for thresh_val in [100, 130, 160, 190]:
            _, binary = cv2.threshold(enhanced, thresh_val, 255, cv2.THRESH_BINARY)
            preprocessed_images.append((f'binary_{thresh_val}', binary))
            preprocessed_images.append((f'binary_inv_{thresh_val}', cv2.bitwise_not(binary)))

        # Try OCR on each preprocessed image
        for name, processed in preprocessed_images:
            # Deskew
            try:
                deskewed = deskew_image(processed)
            except:
                deskewed = processed

            # Morphological operations to clean up
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            cleaned = cv2.morphologyEx(deskewed, cv2.MORPH_CLOSE, kernel, iterations=1)

            # Try multiple PSM modes
            for psm in [7, 8, 6, 11, 13]:
                config = f'--oem 3 --psm {psm}'
                text = pytesseract.image_to_string(cleaned, config=config).strip()

                if text and len(text) >= 4:
                    all_ocr_results.append(text)

        # Extract and correct candidates from all OCR results
        all_candidates = []
        for raw_text in all_ocr_results:
            candidates = extract_and_correct_text(raw_text)
            all_candidates.extend(candidates)

        if not all_candidates:
            return "UNREADABLE"

        # Remove duplicates
        unique_candidates = list(set(all_candidates))

        # Score candidates
        scored_results = []
        for candidate in unique_candidates:
            score = 0
            clean = candidate.replace(" ", "")

            # Perfect validation
            if validate_indian_plate(candidate):
                score += 200

            # Length scoring
            if 'BH' in clean:
                # BH series: ideal length 9-11
                if len(clean) == 10:  # ##BH####AA
                    score += 100
                elif len(clean) == 9:  # ##BH####A
                    score += 95
                elif len(clean) == 11:
                    score += 80
            else:
                # Standard: ideal length 9-11
                if len(clean) == 10:  # AA##AA####
                    score += 100
                elif len(clean) == 11:  # AA##AAA####
                    score += 95
                elif len(clean) == 9:
                    score += 90

            # Pattern matching
            if re.match(r'^[A-Z]{2}\d{2}[A-HJ-NP-Z]{1,3}\d{1,4}$', clean):
                score += 80
            elif re.match(r'^\d{2}BH\d{4}[A-HJ-NP-Z]{1,2}$', clean):
                score += 85

            # No I or O in series (except state code)
            series_part = clean[4:7] if 'BH' not in clean else clean[8:]
            if 'I' not in series_part and 'O' not in series_part:
                score += 50

            scored_results.append((score, candidate))

        # Get best result
        scored_results.sort(reverse=True, key=lambda x: x[0])
        best_plate = scored_results[0][1]

        # Format the output
        formatted = format_plate_number(best_plate)

        return formatted

    except Exception as e:
        print(f"OCR Error: {e}")
        import traceback
        traceback.print_exc()
        return "OCR_ERROR"

## cell 10
import sqlite3
import os
from datetime import datetime

db_path = "/content/drive/MyDrive/Indian_ANPR_Final/plates.db"

def detect_and_ocr(image, source="image"):
    """Process image and detect plates with OCR"""
    if image is None:
        return None, "No image provided"

    try:
        # Handle different input types
        if len(image.shape) == 2:
            img_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 3:
            img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = image

        # Run detection
        results = model(img_bgr, conf=0.25, verbose=False)[0]
        annotated = img_bgr.copy()
        found = []

        if results.boxes is None or len(results.boxes) == 0:
            return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), "No license plate detected"

        # Connect to database
        conn = sqlite3.connect(db_path, check_same_thread=False)
        cur = conn.cursor()

        saved_count = 0
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = box.conf.item()

            # Add padding to crop for better OCR
            pad = 5
            h, w = img_bgr.shape[:2]
            x1_pad = max(0, x1 - pad)
            y1_pad = max(0, y1 - pad)
            x2_pad = min(w, x2 + pad)
            y2_pad = min(h, y2 + pad)

            crop = img_bgr[y1_pad:y2_pad, x1_pad:x2_pad]

            # Skip if crop is too small
            if crop.shape[0] < 20 or crop.shape[1] < 50:
                continue

            text = ocr_plate(crop)

            # Visual feedback
            color = (0, 255, 0) if text not in ["UNREADABLE", "EMPTY", "OCR_ERROR"] else (0, 0, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

            # Text background for better visibility
            label = f"{text} ({conf:.2f})"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)
            cv2.rectangle(annotated, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), color, -1)
            cv2.putText(annotated, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 2)
            found.append(f"{text} ({conf:.2f})")

            # Save to database if valid
            if text not in ["UNREADABLE", "EMPTY", "OCR_ERROR"] and len(text.replace(" ", "")) >= 6:
                try:
                    # Check for duplicate in last 5 seconds
                    cur.execute("""
                        SELECT id FROM plates
                        WHERE plate_text = ?
                        AND datetime(timestamp) > datetime('now', '-5 seconds')
                        LIMIT 1
                    """, (text,))

                    if cur.fetchone() is None:
                        cur.execute("""
                            INSERT INTO plates (plate_text, confidence, timestamp, image_name)
                            VALUES (?, ?, ?, ?)
                        """, (text, float(conf), datetime.now().strftime("%Y-%m-%d %H:%M:%S"), source))
                        conn.commit()
                        os.sync()
                        saved_count += 1
                        print(f"SAVED TO DRIVE: {text} | Confidence: {conf:.2f} | From: {source}")
                except Exception as e:
                    print(f"FAILED TO SAVE: {e}")

        conn.close()

        if saved_count > 0:
            print(f"TOTAL SAVED FROM THIS {source.upper()}: {saved_count} plate(s)")

        info = "Detected: " + " | ".join(found) if found else "No valid plate"
        return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), info

    except Exception as e:
        print(f"ERROR IN PROCESSING: {str(e)}")
        import traceback
        traceback.print_exc()
        return image, f"Error: {str(e)}"

## cell 11 - REPLACE THIS CELL
def process_video(video_path, source):
    """Process video with frame skipping for efficiency"""
    if video_path is None:
        return None, "No video provided"

    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None, "Cannot open video"

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        out_path = "/tmp/processed_output.mp4"
        out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

        # Process every Nth frame for efficiency
        frame_skip = max(1, int(fps / 10))  # Process 10 frames per second for better detection
        frame_count = 0
        processed_count = 0

        print(f"Processing video: {total_frames} frames at {fps} FPS")
        print(f"Processing every {frame_skip} frames for efficiency")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # Process only selected frames
            if frame_count % frame_skip == 0:
                if source == "webcam":
                    frame = cv2.flip(frame, 1)

                # Convert to RGB for processing
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                processed_frame, _ = detect_and_ocr(frame_rgb, source=source)

                # Convert back to BGR for video writer
                processed_bgr = cv2.cvtColor(processed_frame, cv2.COLOR_RGB2BGR)
                out.write(processed_bgr)
                processed_count += 1

                if processed_count % 10 == 0:
                    print(f"Processed {processed_count} frames ({frame_count}/{total_frames})")
            else:
                # Write original frame for skipped frames
                if source == "webcam":
                    frame = cv2.flip(frame, 1)
                out.write(frame)

        cap.release()
        out.release()

        print(f"Video processing complete! Processed {processed_count} frames out of {frame_count}")
        return out_path, f"Processing complete! Analyzed {processed_count} frames. Plates saved to Google Drive."

    except Exception as e:
        print(f"Video processing error: {e}")
        import traceback
        traceback.print_exc()
        return None, f"Error processing video: {str(e)}"


def process_live_webcam(frame):
    """Process single frame from live webcam"""
    if frame is None:
        return None, "No frame provided"

    try:
        # Frame is already in RGB format from Gradio
        # Flip for mirror effect
        frame = cv2.flip(frame, 1)

        # Process the frame
        processed_frame, info = detect_and_ocr(frame, source="live_webcam")

        return processed_frame, info

    except Exception as e:
        print(f"Live webcam error: {e}")
        import traceback
        traceback.print_exc()
        return frame, f"Error: {str(e)}"


def capture_and_process(frame):
    """Capture single image from webcam and process"""
    if frame is None:
        return None, None, "No image captured"

    try:
        # Frame is already in RGB format from Gradio
        # Flip for mirror effect
        frame = cv2.flip(frame, 1)

        # Process the frame
        processed_frame, info = detect_and_ocr(frame, source="webcam_capture")

        return frame, processed_frame, info

    except Exception as e:
        print(f"Capture error: {e}")
        import traceback
        traceback.print_exc()
        return frame, None, f"Error: {str(e)}"


## cell 12 - REPLACE THIS CELL
import gradio as gr
from IPython.display import HTML
import sqlite3
import os

db_path = "/content/drive/MyDrive/Indian_ANPR_Final/plates.db"

def show_db():
    """Display database records in HTML table"""
    if not os.path.exists(db_path):
        return "<p style='color: orange; text-align: center;'>Database not found on Drive. Detect some plates first!</p>"

    try:
        conn = sqlite3.connect(db_path, check_same_thread=False)
        cur = conn.cursor()
        cur.execute("SELECT id, plate_text, confidence, timestamp, image_name FROM plates ORDER BY id DESC LIMIT 100")
        rows = cur.fetchall()
        conn.close()

        if not rows:
            return "<p style='text-align: center; color: gray;'>No plates detected and saved yet.<br>Try uploading an image/video or recording from webcam.</p>"

        html = """
        <style>
            table {width: 100%; border-collapse: collapse; font-family: Arial; font-size: 14px; margin-top: 10px;}
            th {background: #222; color: white; padding: 12px; position: sticky; top: 0;}
            td {padding: 10px; text-align: center; border-bottom: 1px solid #ddd;}
            tr:hover {background: #f5f5f5;}
            tr:nth-child(even) {background: #fafafa;}
            .stats {background: #f0f0f0; padding: 10px; margin-bottom: 10px; border-radius: 5px;}
        </style>
        <div class="stats">
            <strong>Total Records:</strong> """ + str(len(rows)) + """
        </div>
        <table>
            <tr>
                <th>ID</th>
                <th>Source</th>
                <th>Plate Number</th>
                <th>Confidence</th>
                <th>Timestamp</th>
            </tr>
        """
        for row in rows:
            source = row[4] if row[4] else "image"
            plate = row[1] if row[1] else "UNREADABLE"
            html += f"""
            <tr>
                <td>{row[0]}</td>
                <td>{source}</td>
                <td><strong>{plate}</strong></td>
                <td>{row[2]:.3f}</td>
                <td>{row[3]}</td>
            </tr>
            """
        html += "</table>"
        return html

    except Exception as e:
        return f"<p style='color: red;'>Database Error: {e}</p>"

## cell 13 - REPLACE THIS CELL
with gr.Blocks(title="Indian ANPR System") as demo:
    gr.Markdown("# Indian License Plate Recognition System")
    gr.Markdown("**Every detected plate is permanently saved to your Google Drive**")
    gr.Markdown("**Supports both standard (DL 01 AB 1234) and BH series (21 BH 1234 PA) plates**")

    with gr.Tabs():
        with gr.Tab("Image Upload"):
            gr.Markdown("Upload a clear image of a vehicle with visible license plate")
            with gr.Row():
                with gr.Column():
                    input_img = gr.Image(type="numpy", label="Upload Vehicle Image")
                with gr.Column():
                    output_img = gr.Image(label="Detection Result")
            info_img = gr.HTML(label="Detection Info")
            source_state_img = gr.State("image")
            input_img.change(detect_and_ocr, inputs=[input_img, source_state_img], outputs=[output_img, info_img])

        with gr.Tab("Video Upload"):
            gr.Markdown("Upload a video file. Processing analyzes every 10th frame for optimal detection.")
            with gr.Row():
                with gr.Column():
                    input_vid = gr.Video(label="Upload Video File", sources=["upload"])
                with gr.Column():
                    output_vid = gr.Video(label="Processed Video")
            vid_info = gr.HTML(label="Processing Info")
            source_state_vid = gr.State("video")
            input_vid.change(process_video, inputs=[input_vid, source_state_vid], outputs=[output_vid, vid_info])

        with gr.Tab("Record & Process"):
            gr.Markdown("Record from your webcam. Click Stop when done, then processing will begin automatically.")
            gr.Markdown("**Processing is optimized for better plate detection**")
            with gr.Row():
                with gr.Column():
                    input_cam = gr.Video(label="Record from Webcam", sources=["webcam"], include_audio=False)
                with gr.Column():
                    output_cam = gr.Video(label="Processed Video")
            cam_info = gr.HTML(label="Processing Info")
            source_state_cam = gr.State("webcam")
            input_cam.change(process_video, inputs=[input_cam, source_state_cam], outputs=[output_cam, cam_info])

        with gr.Tab("Webcam Capture"):
            gr.Markdown("### Capture Single Image from Webcam")
            gr.Markdown("Click 'Capture & Detect' button after the webcam preview loads")
            with gr.Row():
                with gr.Column():
                    webcam_input = gr.Image(sources=["webcam"], type="numpy", label="Live Webcam")
                    capture_btn = gr.Button("Capture & Detect", variant="primary")
                with gr.Column():
                    captured_img = gr.Image(label="Captured Image")
                    processed_capture = gr.Image(label="Detection Result")
            capture_info = gr.HTML(label="Detection Info")

            capture_btn.click(
                capture_and_process,
                inputs=[webcam_input],
                outputs=[captured_img, processed_capture, capture_info]
            )

        with gr.Tab("Live Detection"):
            gr.Markdown("### Real-time License Plate Detection")
            gr.Markdown("**Live processing** - Detections are saved to database in real-time")
            gr.Markdown("**Tip:** Hold the license plate steady for 2-3 seconds for best results")
            with gr.Row():
                with gr.Column():
                    live_webcam = gr.Image(sources=["webcam"], type="numpy", label="Live Webcam Feed", streaming=True)
                with gr.Column():
                    live_output = gr.Image(label="Live Detection Result", streaming=True)
            live_info = gr.HTML(label="Live Detection Info")

            live_webcam.stream(
                process_live_webcam,
                inputs=[live_webcam],
                outputs=[live_output, live_info],
                show_progress="hidden"
            )

        with gr.Tab("Database"):
            gr.Markdown("### Latest Detected Plates")
            gr.Markdown("All plates are stored permanently in your Google Drive at `/content/drive/MyDrive/Indian_ANPR_Final/plates.db`")
            db_view = gr.HTML()
            refresh = gr.Button("Refresh Database", variant="primary")
            refresh.click(show_db, outputs=db_view)

    # Load database on startup
    demo.load(show_db, outputs=db_view)

# Launch the interface
demo.launch(share=True, debug=True)