# SMART HELP BOT (School Inclusive Assistant)

A computer-vision project for a school “smart helper” robot concept.
Works with a USB camera and detects:

- **2 registered faces** → greets by name (e.g., “Dimash, qалайсың?” / “Nurislam, qалайсың?”)
- **3 QR codes** → speaks locations (Library / Math room / Cafeteria)
- **Green / Red color cues** → speaks commands (“Go” / “Stop”)

> This repository contains code only.  
> **No personal photos and no trained face models are included** for privacy.

## Features
- Face recognition (LBPH) using OpenCV
- QR detection using `cv2.QRCodeDetector`
- Color detection in HSV space
- Speech output:
  - Windows: PowerShell SAPI (System.Speech)

## Requirements
- Python 3.10+ (tested on Windows)
- USB camera

Install dependencies:

pip install -r requirements.txt

Quick Start (Windows)
Collect face images for each person:

python collect_faces.py
Put images into:

data/faces/Person1/

data/faces/Person2/

Train the face model:

python train_faces.py
Run the final demo:

python smart_help_bot_final.py
QR Codes
Generate 3 QR codes with the following exact text:

LIB → “Кітапхана”

MATH → “Математика кабинеті”

CAFE → “Асхана”

Privacy
Do NOT upload real students’ photos to GitHub.

Trained model files in models/ are ignored by .gitignore.

Project Status
Prototype / demo version.

Authors
Team: Baktybai Dinmukhamed , Smatilla Nurislam

Code + integration: (your name / GitHub username here)

Assistant: ChatGPT (helped with structure and code suggestions)
