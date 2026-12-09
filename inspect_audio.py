import os

root = r"D:\Ruchi\Ruchi_Study\SY_IT-E_Ruchi\EDI\for-rerec"   # change to your folder

for folder, dirs, files in os.walk(root):
    audio = [f for f in files if f.lower().endswith((".wav", ".mp3", ".flac"))]
    if audio:
        print(f"{folder}  ->  {len(audio)} audio files")