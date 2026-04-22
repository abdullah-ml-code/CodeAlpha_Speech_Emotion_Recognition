import os, librosa, soundfile, tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
from sklearn.neural_network import MLPClassifier

# --- 1. إعداد الموديل والتدريب السريع ---
base_path = r"C:\Users\bm255\OneDrive\Documents\مشاريعي\code alpha\machine learning\voice\archive"
emotions_map = {'01':'neutral', '02':'calm', '03':'happy', '04':'sad', '05':'angry', '06':'fearful'}

def extract_feature(file_name):
    try:
        with soundfile.SoundFile(file_name) as sf:
            X = sf.read(dtype='float32')
            sample_rate = sf.samplerate
            mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=40).T, axis=0)
            return mfccs if mfccs.shape == (40,) else None
    except: return None

x, y = [], []
print("⏳ جاري تحضير واجهة العرض... انتظر ثواني")

for root, dirs, files in os.walk(base_path):
    for file in files:
        if file.endswith(".wav"):
            parts = file.split("-")
            if len(parts) >= 3 and parts[2] in emotions_map:
                f = extract_feature(os.path.join(root, file))
                if f is not None: 
                    x.append(f)
                    y.append(emotions_map[parts[2]])
                if len(x) >= 1000: break # عينة كافية للعرض
    if len(x) >= 1000: break

model = MLPClassifier(hidden_layer_sizes=(300,), max_iter=500).fit(x, y)

# --- 2. بناء الأداة (الواجهة الرسومية) ---
def start_analysis():
    file_path = filedialog.askopenfilename(title="اختر ملف صوتي", filetypes=[("Audio Files", "*.wav")])
    if file_path:
        feature = extract_feature(file_path)
        if feature is not None:
            prediction = model.predict([feature])[0]
            # تحديث الواجهة بالنتيجة
            result_var.set(f"النتيجة: {prediction.upper()}")
            color = "#2ecc71" if prediction in ['happy', 'calm'] else "#e74c3c"
            result_label.config(fg=color)
        else:
            messagebox.showerror("خطأ", "الملف تالف أو غير مدعوم.")

# إعداد النافذة
app = tk.Tk()
app.title("CodeAlpha - مـحلل مشاعر الصوت")
app.geometry("500x400")
app.configure(bg="#1a1a1a")

tk.Label(app, text="Speech Emotion Analyzer", fg="#3498db", bg="#1a1a1a", font=("Courier", 18, "bold")).pack(pady=20)
tk.Label(app, text="قم برفع ملف الصوت لتحليل المشاعر المكتشفة", fg="#ecf0f1", bg="#1a1a1a", font=("Arial", 10)).pack()

btn = tk.Button(app, text="📁 اختيار ملف .wav", command=start_analysis, bg="#3498db", fg="white", font=("Arial", 12, "bold"), padx=20, pady=10, cursor="hand2")
btn.pack(pady=40)

result_var = tk.StringVar(value="في انتظار الملف...")
result_label = tk.Label(app, textvariable=result_var, fg="#95a5a6", bg="#1a1a1a", font=("Arial", 16, "bold"))
result_label.pack(pady=20)

print("✅ الأداة جاهزة الآن!")
app.mainloop()