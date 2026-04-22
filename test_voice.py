import os, librosa, soundfile
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

print("--- 🎙️ نظام تحليل المشاعر الشامل (Training + Demo) ---")

# المسار المباشر اللي اشتغل معانا قبل كدة
base_path = r"C:\Users\bm255\OneDrive\Documents\مشاريعي\code alpha\machine learning\voice\archive"

def extract_feature(file_name):
    try:
        with soundfile.SoundFile(file_name) as sf:
            X = sf.read(dtype='float32')
            sample_rate = sf.samplerate
            mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=40).T, axis=0)
            if isinstance(mfccs, np.ndarray) and mfccs.shape == (40,):
                return mfccs
        return None
    except: return None

emotions_map = {'01':'neutral', '02':'calm', '03':'happy', '04':'sad', '05':'angry', '06':'fearful'}
x, y = [], []

if not os.path.exists(base_path):
    print(f"❌ المسار غير موجود: {base_path}")
else:
    print(f"⏳ جاري تدريب الموديل على البيانات... (انتظر دقيقة)")
    for root, dirs, files in os.walk(base_path):
        for file in files:
            if file.endswith(".wav"):
                parts = file.split("-")
                if len(parts) >= 3 and parts[2] in emotions_map:
                    f = extract_feature(os.path.join(root, file))
                    if f is not None:
                        x.append(f)
                        y.append(emotions_map[parts[2]])
    
    if len(x) > 0:
        X_final = np.array(x)
        Y_final = np.array(y)
        X_train, X_test, y_train, y_test = train_test_split(X_final, Y_final, test_size=0.2, random_state=42)
        
        model = MLPClassifier(hidden_layer_sizes=(300,), max_iter=500, alpha=0.01)
        model.fit(X_train, y_train)
        
        acc = accuracy_score(y_test, model.predict(X_test))
        print(f"✅ تم التدريب بنجاح! الدقة: {acc*100:.2f}%")
        
        # --- بداية العرض (Demo) ---
        print("\n" + "="*40)
        print("🎤 العرض شغال.. تقدر تجرب أي ملف دلوقتي")
        print("="*40)
        
        while True:
            user_input = input("\n📥 اسحب ملف (.wav) هنا ودوس Enter (أو اكتب exit): ").strip().replace('"', '')
            if user_input.lower() == 'exit': break
            
            if os.path.exists(user_input):
                test_feature = extract_feature(user_input)
                if test_feature is not None:
                    prediction = model.predict([test_feature])
                    print(f"🎭 النتيجة المتوقعة (Output): [{prediction[0].upper()}]")
                else:
                    print("❌ فشل في تحليل خصائص الملف.")
            else:
                print("❌ الملف غير موجود، تأكد من المسار.")
    else:
        print("❌ فشل في العثور على ملفات للتدريب.")
        