import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, classification_report

try:
    df = pd.read_csv("emails.csv")
    print("Veri seti başarıyla yüklendi.")
    print(df.head())

    
    print("\nVeri hazırlama adımı...")
    
    
    if df['text'].isnull().any():
        print(f"Tespit edilen {df['text'].isnull().sum()} eksik 'text' verisi boş metin ile dolduruluyor.")
        df['text'] = df['text'].fillna('')
    
    
    X = df['text']
    y = df['spam']
    
    
    print("\n'spam' sütunu değer dağılımı:")
    print(y.value_counts(normalize=True))

    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.25,  
        random_state=42, 
        stratify=y
    )
    
    print(f"\nEğitim seti boyutu: {len(X_train)} e-posta")
    print(f"Test seti boyutu: {len(X_test)} e-posta")

    
    print("\nMetin verisi TF-IDF ile vektörleştiriliyor...")
    
    
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)

    
    X_train_tfidf = vectorizer.fit_transform(X_train)

    
    X_test_tfidf = vectorizer.transform(X_test)

    print(f"Metinler, {X_train_tfidf.shape[1]} özellik (kelime) içeren vektörlere dönüştürüldü.")

    

    
    print("\nModel 1: Naive Bayes (MultinomialNB) eğitiliyor...")
    nb_model = MultinomialNB()
    nb_model.fit(X_train_tfidf, y_train)
    
    
    print("Model 2: Lojistik Regresyon eğitiliyor...")
    
    lr_model = LogisticRegression(solver='liblinear', random_state=42)
    lr_model.fit(X_train_tfidf, y_train)

    print("Her iki model de başarıyla eğitildi.")

    
    print("\n--- MODEL DEĞERLENDİRME ---")

    
    y_pred_nb = nb_model.predict(X_test_tfidf)
    y_pred_lr = lr_model.predict(X_test_tfidf)

    
    acc_nb = accuracy_score(y_test, y_pred_nb)
    prec_nb = precision_score(y_test, y_pred_nb, pos_label=1) # 1 = Spam
    
    
    acc_lr = accuracy_score(y_test, y_pred_lr)
    prec_lr = precision_score(y_test, y_pred_lr, pos_label=1) # 1 = Spam

    
    print("\n### Model 1: Naive Bayes Sonuçları ###")
    print(f"Doğruluk (Accuracy): {acc_nb:.4f}")
    print(f"Kesinlik (Precision - Spam(1) için): {prec_nb:.4f}")
    print("\nDetaylı Sınıflandırma Raporu (Naive Bayes):")
    
    print(classification_report(y_test, y_pred_nb, target_names=['Spam Değil (0)', 'Spam (1)']))
    
    print("\n### Model 2: Lojistik Regresyon Sonuçları ###")
    print(f"Doğruluk (Accuracy): {acc_lr:.4f}")
    print(f"Kesinlik (Precision - Spam(1) için): {prec_lr:.4f}")
    print("\nDetaylı Sınıflandırma Raporu (Lojistik Regresyon):")
    print(classification_report(y_test, y_pred_lr, target_names=['Spam Değil (0)', 'Spam (1)']))

except FileNotFoundError:
    print(f"HATA: 'emails.csv' dosyası bulunamadı.")
except Exception as e:
    print(f"Analiz sırasında bir hata oluştu: {e}")