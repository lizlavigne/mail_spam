# 📧 E-posta Spam Sınıflandırma Projesi

Bu proje, `emails.csv` veri setindeki e-posta metinlerini kullanarak bir e-postanın **spam (istenmeyen)** veya **ham (spam olmayan)** olduğunu sınıflandırmayı amaçlayan bir makine öğrenmesi modellemesidir.

## 🎯 Amaç

Bir e-postanın içeriğine (metnine) bakarak, o e-postanın spam (1) olup olmadığını (0) tahmin eden modeller geliştirmek ve bu modellerin performansını karşılaştırmak.

## 📊 Kullanılan Veri Seti

* **Dosya Adı:** `emails.csv`
* **Yapı:**
  * `text`: E-postanın tam metnini içerir (Özellik - **$X$**).
  * `spam`: E-postanın spam olup olmadığını belirten etiket (Hedef - **$y$**). (1 = Spam, 0 = Spam Değil)

## 🛠️ Analiz Akışı ve Kullanılan Yöntemler

Proje aşağıdaki adımları içermektedir:

1. **Veri Yükleme:** `emails.csv` dosyası `pandas` kütüphanesi ile yüklendi.
2. **Veri Hazırlama:**
   * Eksik (`NaN`) metin verileri, hatayı önlemek için boş metin (`''`) ile dolduruldu.
   * Veri seti, %75 Eğitim ve %25 Test olmak üzere ikiye ayrıldı (`train_test_split`). Veri setindeki spam/ham oranının korunması için `stratify=y` parametresi kullanıldı.
3. **Metin Sayısallaştırma (NLP - Özellik Çıkarımı):**
   * Makine öğrenmesi modelleri metinle doğrudan çalışamaz. Bu nedenle metinler, sayısal vektörlere dönüştürüldü.
   * Bu işlem için **`TfidfVectorizer` (TF-IDF)** kullanıldı.
   * `stop_words='english'` parametresi ile 'the', 'is', 'a' gibi yaygın ve anlamsız İngilizce kelimeler analizden çıkarıldı.
   * `max_features=5000` ile en sık kullanılan 5000 kelime/terim ile bir kelime dağarcığı (vocabulary) oluşturuldu.
4. **Modelleme:**
   * Eğitim verisi üzerinde iki farklı sınıflandırma modeli eğitildi:
     1. **`MultinomialNB` (Naive Bayes):** Metin sınıflandırma problemlerinde hızlı ve genellikle güçlü sonuçlar veren olasılıksal bir model.
     2. **`LogisticRegression` (Lojistik Regresyon):** İkili sınıflandırma (0/1) için yaygın olarak kullanılan güçlü bir doğrusal model.
5. **Model Değerlendirme:**
   * Modellerin performansı, daha önce hiç görmedikleri Test seti üzerinde ölçüldü.
   * **Temel Metrikler:**
     * **Doğruluk (Accuracy):** Toplamda ne kadar doğru (Spam'ı spam, Spam Değil'i spam değil olarak) tahmin yapıldı?
     * **Kesinlik (Precision -  *Spam Sınıfı İçin* ):** Modelin "Bu spamdır" dediği e-postaların gerçekte yüzde kaçı spam? (Bu metrik, önemli bir e-postayı yanlışlıkla spama atmamayı (false positive) önlemek için kritiktir).

## 💻 Kullanılan Kütüphaneler

* `pandas`: Veri yükleme ve hazırlama.
* `scikit-learn` (sklearn):
  * `model_selection.train_test_split`: Veriyi bölmek için.
  * `feature_extraction.text.TfidfVectorizer`: TF-IDF dönüşümü için.
  * `naive_bayes.MultinomialNB`: Naive Bayes modelini uygulamak için.
  * `linear_model.LogisticRegression`: Lojistik Regresyon modelini uygulamak için.
  * `metrics`: `accuracy_score`, `precision_score` ve `classification_report` ile performansı ölçmek için.

## 📈 Sonuçlar ve Değerlendirme

Her iki model de bu veri seti üzerinde spam tespiti konusunda **çok yüksek başarı** elde etmiştir.

| **Model**              | **Doğruluk (Accuracy)** | **Kesinlik (Precision - Spam Sınıfı)** |
| ---------------------------- | ------------------------------ | ----------------------------------------------- |
| **Naive Bayes**        | ~%98.3                         | ~%98.8                                          |
| **Lojistik Regresyon** | ~%98.4                         | <br />~%98.5                               |
