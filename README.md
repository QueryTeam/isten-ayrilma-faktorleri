# İşten Ayrılma Faktörleri Analizi ve İK Raporlama Sistemi

Çalışanların işten ayrılma (attrition) olasılığını makine öğrenmesi modelleriyle tahmin eden, sonuçları görselleştiren ve **Google Gemini API** kullanarak İK yöneticilerine yönelik anlaşılır, aksiyon odaklı raporlar üreten uçtan uca bir veri bilimi ve raporlama projesidir.

## Özellikler

- **Veri Ön İşleme & Keşifsel Analiz:** Eksik/tekrarlı veri kontrolü, gereksiz sütunların temizlenmesi, kategorik değişken dönüşümü (`LabelEncoder`) ve ölçekleme (`StandardScaler`).
- **İkili Modelleme & Karşılaştırma:**
  - **Lojistik Regresyon:** Katsayı analiziyle ayrılmayı artıran ve şirkette kalmayı sağlayan faktörleri şeffaf şekilde ortaya koyar.
  - **Random Forest (`class_weight="balanced"`):** Doğrusal olmayan ilişkileri yakalar ve dengesiz veri setinde ayrılan çalışanları tespit etme gücünü artırır.
- **Görselleştirme:** Lojistik Regresyon katsayı grafikleri, yan yana karmaşıklık matrisi (Confusion Matrix), Random Forest özellik önem sırası (Feature Importance) ve model performans karşılaştırma grafiği.
- **Otomatik İK Raporu (Gemini):** Teknik çıktıları teknik geçmişi olmayan İK yöneticilerinin anlayabileceği profesyonel Türkçe rapora dönüştürür ve `ik_raporu.txt` olarak kaydeder.
- **E-posta Bildirimi:** Üretilen raporları SMTP üzerinden belirtilen alıcılara otomatik gönderir.
- **Etkileşimli Web Arayüzü (Gradio):** Seçilen örnek çalışan için her iki modelin risk tahminini, ortalama risk skorunu ve anlık Gemini raporunu tek ekranda sunar.

## Kullanılan Teknolojiler

- **Python**
- **Veri & Makine Öğrenmesi:** `pandas`, `numpy`, `scikit-learn`
- **Görselleştirme:** `matplotlib`, `seaborn`
- **Yapay Zeka & Arayüz:** `google-generativeai`, `gradio`
- **Otomasyon:** `smtplib`, `email`
