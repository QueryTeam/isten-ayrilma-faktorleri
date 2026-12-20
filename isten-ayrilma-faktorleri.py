import os
import time
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import google.generativeai as genai

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay, classification_report


"""VERININ ANLASILMASI"""


# Ciktilarin Terminaldeki Gorsel Ayarlarini Duzenleme
pd.set_option("display.max_columns", 35)
pd.set_option("display.max_rows", 50)
pd.set_option("display.width", 150)


# Veri Setinin import edilmesi
df = pd.read_csv(r"C:\\Users\\Msi-nb\\Desktop\\WA_Fn-UseC_-HR-Employee-Attrition.csv")


# Verinin Anlasilmasi Icin Fonksiyonun Olusturulmasi
def check_df(dataframe, NOC=3, Depnted_Value=None):
    if Depnted_Value is None:
        Depnted_Value = dataframe["Attrition"]

    print("----SHAPE----")
    print(dataframe.shape)

    print("----TYPES----")
    print(dataframe.dtypes)

    print("----HEAD----")
    print(dataframe.head(NOC))

    print("----TAIL----")
    print(dataframe.tail(NOC))

    print("----UNIQ----")
    print(dataframe.nunique())

    print("----DUP----")
    print(dataframe.duplicated().sum())

    print("----NA----")
    print(dataframe.isnull().sum())

    print("----QUANTILES----")
    print(dataframe.describe().T)

    print("-----BALANCE-----")
    print(Depnted_Value.value_counts())


check_df(df)


"""VERI ONISLEME"""


# Unique degeri 1 olan (bilgi tasimayan) sutunlar ve kimlik sutununun atilmasi
df.drop(
    ["EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"],
    axis=1,
    inplace=True,
)
df1 = df.copy()


# Object degerlerin sayisal degerlere donusturulmesi (her sutun icin ayri encoder)
for col in df.select_dtypes(include=["object", "str"]).columns:
    df1[col] = LabelEncoder().fit_transform(df1[col])


# Bagimsiz ve bagimli degiskenler olarak veriyi ayirma
x = df1.drop("Attrition", axis=1)
y = df1["Attrition"]


# Verinin test ve training olarak ayrilmasi (sinif dengesini korumak icin stratify)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.30, random_state=100, stratify=y
)


# Veri setinin standardize edilmesi
scaler = StandardScaler()
sca_x_train = scaler.fit_transform(x_train)
sca_x_test = scaler.transform(x_test)


"""MODELLEME(MODELIN KURULMASI)"""


# Ikili lojistik regresyonun kurulmasi
lg_model = LogisticRegression(C=0.02, max_iter=25000)
lg_model.fit(sca_x_train, y_train)


"""MODELIN DEGERLENDIRILMESI"""


# Modelin egitim ve test verisi uzerindeki skoru
print("Train accuracy:", lg_model.score(sca_x_train, y_train))
print("Test accuracy:", lg_model.score(sca_x_test, y_test))


# Confusion matrix olusturulmasi
tahmin = lg_model.predict(sca_x_test)
cm = confusion_matrix(y_test, tahmin)
print(cm)


# Confusion matrix gorsellestirilmesi
disp = ConfusionMatrixDisplay(display_labels=lg_model.classes_, confusion_matrix=cm)
disp.plot()
plt.tight_layout()
plt.show()


# Recall - Accuracy - Precision degerlerinin gorulmesi
print(classification_report(y_test, tahmin))


# Coef degerlerini olusturma
coef = pd.Series(index=x.columns, data=lg_model.coef_[0])


# Coef siralama
coef_sorted = coef.sort_values()
print(coef_sorted)


# Coef negatif / pozitif olarak ikiye bolme
pozitif_coef = coef_sorted[coef_sorted >= 0.10] * 100
negatif_coef = coef_sorted[coef_sorted <= -0.15] * 100


print(negatif_coef)
print(pozitif_coef.sort_values(ascending=False))


# Coef grafik olarak gorsellestirme
plt.figure(figsize=(12, 5))
sns.barplot(
    x=pozitif_coef.index,
    y=pozitif_coef.values,
    hue=pozitif_coef.index,
    palette="bright",
    legend=False,
)
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()


plt.figure(figsize=(12, 5))
sns.barplot(
    x=negatif_coef.index,
    y=negatif_coef.values,
    hue=negatif_coef.index,
    palette="bright",
    legend=False,
)
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()


"""MODELIN KULLANILMASI"""


# Veri seti uzerinden gercek veri ornegi secimi
print(df1.tail(2))
print(df1.head(2))


# Ornek verileri olusturma (sutun isimleri scaler uyarisini onler)
feature_cols = x.columns

t1 = pd.DataFrame(
    [
        [
            38.94,
            2,
            467.5433,
            2,
            22.28,
            3.8,
            3,
            2.5,
            1,
            40.93,
            2.0,
            3.0,
            6,
            1.0,
            0,
            10813.0,
            15511.0,
            4.1,
            1,
            12.5,
            3.0,
            2.38,
            0.32,
            17.45,
            2.9,
            1.44,
            3.84,
            1.7,
            4.17,
            5.5,
        ]
    ],
    columns=feature_cols,
)

t2 = pd.DataFrame(
    [
        [
            25.0,
            2,
            1102.0,
            2,
            5.0,
            2.0,
            1,
            1.0,
            0,
            94.0,
            2.0,
            2.0,
            6,
            3.0,
            2,
            4993.0,
            19479.0,
            8.0,
            1,
            11.0,
            2.0,
            1.0,
            0.0,
            8.0,
            0.0,
            1.0,
            1.0,
            1.0,
            0.0,
            2.0,
        ]
    ],
    columns=feature_cols,
)

t3 = pd.DataFrame(
    [
        [
            70.0,
            2,
            1102.0,
            2,
            1.0,
            4.0,
            1,
            1.0,
            0,
            61.0,
            4.0,
            3.0,
            6,
            4.0,
            2,
            9993.0,
            19479.0,
            8.0,
            0,
            11.0,
            4.0,
            3.0,
            2.0,
            11.0,
            1.0,
            3.0,
            10.0,
            4.0,
            0.0,
            7.0,
        ]
    ],
    columns=feature_cols,
)


# Verileri test etmek icin fonksiyon olusturma ve kullanma
def predict_sample(smp1, smp2, smp3):
    print("----SAMPLE 1----")
    smp1_sca = scaler.transform(smp1)
    pre1 = lg_model.predict(smp1_sca)
    pre1_pro = lg_model.predict_proba(smp1_sca) * 100
    print(pre1, "------", pre1_pro)

    print("----SAMPLE 2----")
    smp2_sca = scaler.transform(smp2)
    pre2 = lg_model.predict(smp2_sca)
    pre2_pro = lg_model.predict_proba(smp2_sca) * 100
    print(pre2, "------", pre2_pro)

    print("----SAMPLE 3----")
    smp3_sca = scaler.transform(smp3)
    pre3 = lg_model.predict(smp3_sca)
    pre3_pro = lg_model.predict_proba(smp3_sca) * 100
    print(pre3, "------", pre3_pro)


predict_sample(t1, t2, t3)




"""IK YONETICISI ICIN OTOMATIK RAPOR (GEMINI)"""

def load_local_env(path=".env"):
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    if not os.path.exists(env_path):
        return
    with open(env_path, encoding="utf-8") as env_file:
        for line in env_file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_local_env()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

train_acc = lg_model.score(sca_x_train, y_train)
test_acc = lg_model.score(sca_x_test, y_test)

top_pozitif_etkenler = pozitif_coef.sort_values(ascending=False).head(3).to_dict()
top_negatif_etkenler = negatif_coef.sort_values().head(3).to_dict()

smp1_sca = scaler.transform(t1)
pre1_pro = lg_model.predict_proba(smp1_sca)[0][1] * 100

rapor_promptu = f"""
Sen kıdemli bir İnsan Kaynakları Veri Analistisin. Amacın, makine öğrenmesi modelimizin ürettiği teknik çıktıları, teknik geçmişi olmayan İK yöneticilerinin anlayabileceği, aksiyon alınabilir bir rapora dönüştürmektir.

Lütfen aşağıdaki verileri kullanarak profesyonel, anlaşılır ve içgörü odaklı kısa bir rapor yaz. (Teknik terimlerden kaçın).

Veriler:
- Modelin Başarı Oranı (Doğruluk): %{test_acc * 100:.1f}
- Çalışanların İşten Ayrılmasını En Çok Tetikleyen 3 Faktör ve Etki Ağırlıkları: {top_pozitif_etkenler}
- Çalışanların Şirkette Kalmasını Sağlayan (Ayrılmayı Engelleyen) En Önemli 3 Faktör: {top_negatif_etkenler}
- İncelenen Örnek Çalışan 1'in İşten Ayrılma Riski: %{pre1_pro:.1f}

Raporun Yapısı Şöyle Olmalı:
1. Modelin Güvenilirliği (Kısa bir özet)
2. Risk Faktörleri ve Güçlü Yönlerimiz (Katsayıların İK diline çevrilmesi)
3. Örnek Çalışan Değerlendirmesi (Çalışan 1 için risk analizi ve ne yapılması gerektiğine dair öneri)
"""

if not GEMINI_API_KEY:
    print("Gemini raporu icin GEMINI_API_KEY bulunamadi.")
else:
    genai.configure(api_key=GEMINI_API_KEY)
    last_error = None
    response = None
    for model_name in ("gemini-2.0-flash", "gemini-2.5-flash", "gemini-flash-latest", "gemini-1.5-flash"):
        try:
            rapor_model = genai.GenerativeModel(model_name)
            response = rapor_model.generate_content(rapor_promptu)
            break
        except Exception as exc:
            last_error = exc
            response = None
    if response is None:
        print("Gemini raporu olusturulamadi:", last_error)
    else:
        print("==== IK YONETICISI ICIN OTOMATIK RAPOR ====\n")
        print(response.text)