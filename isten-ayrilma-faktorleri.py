import os
import time
import smtplib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import google.generativeai as genai
import gradio as gr

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from email.message import EmailMessage

from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

"""VERININ ANLASILMASI"""


# Ciktilarin Terminaldeki Gorsel Ayarlarini Duzenleme
pd.set_option("display.max_columns", 35)
pd.set_option("display.max_rows", 50)
pd.set_option("display.width", 150)


# Veri Setinin import edilmesi
df = pd.read_csv(
    r"C:\\Users\\Msi-nb\\Desktop\\WA_Fn-UseC_-HR-Employee-Attrition.csv"
)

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
for col in df.select_dtypes(include=["object", "string"]).columns:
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


"""LOJISTIK REGRESYON MODELLEME(MODELIN KURULMASI)"""


# Ikili lojistik regresyonun kurulmasi
lg_model = LogisticRegression(C=0.02, max_iter=25000)
lg_model.fit(sca_x_train, y_train)


"""LOJISTIK REGRESYON MODELININ DEGERLENDIRILMESI"""


# Modelin egitim ve test verisi uzerindeki skoru
print("Train accuracy:", lg_model.score(sca_x_train, y_train))
print("Test accuracy:", lg_model.score(sca_x_test, y_test))


# Confusion matrix olusturulmasi
tahmin = lg_model.predict(sca_x_test)
cm = confusion_matrix(y_test, tahmin)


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
plt.title("Lojistik Regresyon - Ayrilma Riskini Artiran Faktorler")
plt.xlabel("Faktorler")
plt.ylabel("Etki Agirligi (x100)")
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
plt.title("Lojistik Regresyon - Sirkette Kalmayi Saglayan Faktorler")
plt.xlabel("Faktorler")
plt.ylabel("Etki Agirligi (x100)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()


"""IKINCI MODELIN KURULMASI: RANDOM FOREST"""

# Agac tabanli modeller olcekleme (scaler) gerektirmez, dogrudan x_train / x_test kullanilir
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    class_weight="balanced",
    random_state=100,
)
rf_model.fit(x_train, y_train)

rf_tahmin = rf_model.predict(x_test)
rf_cm = confusion_matrix(y_test, rf_tahmin)

print("\n--- RANDOM FOREST CLASSIFICATION REPORT ---")
print(classification_report(y_test, rf_tahmin))


"""MODEL KARSILASTIRMA TABLOSU"""

karsilastirma_df = pd.DataFrame([
    {
        "Model": "Logistic Regression",
        "Train Accuracy": lg_model.score(sca_x_train, y_train),
        "Test Accuracy": accuracy_score(y_test, tahmin),
        "Recall (Ayrilan - 1)": recall_score(y_test, tahmin, pos_label=1),
        "Precision (Ayrilan - 1)": precision_score(y_test, tahmin, pos_label=1),
        "F1-Score (Ayrilan - 1)": f1_score(y_test, tahmin, pos_label=1),
    },
    {
        "Model": "Random Forest (Balanced)",
        "Train Accuracy": rf_model.score(x_train, y_train),
        "Test Accuracy": accuracy_score(y_test, rf_tahmin),
        "Recall (Ayrilan - 1)": recall_score(y_test, rf_tahmin, pos_label=1),
        "Precision (Ayrilan - 1)": precision_score(y_test, rf_tahmin, pos_label=1),
        "F1-Score (Ayrilan - 1)": f1_score(y_test, rf_tahmin, pos_label=1),
    },
])

print("\n---- MODEL KARSILASTIRMA TABLOSU ----")
print(karsilastirma_df.round(4).to_string(index=False))


"""1. YAN YANA CONFUSION MATRIX GORSELLESTIRMESI"""

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Kalan (0)", "Ayrilan (1)"],
).plot(ax=axes[0], colorbar=False, cmap="Blues")
axes[0].set_title("Logistic Regression - Confusion Matrix")

ConfusionMatrixDisplay(
    confusion_matrix=rf_cm,
    display_labels=["Kalan (0)", "Ayrilan (1)"],
).plot(ax=axes[1], colorbar=False, cmap="Greens")
axes[1].set_title("Random Forest (Balanced) - Confusion Matrix")

plt.tight_layout()
plt.show()


"""2. RANDOM FOREST EN ONEMLI 10 FAKTOR (FEATURE IMPORTANCE)"""

rf_onem = (
    pd.Series(rf_model.feature_importances_, index=x.columns)
    .sort_values(ascending=False)
    .head(10)
    * 100
)

plt.figure(figsize=(10, 6))
sns.barplot(
    x=rf_onem.values,
    y=rf_onem.index,
    hue=rf_onem.index,
    palette="viridis",
    legend=False,
)
plt.title("Random Forest - Isten Ayrilmayi En Cok Etkileyen 10 Faktor (%)")
plt.xlabel("Onem Derecesi (%)")
plt.ylabel("Faktor")
plt.tight_layout()
plt.show()


"""3. MODEL KARSILASTIRMA GRAFIGI (TEST ACCURACY, RECALL, F1-SCORE)"""

grafik_df = karsilastirma_df.melt(
    id_vars="Model",
    value_vars=["Test Accuracy", "Recall (Ayrilan - 1)", "F1-Score (Ayrilan - 1)"],
    var_name="Metrik",
    value_name="Skor",
)

plt.figure(figsize=(10, 5))
ax = sns.barplot(data=grafik_df, x="Metrik", y="Skor", hue="Model", palette="Set2")
plt.title("Model Performans Karsilastirmasi")
plt.ylim(0, 1.05)
plt.ylabel("Skor (0 - 1)")
plt.xlabel("")

# Cubuklarin uzerine yuzdelik degerleri yazdirma
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", padding=3)

plt.tight_layout()
plt.show()

"""ORNEK VERI SECILMESI"""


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


def send_report_email(subject, body, recipients):
    host = os.getenv("SMTP_HOST", "smtp.gmail.com")
    port = int(os.getenv("SMTP_PORT", "587"))
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASSWORD", "").strip()
    if not user or not password or not recipients:
        print("Mail gonderilmedi. .env icine SMTP_USER, SMTP_PASSWORD ve MAIL_TO yaz.")
        return

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = user
    message["To"] = ", ".join(recipients)
    message.set_content(body)

    with smtplib.SMTP(host, port, timeout=30) as server:
        server.starttls()
        server.login(user, password)
        server.send_message(message)
    print("Rapor gonderildi:", ", ".join(recipients))


load_local_env()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

# Sirayla denenecek Gemini modelleri
MODELLER = ("gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-flash-latest")


def gemini_uret(prompt):
    genai.configure(api_key=GEMINI_API_KEY)
    hatalar = []
    for model_name in MODELLER:
        try:
            return genai.GenerativeModel(model_name).generate_content(prompt).text
        except Exception as exc:
            hatalar.append(f"{model_name}: {exc}")
    raise RuntimeError("\n".join(hatalar))


train_acc = lg_model.score(sca_x_train, y_train)
test_acc = lg_model.score(sca_x_test, y_test)
sinif_raporu = classification_report(y_test, tahmin)

top_pozitif_etkenler = pozitif_coef.sort_values(ascending=False).head(3).round(1).to_dict()
top_negatif_etkenler = negatif_coef.sort_values().head(3).round(1).to_dict()


def ayrilma_riski(ornek):
    olasilik = lg_model.predict_proba(scaler.transform(ornek))[0][1] * 100
    return olasilik


risk_1 = ayrilma_riski(t1)
risk_2 = ayrilma_riski(t2)
risk_3 = ayrilma_riski(t3)

rapor_promptu = f"""
Sen kıdemli bir İnsan Kaynakları Veri Analistisin. Amacın, makine öğrenmesi modelimizin ürettiği teknik çıktıları, teknik geçmişi olmayan İK yöneticilerinin anlayabileceği, aksiyon alınabilir bir rapora dönüştürmektir.

Lütfen aşağıdaki verileri kullanarak profesyonel, anlaşılır ve içgörü odaklı kısa bir rapor yaz. Teknik terim kullanma. Accuracy yüksek olsa bile ayrılan çalışanı yakalama oranını da dürüstçe anlat.

Veriler:
- Eğitim doğruluğu: %{train_acc * 100:.1f}
- Test doğruluğu: %{test_acc * 100:.1f}
- Karışıklık matrisi (satır gerçek, sütun tahmin; 0=kalan, 1=ayrılan): {cm.tolist()}
- Sınıf raporu:
{sinif_raporu}
- İşten ayrılmayı en çok tetikleyen 3 faktör ve etki ağırlıkları: {top_pozitif_etkenler}
- Şirkette kalmayı sağlayan en önemli 3 faktör: {top_negatif_etkenler}
- Örnek çalışan 1 ayrılma riski: %{risk_1:.1f}
- Örnek çalışan 2 ayrılma riski: %{risk_2:.1f}
- Örnek çalışan 3 ayrılma riski: %{risk_3:.1f}

Raporun yapısı:
1. Modelin güvenilirliği
2. Risk faktörleri ve şirkette kalmayı sağlayan yönler
3. Üç örnek çalışan için kısa risk yorumu ve İK'nın ne yapması gerektiği
"""
rapor_metni = None
if not GEMINI_API_KEY:
    print("Gemini raporu icin GEMINI_API_KEY bulunamadi.")
else:
    try:
        rapor_metni = gemini_uret(rapor_promptu)
    except Exception as exc:
        print("Gemini raporu olusturulamadi:\n", exc)


("------KULLANICI ARAYUZU OLUSTURULMASI------")
   

ornekler = {
    "Örnek Çalışan 1": t1,
    "Örnek Çalışan 2": t2,
    "Örnek Çalışan 3": t3,
}

# Karsilastirma tablosundaki skorlari rapora tasimak icin hazir degerler
lr_test_acc = accuracy_score(y_test, tahmin) * 100
lr_recall = recall_score(y_test, tahmin, pos_label=1) * 100
lr_f1 = f1_score(y_test, tahmin, pos_label=1) * 100

rf_test_acc = accuracy_score(y_test, rf_tahmin) * 100
rf_recall = recall_score(y_test, rf_tahmin, pos_label=1) * 100
rf_f1 = f1_score(y_test, rf_tahmin, pos_label=1) * 100

rf_top_etkenler = (
    pd.Series(rf_model.feature_importances_, index=x.columns)
    .sort_values(ascending=False)
    .head(5)
    .mul(100)
    .round(1)
    .to_dict()
)


def risk_etiketi(skor):
    if skor >= 50:
        return "Yüksek Risk"
    if skor >= 25:
        return "Orta Risk"
    return "Düşük Risk"


def iki_model_hesapla(secilen_calisan):
    ornek_df = ornekler[secilen_calisan]
    lr_risk = float(lg_model.predict_proba(scaler.transform(ornek_df))[0][1] * 100)
    rf_risk = float(rf_model.predict_proba(ornek_df)[0][1] * 100)
    ort_risk = (lr_risk + rf_risk) / 2.0

    return (
        f"%{lr_risk:.1f} ({risk_etiketi(lr_risk)})",
        f"%{rf_risk:.1f} ({risk_etiketi(rf_risk)})",
        f"%{ort_risk:.1f} ({risk_etiketi(ort_risk)})",
    )


def ortak_rapor_olustur(secilen_calisan):
    if not GEMINI_API_KEY:
        return "GEMINI_API_KEY bulunamadı (.env dosyasını kontrol edin)."

    ornek_df = ornekler[secilen_calisan]
    lr_risk = float(lg_model.predict_proba(scaler.transform(ornek_df))[0][1] * 100)
    rf_risk = float(rf_model.predict_proba(ornek_df)[0][1] * 100)
    ort_risk = (lr_risk + rf_risk) / 2.0

    prompt = f"""
Sen kıdemli bir İnsan Kaynakları Veri Analistisin. Aşağıdaki verileri kullanarak İK yöneticisi için net, sade ve aksiyon odaklı bir "Ortak İşten Ayrılma Risk Raporu" yaz.
Teknik terimlere (recall, precision, f1-score, overfitting vb.) boğma; gerektiğinde günlük dile çevir.

Raporun içinde MUTLAKA şu bölümler olsun:
1. Kullanılan Modeller ve Seçim Sebepleri:
   - Lojistik Regresyon (doğrusal etki analizi, olasılık üretme, katsayılarla hangi faktörün riski artırıp azalttığını gösterme).
   - Random Forest (class_weight='balanced' ile ağaç topluluğu, faktörlerin birlikte oluşturduğu karmaşık/doğrusal olmayan riskleri yakalama ve dengesiz veride ayrılanları kaçırmamaya çalışma).
   - Neden ikisini birlikte kullandığımız (tek modele bağlı kalmama, şeffaflık + yakalama gücü).
2. Ayrı Model Sonuçları ve Ortalama Risk:
   - Seçilen çalışan: {secilen_calisan}
   - Lojistik Regresyon riski: %{lr_risk:.1f} (Test doğruluğu: %{lr_test_acc:.1f}, Yakalama/Recall: %{lr_recall:.1f}, F1: {lr_f1/100:.2f})
   - Random Forest riski: %{rf_risk:.1f} (Test doğruluğu: %{rf_test_acc:.1f}, Yakalama/Recall: %{rf_recall:.1f}, F1: {rf_f1/100:.2f})
   - İki modelin ortalama riski: %{ort_risk:.1f} ({risk_etiketi(ort_risk)})
   - Modellerin hemfikir olup olmadığı / farkın ne anlama geldiği.
3. Öne Çıkan Faktörler ve İK Aksiyonları:
   - Lojistik Regresyon elde tutma/risk katsayıları: {negatif_coef.round(1).to_dict()} / {pozitif_coef.round(1).to_dict()}
   - Random Forest en önemli 5 faktör (%): {rf_top_etkenler}
   - İK'nın atması gereken 2-3 somut adım.
"""

    genai.configure(api_key=GEMINI_API_KEY)
    uygun_modeller = [
        m.name
        for m in genai.list_models()
        if "generateContent" in m.supported_generation_methods
    ]
    tercihler = (
        "models/gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "models/gemini-flash-latest",
    )
    secilen_model = next(
        (m for m in tercihler if m in uygun_modeller),
        uygun_modeller[0] if uygun_modeller else "gemini-2.5-flash",
    )

    try:
        model = genai.GenerativeModel(secilen_model)
        rapor = model.generate_content(prompt).text
        rapor_yolu = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ik_raporu.txt")
        with open(rapor_yolu, "w", encoding="utf-8") as f:
            f.write(rapor)
        return rapor
    except Exception as exc:
        return f"Rapor oluşturulamadı: {exc}"


def demo_mail_gonder(alici_adres, rapor_icerigi):
    if not rapor_icerigi or rapor_icerigi.startswith(("GEMINI_API_KEY", "Rapor oluşturulamadı")):
        return "Önce geçerli bir rapor oluşturun."

    alicilar = [a.strip() for a in (alici_adres or "").split(",") if a.strip()]
    if not alicilar:
        return "Lütfen en az bir alıcı e-posta adresi girin."

    try:
        send_report_email("IK Isten Ayrilma Risk Raporu (Ortak Model)", rapor_icerigi, alicilar)
        return f"Rapor gönderildi: {', '.join(alicilar)}"
    except Exception as exc:
        return f"Mail gönderilemedi: {exc}"


with gr.Blocks(title="İK Ortak Ayrılma Riski Demo") as demo:
    gr.Markdown("## İK İşten Ayrılma Riski — Lojistik Regresyon + Random Forest Demo")

    with gr.Row():
        calisan_secim = gr.Dropdown(
            choices=list(ornekler.keys()),
            value="Örnek Çalışan 1",
            label="Çalışan Seç",
        )
        hesapla_btn = gr.Button("Ayrı ve Ortalama Riski Hesapla", variant="primary")
        rapor_btn = gr.Button("Ortak Gemini Raporu Oluştur")

    with gr.Row():
        lr_cikti = gr.Textbox(label="Lojistik Regresyon Riski", interactive=False)
        rf_cikti = gr.Textbox(label="Random Forest (Balanced) Riski", interactive=False)
        ort_cikti = gr.Textbox(label="İki Modelin Ortalaması", interactive=False)

    rapor_kutusu = gr.Textbox(
        label="Ortak İK Raporu (Model Seçimleri, Sebepleri ve Sonuçlar)",
        value=rapor_metni or "",
        lines=16,
    )

    with gr.Row():
        mail_alici = gr.Textbox(
            label="Alıcı Mail (virgülle ayırabilirsiniz)",
            value=os.getenv("MAIL_TO", ""),
        )
        mail_btn = gr.Button("Raporu Mail Gönder")

    mail_durum = gr.Textbox(label="Mail Durumu", interactive=False)

    hesapla_btn.click(
        fn=iki_model_hesapla,
        inputs=calisan_secim,
        outputs=[lr_cikti, rf_cikti, ort_cikti],
    )
    rapor_btn.click(
        fn=ortak_rapor_olustur,
        inputs=calisan_secim,
        outputs=rapor_kutusu,
    )
    mail_btn.click(
        fn=demo_mail_gonder,
        inputs=[mail_alici, rapor_kutusu],
        outputs=mail_durum,
    )

demo.launch(share=True)