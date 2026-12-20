# 🩺 Kalp Hastalığı Sınıflandırmasında Makine Öğrenmesi Modellerinin Karşılaştırılması

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline%20%26%20CV-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![UCI ML Repo](https://img.shields.io/badge/Dataset-UCI%2045%20%26%20145-2E8B57)](https://archive.ics.uci.edu/)
[![Status](https://img.shields.io/badge/Phase-2%20Completed-success)]()

**Konya Teknik Üniversitesi (KTÜN)** — *Uygulamalı Yapay Zeka* dersi dönem projesi  
**Hazırlayan:** Edanur Lazoğlu (`241230002`)

Bu çalışmada **UCI Heart Disease (Cleveland, ID 45)** ve **Statlog Heart (ID 145)** veri setleri üzerinde ikili kalp hastalığı sınıflandırması yapılmakta; veri sızıntısı önlenmiş `Pipeline` mimarisiyle **5 farklı makine öğrenmesi modeli** karşılaştırılmaktadır.

---

## ✨ Öne Çıkan Özellikler

- 🔒 **Sızıntısız Ön İşleme Hattı:** `ColumnTransformer` içinde sayısal (`SimpleImputer(median)` + `StandardScaler`) ve kategorik (`SimpleImputer(most_frequent)` + `OneHotEncoder`) dönüşümler.
- 🔁 **Sabit & Tutarlı Bölme:** Faz 1 ile aynı `random_state=42` tabakalı ayrım (%70 eğitim, %15 doğrulama, %15 test; CV için %85 `dev` kümesi).
- 🎯 **Hiperparametre Optimizasyonu:** 5 katlı `StratifiedKFold` ve `GridSearchCV` (`refit="f1"`).
- 🏥 **Klinik Maliyet Analizi:** `StatlogHeart` için asimetrik hata maliyeti (`5 * FN + 1 * FP`).
- 🔍 **Veri Örtüşmesi & Hata İncelemesi:** İki veri seti arasındaki satır çakışması kontrolü ve yanlış sınıflandırılan örneklerin analizi.
- 📊 **Otomatik Raporlama:** CV/test CSV tabloları, `ozet.json`, `arama_uzaylari.json` ve görsel analiz çıktıları.

---

## 🤖 Karşılaştırılan Modeller

| Model | Temel Yaklaşım / Kayıp | Hiperparametre Arama Alanı |
| :--- | :--- | :--- |
| **Logistic Regression** | Log-loss + L2 düzenlileştirme | `C` |
| **KNN** | Uzaklık tabanlı komşuluk oylaması | `n_neighbors`, `weights` |
| **SVC (RBF)** | Hinge kaybı + RBF çekirdek | `C`, `gamma` |
| **Random Forest** | Gini bölünmesi + bagging | `n_estimators`, `max_depth`, `min_samples_leaf` |
| **MLP** | Log-loss + Adam + `early_stopping` | `hidden_layer_sizes`, `alpha`, `learning_rate_init` |

---

## 📁 Proje Yapısı

```text
├── uyg_yz_faz_1.ipynb          # 📊 Faz 1: Keşifsel veri analizi (EDA) ve ilk incelemeler
├── uyg_yz_faz_2.ipynb          # ⚙️ Faz 2: Pipeline, 5-kat CV, GridSearchCV, grafik ve hata analizi
└── ciktilar/                   # 📈 CSV/JSON özetleri ve PNG grafikleri (.gitignore ayarına göre)
    ├── cakisma_ozet.csv
    ├── cv_sonuclari_hepsi.csv
    ├── test_sonuclari_hepsi.csv
    ├── model_mantigi.csv
    ├── arama_uzaylari.json
    └── ozet.json
  ```
  ##🛠️ Kurulum
pip install numpy pandas matplotlib seaborn scikit-learn ucimlrepo


##🚀 Çalıştırma
Veriler ucimlrepo aracılığıyla UCI deposundan çekilir; bu nedenle ilk çalıştırmada internet bağlantısı gereklidir. Tüm adımlarda SEED = 42 sabittir.

Jupyter / VS Code Notebook: uyg_yz_faz_2.ipynb hücrelerini sırayla çalıştırın.

Değerlendirme sırasında test kümesine (%15) yalnızca predict (sınıf tahmini) ve predict_proba (ROC-AUC hesabı) uygulanır.


##🧪 Yöntem Özeti
1. **Veri Hazırlama:** İki veri seti yüklenir, kontrol_cakisma ile örtüşme oranı ciktilar/cakisma_ozet.csv dosyasına kaydedilir.

2. **Model Seçimi:** Her model için dev kümesinde 5 katlı StratifiedKFold ile accuracy, precision, recall, f1 ve roc_auc metrikleri ölçülür; refit="f1" ile en iyi yapılandırma seçilir.

3. **Test & Görselleştirme**: Karışıklık matrisleri, ROC eğrileri, metrik çubuk grafikleri, MLP eğitim/doğrulama eğrileri, RF özellik önemleri, LR katsayıları ve hatalı örnek tabloları üretilir.

##📚 Veri Setleri
- Heart Disease (Cleveland, ID 45): https://doi.org/10.24432/C52P4X

- Statlog (Heart) (ID 145): https://doi.org/10.24432/C57303
