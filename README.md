# Su İçilebilirliği Tahmini (Water Potability Prediction)


Su örneklerinin içilebilir olup olmadığını Decision Tree ve Random Forest ile sınıflandıran makine öğrenmesi projesi.

Bu proje, Turkcell Geleceği Yazanlar'daki
[Uygulama Tabanlı Makine Öğrenimi](https://gelecegiyazanlar.turkcell.com.tr/egitimler/uygulama-tabanli-makine-ogrenimi)
eğitiminin "Dünya Su Kalitesi Tahmini" projesine dayanmaktadır. Eğitmen: **Kaan Can Yılmaz**.
Eğitimdeki kod referans alınmış, bazı kısımları düzeltilmiştir (aşağıda açıklanmıştır).

## Veri Seti

[Water Potability - Kaggle](https://www.kaggle.com/datasets/adityakadiwal/water-potability)

3276 örnek ve 9 özellik var. 1998 örnek içilemez, 1278 örnek içilebilir.
ph, Sulfate ve Trihalomethanes sütunlarında eksik değerler bulunuyor.

## Sonuçlar

Test seti (%30, 983 örnek):

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Decision Tree | 0.639 | 0.720 | 0.049 | 0.092 |
| Random Forest | 0.686 | 0.640 | 0.355 | 0.457 |
| Random Forest (ayarlanmış) | 0.670 | 0.603 | 0.336 | 0.432 |

- Her örneğe "içilemez" demek 0.628 accuracy veriyor, yani modellerin katkısı sınırlı.
- Decision Tree en yüksek precision değerine sahip ama içilebilir örneklerin yalnızca %5'ini buluyor.
- Hiperparametre ayarı test sonucunu iyileştirmedi.
- Özelliklerin içilebilirlikle korelasyonu çok zayıf, bu da problemi zorlaştırıyor.

![Random Forest confusion matrix](images/confusion_matrix_RF.png)
![Feature distributions](images/distributions.png)

## Eğitimdeki Kodda Yapılan Değişiklikler

- Eksik değerler train-test split'ten sonra, train setinin ortalamasıyla dolduruldu
- Min-max normalizasyon her özellik için ayrı uygulandı
- Hiperparametre araması yalnızca train setiyle yapıldı, en iyi model test setinde denendi
- Precision'ın yanına accuracy, recall ve F1 eklendi
- `random_state` eklendi, yeni scikit-learn sürümlerinde desteklenmeyen `max_features="auto"` çıkarıldı

## Kullanım

`water_potability.csv` dosyasını Kaggle'dan indirip proje klasörüne koyun.

```bash
pip install -r requirements.txt
python water_potability.py
```

---

## English

Classifying water samples as potable or not potable with Decision Tree and Random Forest.

This project is based on the "Dünya Su Kalitesi Tahmini" project from the
[Uygulama Tabanlı Makine Öğrenimi](https://gelecegiyazanlar.turkcell.com.tr/egitimler/uygulama-tabanli-makine-ogrenimi)
course on Turkcell Geleceği Yazanlar, taught by **Kaan Can Yılmaz**.
The course code was used as a reference and some parts were corrected (see below).

### Dataset

[Water Potability - Kaggle](https://www.kaggle.com/datasets/adityakadiwal/water-potability)

3276 samples, 9 features. 1998 samples are not potable, 1278 are potable.
There are missing values in ph, Sulfate and Trihalomethanes.

### Results

Test set (30%, 983 samples):

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Decision Tree | 0.639 | 0.720 | 0.049 | 0.092 |
| Random Forest | 0.686 | 0.640 | 0.355 | 0.457 |
| Random Forest (tuned) | 0.670 | 0.603 | 0.336 | 0.432 |

- Always predicting "not potable" would give 0.628 accuracy, so the improvement is limited.
- Decision Tree has the highest precision but finds only 5% of the potable samples.
- Tuning did not improve the test result.
- The features have very weak correlation with potability, which makes the problem hard.

### Changes to the course code

- Missing values are filled after the train-test split, using the training set mean
- Min-max normalization is applied to each feature separately
- Hyperparameter tuning uses only the training set, and the best model is checked on the test set
- Accuracy, recall and F1 were added next to precision
- `random_state` was added, and `max_features="auto"` was removed because new scikit-learn versions do not support it

### Usage

Download `water_potability.csv` from Kaggle and put it in the project folder.

```bash
pip install -r requirements.txt
python water_potability.py
```
