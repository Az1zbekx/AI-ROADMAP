# Ma'lumotlarga Dastlabki Ishlov Berish (Data Preprocessing) - To'liq Qo'llanma

## 1. Kirish: Data Preprocessing nima va u nega muhim?

Mashinali o'rganish (Machine Learning - ML) loyihalarida eng ko'p vaqt va mehnat talab qiladigan jarayon bu modelni o'qitish emas, balki ma'lumotlarni tayyorlashdir. **Data Preprocessing** — bu xom, tartibsiz va turli xatolar bilan to'la bo'lgan real hayot ma'lumotlarini olib, ularni mashinali o'rganish algoritmlari tushunadigan, toza va optimal holatga keltirish san'ati.

Mashinali o'rganishda oltin bir qoida bor: **"Garbage in, Garbage out"** (Axlat kirsang, axlat chiqadi). Agar siz algoritmga iflos, tozalanmagan, chala ma'lumotlarni bersangiz, hatto dunyodagi eng kuchli sun'iy intellekt modeli ham noto'g'ri (mantiqsiz) xulosalar chiqaradi. Ma'lumotlarga dastlabki ishlov berish quyidagi asosiy bosqichlarni o'z ichiga oladi:
1. Ma'lumotlarni tozalash (Data Cleaning)
2. Anomaliyalar bilan ishlash (Handling Outliers)
3. Toifali ma'lumotlarni kodlash (Categorical Encoding)
4. Xususiyatlarni masshtablash va o'zgartirish (Feature Scaling and Transformation)
5. Xususiyatlar muhandisligi va tanlash (Feature Engineering & Selection)
6. Ma'lumotlar sizib chiqishini oldini olish (Preventing Data Leakage)
7. Quvurlar (Pipelines) orqali avtomatlashtirish

Ushbu qo'llanmada biz yuqoridagi barcha bosqichlarni ham nazariy (matematik asoslari), ham amaliy (Python, Pandas va Scikit-Learn kodlari) tomondan chuqur tahlil qilamiz.

---

## 2. Ma'lumotlarni Tozalash (Data Cleaning)

Real hayotdan olingan ma'lumotlar (masalan, internetdan qirqib olingan yoki foydalanuvchilar tomonidan to'ldirilgan so'rovnomalar) doim bo'sh kataklar, takrorlanishlar va xatolar bilan keladi. Ularni tozalash preprotsessingning birinchi qadamidir.

### 2.1. Yetishmayotgan Qiymatlar (Missing Values)

Deyarli hech qaysi ma'lumotlar to'plami 100% to'liq bo'lmaydi. Bo'sh kataklar odatda `NaN` (Not a Number) yoki `Null` ko'rinishida bo'ladi. Aksariyat ML algoritmlari (masalan, Linear Regression, SVM) bo'sh joyi bor jadvallarni umuman qabul qilmaydi va xato (Error) beradi.

Yetishmayotgan qiymatlarni aniqlash uchun Pandas kutubxonasidan foydalanamiz:

```python
import pandas as pd

# Ma'lumotlarni yuklash (misol uchun 'credit_scoring.csv')
df = pd.read_csv('data/credit_scoring.csv')

# Har bir ustundagi bo'sh qiymatlar foizini hisoblash
missing_percentages = df.isna().sum() / len(df)
print(missing_percentages)
```

**Ular bilan qanday kurashamiz?** Bizda asosan ikkita yo'l bor:

**A. O'chirib tashlash (Deletion / Dropping):**
Agar yetishmayotgan qiymatlar soni butun ma'lumotlar bazasining juda kichik qismini (masalan, 1-2%) tashkil qilsa, o'sha qatorlarni shunchaki o'chirib yuborish eng xavfsiz va oson yo'ldir.
```python
# Bo'sh qiymati bor qatorlarni o'chirish
df_cleaned = df.dropna()

# Agar butun boshli ustunning 90% bo'sh bo'lsa, ustunni o'chirish
df_dropped_col = df.drop("keraksiz_ustun", axis=1)
```

**B. O'rnini to'ldirish (Imputation):**
Kichik ma'lumotlar to'plamida qatorlarni o'chirish qimmatbaho axborotni yo'qotishga olib keladi. Shuning uchun bo'sh kataklarga statistik jihatdan mantiqiy sonlarni "taxmin qilib" yozamiz.

*   **Mean (O'rtacha qiymat):** Barcha raqamlarning o'rtachasi. Agar ma'lumotda anomaliyalar ko'p bo'lsa, bu xavfli usul.
*   **Median (Mediana):** Raqamlarni o'sish tartibida joylashtirgandagi qoq o'rtadagi raqam. Anomaliyalarga chidamli (Robust) bo'lgani uchun ko'proq tavsiya qilinadi.
*   **Mode (Moda):** Eng ko'p takrorlangan qiymat. Asosan toifali (matnli) ma'lumotlar uchun ishlatiladi.

**Pandas yordamida to'ldirish:**
```python
# Raqamli ustunlarni ajratib olish
df_numeric = df.select_dtypes('number').copy()

# 'days_employed' va 'total_income' ustunlarini mediana bilan to'ldirish
for col in ('days_employed', 'total_income'):
    med_val = df_numeric[col].median()
    df_numeric[col] = df_numeric[col].fillna(med_val)
```

**Scikit-Learn yordamida to'ldirish (`SimpleImputer`):**
Scikit-Learn kutubxonasining afzalligi shundaki, u qiymatlarni hisoblab xotirasida saqlab qoladi va ertaga yangi Test ma'lumotlari kelganda aynan o'sha saqlangan o'rtachani ishlatadi. Bu *Data Leakage* ning oldini oladi.

```python
from sklearn.impute import SimpleImputer

# Strategiyani 'median' qilib belgilash
imputer = SimpleImputer(strategy='median')

# Faqat Train ma'lumotlaridan medianani o'rganish va to'ldirish
df_imputed = pd.DataFrame(
    data=imputer.fit_transform(df_numeric), 
    columns=imputer.feature_names_in_
)
```

*Qo'shimcha usullar:* Sklearnda yana `KNNImputer` (eng yaqin qoshnilar asosida to'ldirish) va `IterativeImputer` (regressiya modeli orqali bashorat qilib to'ldirish) kabi murakkabroq vositalar ham mavjud.

### 2.2. Takrorlanishlar (Duplicates)

Agar bazada bir xil qatorlar bir necha marta ko'chirib yozilgan bo'lsa, model o'sha qatorlarga haddan tashqari ko'p e'tibor qaratib qo'yadi va "bias" (og'ish) yuzaga keladi. Buni tozalash juda oddiy:
```python
# Takrorlangan qatorlarni olib tashlash
df = df.drop_duplicates()
```

---

## 3. Anomaliyalar (Outliers) Bilan Ishlash

**Anomaliya (Outlier)** — bu qolgan ko'pchilik ma'lumotlardan keskin farq qiladigan, mantiqsiz darajada katta yoki kichik bo'lgan qiymat. 
*Hayotiy misol:* Tasavvur qiling, qahvaxonada o'tirgan 10 kishining o'rtacha oyligi $3,000. Qahvaxonaga Bill Geyts kirib keldi. Endi ularning o'rtacha daromadi birdaniga yuzlab million dollarga aylanib qoladi. Agar ML modeli buni o'rgansa, "Bu yerga faqat millionerlar kirarkan" degan noto'g'ri xulosaga keladi.

### Anomaliyalarni Qanday Topamiz?

**1. Vizualizatsiya (Boxplot):** Boxplot (Mo'ylovli quti) yordamida ekstremal nuqtalarni ko'z bilan ko'rish oson.
```python
import seaborn as sns
import matplotlib.pyplot as plt

# 'children' ustunidagi anomaliyalarni ko'rish
sns.boxplot(df['children'])
plt.show()
```

**2. Statistik usul (IQR - Interquartile Range):**
IQR bu ma'lumotning 25-persentil ($Q_1$) va 75-persentil ($Q_3$) oralig'idagi masofa. IQR formulasiga ko'ra anomaliya chegaralari quyidagicha aniqlanadi:
$$ IQR = Q_3 - Q_1 $$
$$ Quyi\_chegara = Q_1 - 1.5 \times IQR $$
$$ Yuqori\_chegara = Q_3 + 1.5 \times IQR $$

### Anomaliyalar Bilan Nima Qilamiz?

1.  **O'chirish:** Agar kiritishda xato bo'lgani aniq bo'lsa (masalan, yoshi 350 deb yozilgan bo'lsa).
2.  **Kesish (Capping / Winsorization):** Ularni mantiqiy maksimal chegaraga tushirib qoyish. Masalan, oiladagi bolalar soni 20 ta deyilgan bo'lsa (ehtimol kiritish xatosi, 2 ta demoqchi bo'lgan), uni 2 ga almashtiramiz:

```python
# Bolalar soni 20 ta bo'lgan qatorlarni 2 ga almashtirish
condition = df['children'] == 20
df['children'] = df['children'].mask(condition, 2)

# Yoki manfiy yoshlarni (kiritish xatosi) musbat qilish
df['children'] = abs(df['children'])
```

---

## 4. Toifali Ma'lumotlarni Kodlash (Categorical Encoding)

Mashinali o'rganish modellari (asosan matematika va matritsalardan iborat) ingliz yoki o'zbek tilidagi matnlarni **tushunmaydi**. Ular faqat raqamlarni taniydi. Shuning uchun barcha toifali (Categorical) ustunlarni raqamlarga tarjima qilish (Kodlash) shart.

Toifali ma'lumotlar tabiati bo'yicha ikkiga bo'linadi:
1.  **Ordinal (Tartibli):** O'rtasida iyerarxiya va mantiqiy daraja bor. (Masalan: Ta'lim darajasi: Bakalavr < Magistr < Doktorant).
2.  **Nominal (Ismli):** Hech qanday daraja va ustunlik yo'q. (Masalan: Rangi: Qizil, Oq, Qora yoki Shaharlar nomi).

### 4.1. Ordinal Encoding va Label Encoding

Bu usulda har bir matnli qiymatga bitta butun son biriktiriladi.
Masalan, Xavfsizlik darajasi (Safety Level): 
`None -> 0`, `Low -> 1`, `Medium -> 2`, `High -> 3`, `Very High -> 4`.
Bu yondashuv Ordinal ma'lumotlar uchun ideal, chunki algoritm mantiqan $0 < 1 < 2 < 3 < 4$ tartibini idrok etib, balandroq xavfsizlikka kattaroq matematik ahamiyat beradi.

**Pandas yordamida (O'z qo'limiz bilan mantiqiy tartiblash):**
```python
order = {'None': 0, 'Low': 1, 'Medium': 2, 'High': 3, 'Very High': 4}
df['safety_level_num'] = df['safety_level'].map(order)
```

**Scikit-Learn yordamida (`OrdinalEncoder`):**
```python
from sklearn.preprocessing import OrdinalEncoder

# Kategoriyalar tartibini aniq ko'rsatish
ord_enc = OrdinalEncoder(categories=[['None', 'Low', 'Medium', 'High', 'Very High']])
df['safety_level_num'] = ord_enc.fit_transform(df[['safety_level']])
```

*(Eslatma: Agar ustunda mantiqiy tartib bo'lmasa, uni `LabelEncoder` yordamida ketma-ket raqamlash mumkin, ammo buni Nominal ma'lumotlarga qollash xavfli!)*

### 4.2. One-Hot Encoding (OHE)

Nominal ma'lumotlar (masalan, Ranglar: 'Qizil', 'Ko'k', 'Yashil') uchun Label Encoding ishlatib bo'lmaydi. Chunki algoritm "Ko'k" ni 2, "Qizil" ni 1 qilsak, mantiqsiz ravishda "Ko'k Qizildan 2 barobar kuchli ekan" deb matematik xato fikrlaydi.

Buni yechish uchun **One-Hot Encoding** ixtiro qilingan. U bitta ustundagi turli xil so'zlarni olib, har bir so'z uchun alohida yangi binar (0 va 1) ustunlar yaratadi.
Masalan:
Rangi: "Qizil" bo'lsa -> `Color_Red = 1`, `Color_Blue = 0`, `Color_Green = 0` bo'ladi.

**Pandas yordamida:**
```python
# get_dummies funksiyasi orqali OHE qilish
df_encoded = pd.get_dummies(df, columns=['Color'], drop_first=True).astype(int)
```
*(Izoh: `drop_first=True` parametri "Dummy Variable Trap" deb ataluvchi (ko'p chiziqlilik - multicollinearity) matematik muammoning oldini olish uchun birinchi ustunni o'chirib tashlaydi).*

**Scikit-Learn yordamida (`OneHotEncoder`):**
```python
from sklearn.preprocessing import OneHotEncoder

enc = OneHotEncoder(drop='first', sparse_output=False)
ohe_array = enc.fit_transform(df[['Color']])
# Olingan raqamlarni yana DataFrame'ga aylantirish
ohe_df = pd.DataFrame(ohe_array, columns=enc.get_feature_names_out())
```
One-Hot Encoding ma'lumotlarni mantiqan to'g'ri saqlaydi, lekin agar kategoriyalar soni o'ta ko'p bo'lsa (masalan 1000 ta turli shahar), u jadvalga 1000 ta bo'sh nollarga to'la ustun qo'shib, "O'lchamdorlik La'nati" (Curse of Dimensionality) ga va kompyuter xotirasining to'lishiga olib keladi. 

### 4.3. Target Encoding (Maqsadli kodlash)

Toifalari o'ta ko'p bo'lgan ustunlar (masalan, tumanlar yoki pochta indekslari) uchun juda kuchli usul. Bunda "Yunusobod tumani" degan so'z o'rniga, shu tumandagi uylarning **o'rtacha narxi (Target o'rtachasi)** raqam qilib yozib qo'yiladi. Bu modelga juda katta informatsiya beradi, ammo "Data Leakage" ga sabab bo'lmasligi uchun ehtiyotkorlik (K-fold smoothing) talab etadi.

---

## 5. Xususiyatlarni Masshtablash (Feature Scaling)

Agar ma'lumotlaringizda ikkita ustun bo'lsa: "Xonalar soni" (2 dan 5 gacha) va "Markazgacha masofa" (5000 dan 25000 metrgacha). KNN (Masofa o'lchaydigan), SVM, PCA yoki Gradient Descent (Neyron tarmoqlar) kabi algoritmlar hisob-kitob qilayotganda 25000 raqami oldida 3 degan xonalar sonini pisand qilmaydi, uni e'tiborsiz qoldiradi. Barcha xususiyatlar modelga bir xil huquqli bo'lib ko'rinishi uchun ularni bitta taroziga, bir xil shkalaga (masshtabga) solish kerak.

### 5.1. Normalization (Min-Max Scaling)

Bu usul barcha raqamlarni majburlab qat'iy **0 va 1 oralig'iga** siqib kiritadi.
Formulasi:
$$ X_{norm} = \frac{X - X_{min}}{X_{max} - X_{min}} $$
Ushbu usul Neural Network'larda va tasvirlarga (Piksellar 0-255 dan 0-1 ga) ishlov berishda juda mashhur, ammo Outlier'larga (anomaliyalarga) o'ta ta'sirchan (chunki formula $X_{max}$ ga qattiq bog'langan).

```python
from sklearn.preprocessing import MinMaxScaler
import numpy as np

data = np.array([[10, 200], [20, 300], [30, 400], [40, 500]])
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)
```

### 5.2. Standardization (Z-score Scaling)

Bu usul raqamlarni qandaydir [0, 1] kabi cheklangan oraliqqa qamab qo'ymaydi. Buning o'rniga, markazni (o'rtacha qiymatni) 0 ga, va standart og'ishni (tarqalishni) 1 ga tenglashtiradi.
Formulasi:
$$ z = \frac{X - \mu}{\sigma} $$
Bu usul Outlier'larga Min-Max scaling'ga qaraganda birmuncha chidamliroq va ko'pchilik ML algoritmlari (PCA, Linear Regression, SVM, Logistic Regression) uchun asosiy tavsiya etiladigan, standart (default) usuldir.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
standardized_data = scaler.fit_transform(data)
```

### 5.3. Robust Scaling

Agar ma'lumotlaringiz ichida aqldan ozgan yirik anomaliyalar bo'lsa va ularni o'chirishni istamasangiz, yuqoridagi ikki usul ham buziladi. Robust Scaling "O'rtacha qiymat" o'rniga **Median**ni, va "Min/Max" o'rniga **IQR** (Interquartile Range) ni ishlatadi.
Formulasi:
$$ X_{scaled} = \frac{X - Median}{IQR} $$
Median va IQR qoidabuzar yirik sonlarga e'tibor bermagani uchun bu juda chidamli o'zgartirgich hisoblanadi.

```python
from sklearn.preprocessing import RobustScaler

robust_scaler = RobustScaler()
robust_scaled_data = robust_scaler.fit_transform(data)
```

### 5.4. Og'ir dumli taqsimotlarni to'g'rilash (Heavy-tailed Distributions)

Raqamlar doim ham silliq qo'ng'iroq (Gauss) shaklida tarqalmaydi. Masalan, "Aholi soni" yoki "Oylik maosh" kabi ustunlarning kichik qiymatlari juda ko'p, lekin o'ng tomonga qarab uzun va ingichka cho'zilib ketadigan g'ayrioddiy dumi (Right-skewed) bo'ladi. Bunday raqamlarni oddiy StandardScaler ga bersangiz ham yaxshi natija bermaydi. 

Bu dumni qisqartirib, ma'lumotlarni Gauss taqsimotiga o'xshatishning mashhur usullari:
1.  **Log Transform (Logarifmlash):** Matematik logarifm yirik raqamlarni keskin ezib yuvvosh qilib qoyadi. Numpy orqali `np.log` (yoki raqamda 0 bo'lsa `np.log1p`) ishlatiladi.
2.  **Bucketizing / Discretization (Savatlarga ajratish):** Sonlarni (masalan yoshni) qutichalarga bo'lib kategoriya qilish. Misol uchun: 0-18 yosh = 1, 18-50 yosh = 2, 50+ yosh = 3. 
3.  **RBF (Radial Basis Function) Similarity:** Multimodal (bir nechta cho'qqili) taqsimotlar uchun ma'lum bir nuqtaga (landmark) o'xshashlikni o'lchovchi formula $exp(-\gamma(x - \mu)^2)$ bilan yangi ustun yaratish ("Hands-on ML" kitobidagi `ClusterSimilarity` qismi).

---

## 6. Ma'lumotlar Sizib Chiqishi (Data Leakage) - O'lim Qoidasi!

Bu yerdagi eng katta, qilinishi mumkin bo'lgan eng xavfli gunoh - **Data Leakage**. Bu modelga o'qitish vaqtida kelajakda bilmasligi kerak bo'lgan (yoki test/validation datasidagi) ma'lumotni "bildirmasdan" yedirib qo'yishdir. Kodingiz xato bermaydi, natija 99% zo'r ko'rinadi, lekin real hayotga (Production'ga) chiqqanda model sharmandali qulaydi.

**Qanday qilib bu xatoga yo'l qoyiladi? (Train-Test Contamination)**
Ko'pchilik odamlar ma'lumotni `Train` va `Test` qismlarga bo'lishdan **oldin** butun datasetga `StandardScaler` (masshtablash) qollashadi. 
Siz butun dataga `.fit_transform()` urganingizda, u **Test** qismidagi uylarning (kelajakning) o'rtacha narxi va tarqalishini ham hisob-kitobga qo'shib oladi. Natijada Model Testni "shpargalka" sifatida yodlab olgan bo'ladi.

**To'g'ri Jarayon (Oltin Qoida):**
1. HAR DOIM birinchi navbatda ma'lumotni `Train` va `Test` ga bo'ling. Test qismini umuman qulflab qo'ying!
2. Barcha hisoblash va qoidalarni (`StandardScaler.fit()`, bo'sh joylarni hisoblab o'rtachani topish `Imputer.fit()`) **FAQAT `Train`** ma'lumotlaridan o'rganing.
3. So'ngra o'sha o'rganilgan qoidalar yordamida ham `Train`ni, ham `Test`ni shunchaki aylantiring (`.transform()`). Test aslo `.fit()` qilinmaydi!

---

## 7. Avtomatlashtirish: Scikit-Learn Pipelines va Custom Transformers

Data Preprocessing jarayonida 10-15 xil operatsiya qilinadi: bitta ustunni o'chir, ikkinchisini bo'sh joyini to'ldir, matnni One-Hot qil, raqamni StandardScale qil. Bularni har biriga alohida kod yozish va Data Leakage qilib qoymasdan Test datasetiga ham birma-bir to'g'ri qollash azobdir. Buni zavoddagi konveyer kabi oson avtomatlashtirish uchun **Pipeline** (Quvur) ixtiro qilingan.

### 7.1. Custom Transformers (O'zimiz yasaydigan filtrlash stanoklari)

Ba'zida sizga Scikit-Learn'da yo'q bo'lgan, o'zingizning maxsus hisoblaringiz kerak bo'ladi (masalan, ikkita ustunni bir-biriga bo'lish orqali `rooms_per_household` degan yangi ustun yasash). Buning uchun OOP (Object Oriented Programming) orqali `BaseEstimator` va `TransformerMixin` klasslaridan meros olib o'z stanogimizni yozamiz:

```python
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

class RatioTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass # Giperparametrlar bo'lsa shu yerda kiritiladi
        
    def fit(self, X, y=None):
        return self # Hech narsa o'rganish shart emas
        
    def transform(self, X):
        # 1-ustunni 2-ustunga bo'lish orqali nisbat yasash
        ratio = X[:, 0] / X[:, 1]
        return np.c_[X, ratio] # Yangi ustunni qoshib qaytarish
```
Yoki osonroq yo'li `FunctionTransformer` yordamida oddiy funksiyani klassga aylantirishdir:
```python
from sklearn.preprocessing import FunctionTransformer
log_transformer = FunctionTransformer(np.log, inverse_func=np.exp)
```

### 7.2. ColumnTransformer va Pipeline (Yakuniy Mukammal Konveyer)

Keling, raqamli ustunlarni alohida, matnli ustunlarni alohida tozalaydigan yakuniy avtomatlashtirilgan mexanizmni quramiz:

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Raqamli ustunlar uchun Quvur: Avval medianani toldir, keyin Masshtabla
num_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("standardize", StandardScaler()),
])

# Toifali ustunlar uchun Quvur: Eng ko'pini toldir, keyin One-Hot qil
cat_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore"))
])

num_attribs = ["housing_median_age", "total_rooms", "median_income"]
cat_attribs = ["ocean_proximity", "family_status"]

# Ikkala quvurni bitta Katta Mashinaga (ColumnTransformer) birlashtirish
preprocessing = ColumnTransformer([
    ("num", num_pipeline, num_attribs),
    ("cat", cat_pipeline, cat_attribs),
])

# Endi Train datani bitta urunishda to'liq tozalaymiz! (Leakage siz)
X_train_prepared = preprocessing.fit_transform(X_train)

# Vaqt kelib Test datani yoki Yangi mijozni tozalash qanday bo'ladi?
X_test_prepared = preprocessing.transform(X_test)
```

## Xulosa

Siz ushbu qo'llanmada ma'lumotlarga ishlov berishning eng fundamentidan tortib, professional muhandislar foydalanadigan himoyalangan zanjirli quvurlar (Pipelines) arxitekturasigacha bo'lgan to'liq davrni ko'rib chiqdingiz. To'g'ri bajarilgan Data Preprocessing nafaqat modellaringizning aniqligini (accuracy) osmonga ko'taradi, balki Data Leakage tufayli kelib chiqadigan professional sharmandalikdan saqlab, kelajakda Production'da barqaror ishlaydigan mustahkam intellektual tizimlar poydevorini kafolatlaydi!