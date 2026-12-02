# Gradient Descent (Gradientli Tushish) Bo'yicha Mukammal Darslik

Ushbu darslik mashinaviy o'rganish (Machine Learning) sohasining eng asosiy va universal optimallashtirish algoritmi bo'lmish **Gradient Descent (Gradientli Tushish)** mavzusiga bag'ishlangan. Darslik nazariy poydevor, formulalarning qat'iy matematik keltirib chiqarilishi, vizual intuitsiya hamda toza Python (NumPy va Scikit-Learn) kodlarini o'z ichiga oladi.

---

## 1. Kirish va Intuitsiya: Gradient Descent Nima?

Mashinaviy o'rganishda har qanday modelning (masalan, Chiziqli Regressiya, Logistik Regressiya yoki Chuqur Neyron Tarmoqlari) asosiy maqsadi — berilgan ma'lumotlarga eng yaxshi mos keluvchi parametrlarni (vaznlar $\theta$ yoki $\beta$) topishdir. Model o'zining qanchalik yaxshi yoki yomon ishlayotganini o'lchash uchun **Cost Function (Xarajat yoki Yo'qotish funksiyasi)** dan foydalanadi.

Xarajat funksiyasining qiymatini minimallashtirish uchun ikki xil yondashuv mavjud:

1. **Analitik yechim (Normal Equation):** Matematik formulalar orqali yopiq shaklda to'g'ridan-to'g'ri parametrlarni hisoblab topish:
   $$\hat{\theta} = (X^T X)^{-1} X^T y$$
   Biroq, ma'lumotlar hajmi yoki ustunlar soni (xususiyatlar $n$) yuz minglab bo'lganda, matritsaning teskarisini hisoblash hisoblash murakkabligi jihatidan $O(n^{2.4})$ dan $O(n^3)$ gacha vaqt talab qiladi va kompyuter tezkor xotirasiga (RAM) sig'may qoladi.
2. **Iterativ optimallashtirish (Gradient Descent):** Parametrlarni bosqichma-bosqich, qadamma-qadam o'zgartirib, xatolikni minimumga tushirish. Bu usul millionlab qator va ustunlarga ega ma'lumotlar bilan ishlaganda ham barqaror va tez ishlaydi.

### Tog'dagi Sayyoh Intuitsiyasi

Gradient Descent algoritmining ishlash mohiyatini tushunish uchun klassik bir misolni tasavvur qilaylik. Siz qalin tuman qoplagan noma'lum tog'da adashib qoldingiz. Ko'zingiz oldini mutlaqo ko'ra olmaysiz, ammo maqsadingiz — imkon qadar tezroq pastdagi vodiyga (eng quyi nuqtaga) tushib olish.

Siz ko'zingiz bilan atrofni ko'rolmasangiz ham, oyoqlaringiz ostidagi yerning qiyaligini his qila olasiz. Eng mantiqiy harakat strategiyasi quyidagicha bo'ladi:
- Turgan joyingizdagi yer qiyaligini (nishablikni) paypaslab sezasiz.
- Qiyalik qaysi tomonga eng tik pastlayotgan bo'lsa, o'sha tomonga qarab bitta qadam tashlaysiz.
- Har bir qadamdan so'ng yana yer qiyaligini tekshirasiz va bu jarayonni toki yer tekislanib, pastga tushadigan joy qolmaguncha (qiyalik nolga tenglashguncha) takrorlaysiz.

Gradient Descent aynan shu mantiq asosida ishlaydi: u model parametrlarini dastlab tasodifiy qiymatlar bilan boshlaydi (Random Initialization) va xatolik sirtining qiyaligini o'lchab, eng pastki nuqta — global minimum sari harakat qiladi.

---

## 2. Matematik Poydevor: MSE va Hosilaning Keltirib Chiqarilishi

Formulalarni shunchaki yodlab olish o'rniga, ularning har bir qismi qayerdan paydo bo'lganini bilish har bir muhandis uchun juda muhimdir. Chiziqli regressiya misolida bu jarayonni bosqichma-bosqich ko'rib chiqamiz.

### 2.1. Chiziqli Regressiya Modeli va Xarajat Funksiyasi

Chiziqli regressiya modeli bashorati quyidagi formula bilan ifodalanadi:
$$\hat{y}^{(i)} = h_\theta(x^{(i)}) = \theta_0 x_0^{(i)} + \theta_1 x_1^{(i)} + \dots + \theta_n x_n^{(i)} = \theta^T x^{(i)}$$

Bu yerda:
- $m$ — ma'lumotlar to'plamidagi namunalar (qatorlar) soni.
- $n$ — xususiyatlar (ustunlar) soni.
- $x_0^{(i)} = 1$ — siljish (bias / intercept) ko'paytmasi uchun doimiy sun'iy ustun.
- $\theta$ — qidirilayotgan parametrlar (vaznlar) vektori.
- $y^{(i)}$ — $i$-chi namunaning haqiqiy qiymati, $\hat{y}^{(i)}$ esa model bashorati.

Model xatosini baholash uchun **O'rtacha Kvadratik Xatolik (Mean Squared Error — MSE)** xarajat funksiyasidan foydalaniladi:
$$MSE(\theta) = J(\theta) = \frac{1}{m} \sum_{i=1}^{m} \left( \hat{y}^{(i)} - y^{(i)} \right)^2 = \frac{1}{m} \sum_{i=1}^{m} \left( \theta^T x^{(i)} - y^{(i)} \right)^2$$

Chiziqli regressiyadagi MSE xarajat funksiyasi **qavariq (convex)** funksiya hisoblanadi. Bu shuni anglatadiki, funksiya sirtida hech qanday chalg'ituvchi lokal minimumlar yo'q — faqat va faqat bitta yagona **global minimum** mavjud. Shu sababli, Gradient Descent to'g'ri sozlangan taqdirda doimo global minimumga yetib borishi kafolatlanadi.

### 2.2. Xususiy Hosilani (Partial Derivative) Keltirib Chiqarish

Gradient Descent model parametrlarini xatoni kamaytiradigan tomonga o'zgartirishi uchun, har bir alohida parametr $\theta_j$ o'zgarganda umumiy xatolik $J(\theta)$ qanday o'zgarishini bilishimiz kerak. Matematikada bu **xususiy hosila** $\frac{\partial J(\theta)}{\partial \theta_j}$ orqali aniqlanadi.

Qadam-baqadam hosila olish jarayoni:

Matematik analizdagi murakkab funksiyadan hosila olish qoidasini (Chain Rule / Zanjir qoidasi) eslaylik:
$$\frac{d}{d\theta} [u^2] = 2u \cdot \frac{du}{d\theta}$$

Bizning ifodamizda $u_i = (\theta^T x^{(i)} - y^{(i)})$ deb belgilaylik. U holda:
$$J(\theta) = \frac{1}{m} \sum_{i=1}^{m} u_i^2$$

Endi $J(\theta)$ dan ixtiyoriy $\theta_j$ parametri bo'yicha xususiy hosila olamiz:
$$\frac{\partial J(\theta)}{\partial \theta_j} = \frac{1}{m} \sum_{i=1}^{m} \frac{\partial}{\partial \theta_j} \left( u_i^2 \right) = \frac{1}{m} \sum_{i=1}^{m} 2 u_i \cdot \frac{\partial u_i}{\partial \theta_j}$$

Endi ichki qismning, ya'ni $u_i$ ning $\theta_j$ bo'yicha hosilasini hisoblaymiz. $u_i$ ni to'liq yoyib yozsak:
$$u_i = \theta_0 x_0^{(i)} + \theta_1 x_1^{(i)} + \dots + \theta_j x_j^{(i)} + \dots + \theta_n x_n^{(i)} - y^{(i)}$$

Ushbu yig'indida faqat $\theta_j x_j^{(i)}$ hadigina $\theta_j$ parametriga bog'liq. Qolgan barcha boshqa hadlar va $y^{(i)}$ esa $\theta_j$ ga nisbatan o'zgarmas (konstanta) bo'lgani uchun ularning hosilasi 0 ga teng:
$$\frac{\partial u_i}{\partial \theta_j} = x_j^{(i)}$$

Hosil bo'lgan qismlarni birlashtiramiz:
$$\frac{\partial J(\theta)}{\partial \theta_j} = \frac{2}{m} \sum_{i=1}^{m} \left( \theta^T x^{(i)} - y^{(i)} \right) x_j^{(i)}$$

Ushbu formuladagi har bir elementning ma'nosi:
- $\frac{2}{m}$ — Kvadrat darajasining hosilasidan tushgan $2$ koeffitsienti va barcha $m$ ta namunaga bo'lingan o'rtacha qiymat.
- $(\theta^T x^{(i)} - y^{(i)})$ — Model xatosi (bashorat va haqiqat orasidagi farq).
- $x_j^{(i)}$ — Mos keluvchi $j$-chi xususiyatning ushbu namunadagi qiymati.

### 2.3. Vektorli Shakl (Gradient Vector)

Barcha parametrlar bo'yicha xususiy hosilalarni bitta umumiy ustun-vektorga jamlasak, **Gradient vektori** $\nabla_\theta J(\theta)$ hosil bo'ladi:
$$\nabla_\theta J(\theta) = \begin{pmatrix} \frac{\partial J}{\partial \theta_0} \\ \frac{\partial J}{\partial \theta_1} \\ \vdots \\ \frac{\partial J}{\partial \theta_n} \end{pmatrix} = \frac{2}{m} X^T (X \theta - y)$$

Matritsalar o'lchamlarini tekshirib, ifodaning qat'iyligiga ishonch hosil qilamiz:
- $X$ matritsasi: $m \times (n+1)$ o'lchamda.
- $\theta$ vektori: $(n+1) \times 1$ o'lchamda.
- $X\theta - y$ (barcha namunalar bo'yicha xatolar vektori): $m \times 1$ o'lchamda.
- $X^T$ (transponirlangan ma'lumotlar matritsasi): $(n+1) \times m$ o'lchamda.
- Ularning ko'paytmasi $X^T (X\theta - y)$: $(n+1) \times 1$ o'lchamli yakuniy gradient vektorini hosil qiladi.

Ushbu vektorli shakl NumPy yoki boshqa chiziqli algebra vositalarida for tsikllarisiz, bir vaqtning o'zida parallel hisoblash imkoniyatini beradi.

---

## 3. Parametrlarni Yangilash Qoidasi (Update Rule) va Learning Rate

Gradient hisoblangandan so'ng, model parametrlarini yangilash uchun quyidagi fundamental qoida qo'llaniladi:
$$\theta^{(\text{yangi})} = \theta^{(\text{eski})} - \eta \nabla_\theta J(\theta)$$

### Nima Uchun Manfiy Belgi (Minus)?
Matematik analiz qonuniga ko'ra, gradient vektori har doim funksiyaning **eng tez o'sish** yo'nalishini ko'rsatadi. Bizning maqsadimiz esa xatolikni oshirish emas, balki uni kamaytirish (minimumga tushish) bo'lganligi sababli, biz gradient yo'nalishining aynan teskarisiga harakat qilishimiz shart. Shuning uchun formulada minus belgisi qo'yiladi.

### Learning Rate ($\eta$ yoki $\alpha$) — O'rganish Tezligi
Formuladagi $\eta$ (eta) giperparametri qadam kattaligini belgilaydi:
- **$\eta$ juda kichik bo'lsa (masalan, $0.00001$):** Qadamlar chumolidek mayda bo'ladi. Algoritm albatta minimumga yetib boradi, lekin buning uchun yuz minglab iteratsiyalar va juda ko'p kompyuter resursi sarflanadi.
- **$\eta$ juda katta bo'lsa (masalan, $1.5$ yoki $10$):** Model qadam tashlash o'rniga vodiydan narigi chekkadagi tog' tepasiga sakrab o'tib ketadi (Overshooting). Har bir yangi qadamda xatolik kamayish o'rniga eksponensial oshib boradi va algoritm portlaydi (Divergence).
- **Optimal $\eta$:** Qadamlar dastlab dadil tashlanadi, minimumga yaqinlashgan sari esa xatolik qiyaligi kichrayishi hisobiga tabiiy ravishda qisqarib, eng quyi nuqtaga silliq joylashadi.

### To'xtash Mezoni: Tolerans ($\epsilon$)
Algoritm qachon to'xtashi kerak? Agar epoxalar soni juda kam belgilansa, minimumga yetmasdan to'xtab qolishi mumkin. Agar juda katta belgilansa, ortiqcha vaqt yo'qotiladi. Shuning uchun, gradient vektorining normasi kichik bir son $\epsilon$ (tolerans, masalan $10^{-4}$ yoki $10^{-5}$) dan kichik bo'lganda, ya'ni qiyalik deyarli nolga tenglashganda mashg'ulotni to'xtatish eng qulay usuldir.

---

## 4. Muhim Amaliy Talab: Feature Scaling (Masshtablash)

Gradient Descent algoritmining eng nozik talablaridan biri — bu kiruvchi ustunlar (xususiyatlar) masshtabining bir xil bo'lishidir.

Agar ikkita xususiyat keskin farq qilsa (masalan, xonalarning soni $1$ dan $5$ gacha, uyning maydoni esa $50$ dan $500$ kvadrat metrgacha bo'lsa):
- Xarajat funksiyasining sath chiziqlari (konturlari) o'ta cho'zilgan, yassi ellips (tor chuqurlik) shaklini oladi.
- Gradient eng quyi nuqtaga to'g'ridan-to'g'ri qaramaydi, balki tor vodiyning ikki devori orasida ko'p marta u yoqdan-bu yoqqa tebranib (zig-zag qilib), minimumga juda sekin yetib boradi.
- Aksincha, barcha xususiyatlar bir xil masshtabga (masalan, `StandardScaler` yordamida o'rtachasi 0 va dispersiyasi 1 ga) keltirilsa, xarajat sirti doirasimon piyola shaklini oladi va Gradient Descent to'g'ri chiziq bo'ylab eng qisqa yo'l bilan markazga tushadi.

Shu sababli, Gradient Descent qo'llashdan oldin ma'lumotlarni doimo standartlashtirish tavsiya etiladi.

---

## 5. Gradient Descent-ning Uch Qiyofasi

Ma'lumotlar hajmi va mavjud hisoblash quvvatiga qarab Gradient Descent algoritmining uch xil varianti mavjud.

### 5.1. Batch Gradient Descent (To'liq to'plamli GD)
Har bir qadamda butun boshli o'quv ma'lumotlar to'plami ($m$ ta namunaning barchasi) bo'yicha gradient hisoblanadi.
- **Afzalligi:** Har bir qadam aniq va to'g'ri yo'nalishda bo'ladi. Xarajat funksiyasi qavariq bo'lsa, global minimumga mutlaqo to'g'ri yetib boradi.
- **Kamchiligi:** Agar ma'lumotlar to'plamida millionlab qatorlar bo'lsa, bitta qadam tashlash uchun ham barcha ma'lumotlarni hisoblash kerak. Bu nihoyatda sekinlashuvga olib keladi va ma'lumotlar RAM xotirasiga sig'may qolganda ishlamaydi.

### 5.2. Stochastic Gradient Descent — SGD (Tasodifiy GD)
Har bir iteratsiyada butun to'plam o'rniga faqat **bitta tasodifiy namuna** tanlab olinadi va gradient faqat shu namuna asosida hisoblanadi.
- **Afzalligi:** O'ta tezkor va xotirani deyarli band qilmaydi. Yirik hajmdagi ma'lumotlarni oqimli (out-of-core) tarzda o'qitish mumkin. Xarajat sirtidagi mahalliy minimumlardan (local minima) tasodifiy sakrashlar orqali sakrab chiqib ketish ehtimoli yuqori.
- **Kamchiligi:** Yo'nalish tartibsiz va tebranuvchan bo'ladi. U minimumga silliq yetib bormaydi, balki minimum atrofida doimiy ravishda sakrab yuradi.
- **Yechim (Learning Schedule):** Vaqt o'tishi bilan o'rganish tezligini asta-sekin kamaytirib borish (metallurgiyadagi sekin sovitish — simulated annealing kabi):
  $$\eta(t) = \frac{t_0}{t + t_1}$$

### 5.3. Mini-Batch Gradient Descent (Kichik guruhli GD)
Batch GD va SGD o'rtasidagi oltin muvozanat. Har bir qadamda kichik guruhdagi namunalar (masalan, $16, 32, 64$ yoki $128$ ta qator) bo'yicha gradient hisoblanadi.
- **Afzalligi:** Zamonaviy protsessorlar va grafik tezlatkichlar (GPU/TPU) matritsalarni parallel hisoblashga moslashganligi sababli apparat darajasida yuqori unumdorlik beradi. Yo'nalish SGD ga qaraganda ancha silliq bo'ladi.
- **Qo'llanilishi:** Hozirgi kunda chuqur neyron tarmoqlar va ilg'or mashinaviy o'rganish modellarining asosiy standarti aynan Mini-batch GD hisoblanadi.

---

## 6. Noldan Amaliyot: NumPy Yordamida Algoritmlarni Dasturlash

Endi nazariyani toza Python kodlariga aylantiramiz. Avval o'quv stendi uchun sun'iy ma'lumotlar to'plamini hosil qilamiz. Haqiqiy qonuniyat $y = 4 + 3x_1 + \text{shovqin}$ ko'rinishida bo'lsin.

```python
import numpy as np

# 1. Sun'iy ma'lumotlar to'plami yaratish
np.random.seed(42)
m = 100  # namunalar soni
X = 2 * np.random.rand(m, 1)
y = 4 + 3 * X + np.random.randn(m, 1)

# Siljish parametri (theta_0) ko'payishi uchun x0 = 1 ustunini qo'shamiz
X_b = np.c_[np.ones((m, 1)), X]
```

### 6.1. Batch Gradient Descent (NumPy)

```python
eta = 0.1          # O'rganish tezligi (learning rate)
n_epochs = 1000     # To'liq aylanmalar soni
m_len = len(X_b)

# Parametrlarni tasodifiy boshlash (Random Initialization)
theta = np.random.randn(2, 1)

for epoch in range(n_epochs):
    # Vektorli formula: 2/m * X^T * (X*theta - y)
    gradients = (2 / m_len) * X_b.T.dot(X_b.dot(theta) - y)
    theta = theta - eta * gradients

print("--- Batch Gradient Descent Natijasi ---")
print(f"Theta 0 (Siljish / Intercept): {theta[0][0]:.4f}")
print(f"Theta 1 (Qiyalik / Slope):     {theta[1][0]:.4f}")
```

### 6.2. Stochastic Gradient Descent (NumPy + Learning Schedule)

```python
n_epochs = 50
t0, t1 = 5, 50  # O'rganish grafigi parametrlari

def learning_schedule(t):
    return t0 / (t + t1)

np.random.seed(42)
theta_sgd = np.random.randn(2, 1)

for epoch in range(n_epochs):
    # Har bir davrda ma'lumotlarni tasodifiy aralashtirish shart (IID talabi)
    shuffled_indices = np.random.permutation(m)
    X_b_shuffled = X_b[shuffled_indices]
    y_shuffled = y[shuffled_indices]
    
    for i in range(m):
        # Bitta namunani ajratib olamiz
        xi = X_b_shuffled[i:i+1]
        yi = y_shuffled[i:i+1]
        
        # Bitta namuna bo'yicha gradient (m ga bo'linmaydi!)
        gradients = 2 * xi.T.dot(xi.dot(theta_sgd) - yi)
        
        # O'rganish tezligini dinamik ravishda kamaytiramiz
        eta = learning_schedule(epoch * m + i)
        theta_sgd = theta_sgd - eta * gradients

print("\n--- Stochastic Gradient Descent Natijasi ---")
print(f"Theta 0: {theta_sgd[0][0]:.4f}")
print(f"Theta 1: {theta_sgd[1][0]:.4f}")
```

### 6.3. Mini-Batch Gradient Descent (NumPy)

```python
n_epochs = 100
minibatch_size = 20
t0, t1 = 200, 1000

theta_minibatch = np.random.randn(2, 1)
t = 0

for epoch in range(n_epochs):
    shuffled_indices = np.random.permutation(m)
    X_b_shuffled = X_b[shuffled_indices]
    y_shuffled = y[shuffled_indices]
    
    for i in range(0, m, minibatch_size):
        t += 1
        xi = X_b_shuffled[i:i + minibatch_size]
        yi = y_shuffled[i:i + minibatch_size]
        
        # Mini-guruh bo'yicha gradient
        gradients = (2 / minibatch_size) * xi.T.dot(xi.dot(theta_minibatch) - yi)
        eta = learning_schedule(t)
        theta_minibatch = theta_minibatch - eta * gradients

print("\n--- Mini-Batch Gradient Descent Natijasi ---")
print(f"Theta 0: {theta_minibatch[0][0]:.4f}")
print(f"Theta 1: {theta_minibatch[1][0]:.4f}")
```

---

## 7. Professional Amaliyot: Scikit-Learn (SGDRegressor)

Amaliy loyihalarda algoritmni har safar noldan yozish shart emas. Scikit-Learn kutubxonasida sanoat darajasida optimallashtirilgan `SGDRegressor` klassi mavjud bo'lib, u yirik hajmdagi ma'lumotlarni chiziqli modellar bilan tezkor o'qitish uchun ishlatiladi.

```python
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# 1. Pipeline tuzish: masshtablash + SGDRegressor
# max_iter: maksimal epoxalar soni
# tol: to'xtash mezoni (agar yo'qotish shundan kam o'zgarsa to'xtaydi)
# eta0: boshlang'ich o'rganish tezligi
# penalty=None: oddiy MSE uchun regularizatsiyasiz rejim
sgd_reg = make_pipeline(
    StandardScaler(),
    SGDRegressor(
        max_iter=1000,
        tol=1e-5,
        penalty=None,
        eta0=0.01,
        random_state=42
    )
)

# 2. Modelni o'qitish (ravel yordamida y 1D massivga keltiriladi)
sgd_reg.fit(X, y.ravel())

# 3. Model natijalari
model = sgd_reg.named_steps["sgdregressor"]
print("--- Scikit-Learn SGDRegressor Natijasi ---")
print(f"Intercept (Siljish): {model.intercept_[0]:.4f}")
print(f"Koeffitsient (Vazn): {model.coef_[0]:.4f}")
```

`SGDRegressor` shuningdek `partial_fit()` metodini ham taqdim etadi. Bu metod ma'lumotlar oqimini (stream) xotiraga to'liq yuklamasdan, qism-qism o'qitish (online / out-of-core learning) imkoniyatini beradi.

---

## 8. Algoritmlar Taqqoslovi va Amaliy Muammolar (Troubleshooting)

Turli optimallashtirish usullarining imkoniyatlarini umumlashtiruvchi tahlil jadvali:

| Algoritm | Katta namunalar soni ($m$) | Out-of-core (Xotiradan tashqari) | Katta ustunlar soni ($n$) | Giperparametrlar soni | Minimumga yaqinlashish tabiati |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Normal Equation** | Tez ($m < 100k$) | Yo'q | Juda sekin ($O(n^3)$) | 0 ta | To'g'ridan-to'g'ri analitik yechim |
| **Batch GD** | Sekin | Yo'q | Tez | 2 ta ($\eta$, epoxalar) | Silliq va to'g'ri minimumga yetadi |
| **Stochastic GD** | O'ta tez | Ha | Tez | $\ge 2$ ta ($\eta_0$, schedule) | Tebranuvchan, minimum atrofida sakraydi |
| **Mini-batch GD** | Tez | Ha | Tez | $\ge 2$ ta (batch size, $\eta$) | O'rtacha tebranuvchan, GPU-moslashgan |

### Amaliy Muammolar va Ularning Yechimlari

1. **Yo'qotish (Loss) kamayish o'rniga oshib boryapti:**
   - *Sabab:* O'rganish tezligi ($\eta$) haddan tashqari katta, model sakrab o'tib ketyapti (overshooting).
   - *Yechim:* $\eta$ ni 10 barobarga kamaytirib (masalan, $0.1$ dan $0.01$ ga) qayta tekshirib ko'ring.
2. **Algoritm juda sekin o'rganyapti:**
   - *Sabab:* Xususiyatlar masshtablanmagan yoki $\eta$ juda kichik tanlangan.
   - *Yechim:* `StandardScaler` qo'llang va $\eta$ qiymatini asta-sekin oshiring.
3. **Erta to'xtatish (Early Stopping):**
   - Validatsiya to'plamidagi xatolik minimal darajaga yetgandan so'ng qayta ko'tarila boshlasa, model ortiqcha moslashish (overfitting) bosqichiga o'tgan bo'ladi. Shu nuqtada o'qitishni avtomatik to'xtatish eng yaxshi amaliyot hisoblanadi.

---

## Xulosa

Gradient Descent — bu zamonaviy sun'iy intellektning asosi. Oddiy chiziqli regressiyadan tortib milliardlab parametrlarga ega transformator va chuqur neyron tarmoqlarigacha barcha tizimlar aynan hosila va xatolikni kamaytirish qoidasiga tayanadi. Ushbu matematik mexanizmni anglash va uni to'g'ri dasturlash sizga nafaqat modellarni samarali o'qitish, balki amaliyotda yuzaga keladigan muammolarni aniq tahlil qilish imkonini beradi.
