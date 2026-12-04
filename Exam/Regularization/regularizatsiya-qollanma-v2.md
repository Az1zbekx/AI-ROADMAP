# Sodda va Tushunarli Regulyarizatsiya Qo'llanmasi
*(Mashinali o'rganishda modellarning "yodlab olish kasalligi"ga qarshi dori)*

---

## 1. Kirish: Regulyarizatsiya nima o'zi?

Keling, mavzuni zerikarli qoidalardan emas, oddiy hayotiy bir misoldan boshlaylik.

Tasavvur qiling, ikki nafar talaba imtihonga tayyorlanyapti:
- **1-talaba (Yodlovchi):** U kitobdagi barcha o'tgan yilgi bilet savollari va javoblarini so'zma-so'z, nuqta-verguligacha yodlab oldi.
- **2-talaba (Mantiqiy fikrlovchi):** U formulalarning mohiyatini, asosiy qonuniyatlarni tushunib oldi, ammo mayda-chuyda sanalar va so'zlarni yodlamadi.

Imtihon kuni o'tgan yilgi biletlar berilsa, 1-talaba 100 ball oladi. Ammo o'qituvchi bitta yangi, ozgina o'zgartirilgan savol bersa-chi? 1-talaba darhol yiqiladi, chunki u mantiqni bilmaydi. 2-talaba esa yangi savolga ham bemalol to'g'ri javob topib beradi.

Mashinali o'rganishda (Machine Learning) ham xuddi shunday holat yuz beradi:
* Modelning o'quv ma'lumotlarini haddan tashqari yodlab olishi — **Overfitting (qayta moslashish)** deyiladi.
* Modelning yangi, ilgari ko'rmagan ma'lumotlariga to'g'ri moslasha olish qobiliyati — **Generalization (umumiylashtirish)** deyiladi.
* Modelni yodlashdan to'xtatib, uni mantiqiy fikrlashga majburlaydigan "tarbiya usuli" esa — **Regulyarizatsiya (Regularization)** deb ataladi.

---

## 2. Nega u o'ylab topilgan? (Real hayotiy muammo)

Tasavvur qiling, siz Toshkentdagi uylarning narxini bashorat qiluvchi sun'iy intellekt modeli quryapsiz.
Sizda bor-yo'g'i **30 ta uy** haqida ma'lumot bor, lekin har bir uy bo'yicha **50 ta parametr** (ustun) yig'gansiz:
* Maydoni, xonalar soni, qavati, qurilgan yili...
* Shu bilan birga: uy raqami, ko'chadagi daraxtlar soni, eshikning rangi, egasining mushugi bormi-yo'qmi kabi bema'ni ustunlar ham bor.

Oddiy chiziqli model (Linear Regression) o'z tabiatiga ko'ra juda "ochko'z": u har qanday yo'l bilan xatolikni $0$ ga tushirishga harakat qiladi. Natijada u mushuk bor-yo'qligiga ham ulkan vazn (koeffitsiyent) berib yuboradi:
$$\text{Narx} = 50\,000 \times \text{Xonalar} + 120\,000 \times \text{Mushuk} - 40\,000 \times \text{Eshik rangi} \dots$$

O'quv ma'lumotlarida bu model 100% aniq ishlaydi, ammo yangi uy kelganda uning narxini bema'ni qilib yuboradi. Model umumiy qonuniyatni emas, tasodifiy shovqinni o'rganib oladi.

**Nega regulyarizatsiya ishlab chiqarilgan?**
Muhandislar ko'rishdiki, agar modelga cheklov qo'yilmasa, u parametrlarga (vaznlarga) ulkan sonlarni yuklab, telba-teskari chiziqlar chizib tashlaydi. Shuning uchun modelga jazo (jarima) berish tizimi o'ylab topildi.

---

## 3. Regulyarizatsiyaning Bosh Formulasi: Jarima Tizimi

Oddiy Chiziqli Regressiyada model faqat bitta narsaga intiladi: **MSE (O'rtacha kvadratik xatolik)**ni kamaytirish.

Regulyarizatsiya qo'shilganda esa, modelning umumiy xarajat funksiyasiga (Cost Function) maxsus **Jarima** qo'shiladi:

$$\text{Umumiy Xarajat (Cost)} = \text{Xatolik (MSE)} + \text{Jarima (Penalty)}$$

Model endi ikkita o't orasida qoladi:
1. U xatolikni kamaytirishi kerak.
2. Shu bilan birga, jarima to'lamaslik uchun parametrlarning (vaznlarning) qiymatini imkon qadar **kichik** ushlashi shart.

### Jarima pulti: $\alpha$ (Alpha yoki Lambda $\lambda$)

Barcha formulalarda jarima oldida $\alpha$ degan maxsus son turadi. Bu — jazo kuchini boshqaruvchi pult:
* Agar **$\alpha = 0$** bo'lsa: Jarima yo'qoladi. Model o'sha eski "ochko'z", yodlab oluvchi oddiy regressiyaga aylanadi.
* Agar **$\alpha$ juda katta** bo'lsa: Jazo shunchalik kuchayib ketadiki, model barcha parametrlarni nolga yaqinlashtirib, oddiy to'g'ri chiziq bo'lib qoladi (Underfitting — hech narsani o'rgana olmaydi).
* Bizning vazifamiz — xatolik va jarima o'rtasidagi eng zo'r **oltin o'rtacha $\alpha$** qiymatini topish.

---

## 4. Oltin Qoida: Standartlashtirish (Scaling) nega majburiy?

Regulyarizatsiya modellarini ishlatishdan oldin bilish shart bo'lgan bitta temir qoida bor: **Barcha ustunlarni bir xil masshtabga keltirish shart (StandardScaler)!**

**Nega?**
Tasavvur qiling:
* $x_1$ — Uyning markazgacha masofasi (metrlarda: 5 000 m, 10 000 m).
* $x_2$ — Xonalar soni (donalarda: 1, 2, 3 dona).

Masofa raqamlari juda katta bo'lgani uchun, model uning oldiga mitti koeffitsiyent qo'yadi (masalan, $0.0001$). Xonalar soni kichik bo'lgani uchun uning oldiga katta koeffitsiyent qo'yadi (masalan, $10\,000$).

Agar biz masshtablamasdan jarima qo'llasak, algoritm koeffitsiyentning katta-kichikligiga qarab jazolaydi. Natijada xonalar sonini "katta jinoyatchi" deb o'ylab, uning vaznini asossiz ravishda ezib tashlaydi, masofaning vazniga esa deyarli teginmaydi!
Shuning uchun hamma ustunlarni o'rtacha qiymati 0, tarqoqligi 1 bo'lgan yagona o'lchovga keltirib, keyin regulyarizatsiya qilinadi.

---

## 5. Uchta Asosiy Qahramon: Ridge, Lasso va Elastic Net

Mashinali o'rganishda jarimani hisoblashning 3 xil asosiy usuli bor. Keling, ularni do'stona solishtiramiz.

```
+--------------------------------------------------------------------------+
|                     REGULYARIZATSIYA TURLARI                             |
+--------------------------+-----------------------+-----------------------+
|  Ridge (L2)              |  Lasso (L1)           |  Elastic Net          |
|  * Jarima: w² (kvadrat)  |  * Jarima: |w| (modul)|  * Jarima: L1 + L2    |
|  * Kichraytiradi,        |  * Keraksizini        |  * Ikkalasining eng   |
|    lekin 0 qilmaydi      |    butunlay 0 qiladi  |    yaxshi tomonlari   |
|  * Egizak ustunlarda zo'r|  * Ustunlarni saralaydi| * Katta ma'lumotlarda|
+--------------------------+-----------------------+-----------------------+
```

---

### A. Ridge Regression ($L_2$ regulyarizatsiya)

Ridge — bu vaznlarning **kvadratini** jazolash usuli.

#### Formulasi:
$$J(\theta) = \text{MSE} + \alpha \sum_{i=1}^{n} \theta_i^2$$

*(Bu yerda $\theta_i$ — modelning har bir ustunga bergan vazni).*

#### Real hayotdagi mohiyati:
Kvadrat funksiya katta sonlarni juda yomon ko'radi (masalan, $10^2 = 100$, lekin $1^2 = 1$). Shuning uchun Ridge katta vaznlarni qattiq ezib, kichraytiradi.
Lekin u hech qachon vaznni aynan **0.0** qilib o'chirib tashlamaydi! 50 ta ustun bo'lsa, 50 tasining ham vaznini saqlab qoladi, faqat juda mitti sonlarga aylantiradi (masalan, $0.001$, $0.0004$).

#### Qachon ishlatish kerak?
* Agar ma'lumotlaringizdagi ko'p ustunlar natijaga ozgina bo'lsa ham ta'sir qiladi deb hisoblasangiz.
* Agar sizda bir-birini takrorlovchi ustunlar bo'lsa (**Multicollinearity** — masalan, maydon kvadrat metrda va kvadrat futda). Ridge ularning ikkalasiga ham adolatli tarzda teng va kichik vazn taqsimlab beradi.

---

### B. Lasso Regression ($L_1$ regulyarizatsiya)

Lasso — bu vaznlarning **absolyut qiymatini (modulini)** jazolash usuli.

#### Formulasi:
$$J(\theta) = \text{MSE} + 2\alpha \sum_{i=1}^{n} |\theta_i|$$

#### Real hayotdagi mohiyati (Uning super-kuchi):
Lasso shunchaki vaznlarni kichraytirmaydi, balki keraksiz, ikkinchi darajali ustunlarning vaznini shartta **0.0** qilib tashlaydi!
Ya'ni u modelning ichida avtomatik ravishda **ustunlarni saralash (Feature Selection)** ishini bajaradi. 

Tasavvur qiling, sizda bemorning 500 ta genetik tahlil ko'rsatkichi bor. Lasso ulardan eng muhim 8 tasini qoldiradi, qolgan 492 tasining vaznini 0 qilib, axlatga tashlaydi. Natijada siz qaysi genlar kasallikka sabab bo'layotganini yaqqol ko'rasiz.

#### Qachon ishlatish kerak?
* Ustunlar juda ko'p bo'lsa va ularning aksariyati foydasiz yoki shovqin deb bilsangiz.
* Sizga tushunish oson bo'lgan, faqat bir nechta asosiy omillarga tayanadigan ixcham model kerak bo'lsa.

---

### C. Elastic Net (Gibrid usul)

Elastic Net — bu Ridge va Lassoning farzandi bo'lib, ikkala jarimani ma'lum nisbatda qo'shib ishlatadi.

#### Formulasi:
$$J(\theta) = \text{MSE} + r \cdot (\text{Lasso jarimasi}) + \frac{1-r}{2} \cdot (\text{Ridge jarimasi})$$

*(Bu yerda $r$ — aralashma nisbati. Agar $r=1$ bo'lsa — sof Lasso; $r=0$ bo'lsa — sof Ridge bo'ladi).*

#### Real hayotdagi mohiyati:
Lassoning bitta yomon odati bor: agar bir nechta o'zaro bog'liq ustunlar bo'lsa, u ulardan ixtiyoriy bittasini tanlab qolganlarini tashlab yuborishi mumkin. Shuningdek, agar ustunlar soni kuzatuvlar sonidan ko'p bo'lsa ($p > n$), Lasso dovdirab qoladi.
Elastic Net esa Ridge kabi barqaror ushlab turadi va Lasso kabi keraksizlarini tozalaydi.

#### Qachon ishlatish kerak?
* Ko'p hollarda oddiy Lassodan ko'ra Elastic Net yaxshiroq natija beradi. Ayniqsa ustunlar soni juda ko'p bo'lganda bu eng ishonchli tanlovdir.

---

## 6. Bonus: Early Stopping (Eng oson regulyarizatsiya)

Formulalarsiz, bepul ishlaydigan yana bir ajoyib usul bor — bu **Early Stopping (Barvaqt to'xtatish)**.

Model har bir o'qish qadamida (epoch) o'rganadi. O'rganish davomida:
1. O'quv to'plamidagi xatolik (Training error) tinimsiz pasayib boraveradi.
2. Test to'plamidagi xatolik (Validation error) esa ma'lum bir nuqtagacha pasayadi, keyin esa model yodlashga o'tib ketgani sababli yana **ko'tarila boshlaydi**.

Biz shunchaki modelni kuzatamiz: test xatoligi eng past nuqtasiga yetishi bilan mashg'ulotni darhol **to'xtatamiz**. Bu xuddi ovqat pishganda gazni o'chirishga o'xshaydi: ozgina kutsangiz pishmaydi, ko'p qoldirsangiz kuyib ketadi.

---

## 7. Amaliy Python Kodi (Scikit-Learn)

Keling, barchasini 10 qator kodda amalda ko'ramiz. 
Biz sun'iy ravishda 100 ta qatordan iborat ma'lumot yaratamiz. Unda 5 ta ustun bo'ladi, lekin natijaga faqat 1-ustun kuchli ta'sir qiladi, qolgan 4 tasi shunchaki bo'sh shovqin.

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso, ElasticNet, LinearRegression

# 1. Ma'lumot tayyorlaymiz
np.random.seed(42)
X = np.random.randn(100, 5) # 100 ta qator, 5 ta ustun
# Haqiqiy formula: y = 5*x0 + shovqin (faqat 0-ustun muhim!)
y = 5 * X[:, 0] + np.random.randn(100) * 0.5

# 2. Modellarni yaratamiz (StandardScaler bilan birga!)
models = {
    "Oddiy Regressiya": make_pipeline(StandardScaler(), LinearRegression()),
    "Ridge (L2)":      make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "Lasso (L1)":      make_pipeline(StandardScaler(), Lasso(alpha=0.5)),
    "Elastic Net":     make_pipeline(StandardScaler(), ElasticNet(alpha=0.5, l1_ratio=0.5))
}

# 3. Har bir modelni o'qitamiz va vaznlarini ko'ramiz
print(f"{'Model':<18} | {'x0 (muhim)':<10} | {'x1 (shovqin)':<12} | {'x2':<8} | {'x3':<8} | {'x4':<8}")
print("-" * 75)

for name, model in models.items():
    model.fit(X, y)
    # Model ichidagi koeffitsiyentlarni olamiz
    step_name = list(model.named_steps.keys())[-1]
    coefs = model.named_steps[step_name].coef_
    
    formatted_coefs = " | ".join([f"{c:8.3f}" for c in coefs])
    print(f"{name:<18} | {formatted_coefs}")
```

### Kod natijasida nima ko'rinadi?
1. **Oddiy Regressiya**: Shovqin ustunlarga ham qandaydir tasodifiy sonlar berib, ularni hisobga olib o'tiradi.
2. **Ridge**: Shovqin ustunlarning vaznini keskin kichraytiradi (masalan, $0.05$, $0.02$), lekin 0 qilmaydi.
3. **Lasso**: Mo''jiza! Muhim $x_0$ ga kerakli vaznni beradi, qolgan barcha shovqin ustunlarni roppa-rosa **0.000** qilib tashlaydi!
4. **Elastic Net**: Lasso kabi keraksizlarni qattiq bosadi va xavfsiz muvozanatni saqlaydi.

---

## 8. Xulosa va Tezkor Shpargalka (Qaysi birini tanlaymiz?)

Ertaga yangi loyiha boshlaganingizda ushbu qoidaga qarab model tanlang:

| Vaziyat | Qaysi birini ishlatamiz? | Nega? |
| :--- | :--- | :--- |
| **Boshlang'ich default tanlov** | **Ridge** | Aksariyat hollarda eng barqaror va xavfsiz natijani beradi. |
| **Ustunlar juda ko'p, faqat asosiylari kerak** | **Lasso** | Keraksiz ustunlarni avtomatik o'chiradi (Feature Selection). |
| **Ustunlar soni qatorlar sonidan ko'p ($p > n$)** | **Elastic Net** | Lasso beqaror bo'lib qoladigan joyda Elastic Net muammoni hal qiladi. |
| **Gradient Descent yoki Neyron tarmoqlarda** | **Early Stopping** | Hisoblash quvvatini tejaydi va model aynigan paytda to'xtatadi. |
| **Hech qanday regulyarizatsiyasiz oddiy regressiya** | **Deyarli hech qachon!** | Agar ma'lumot juda kam bo'lmasa, har doim ozgina bo'lsa ham regulyarizatsiya qo'shish tavsiya etiladi. |

---
*Ushbu qo'llanma mashinali o'rganishda Overfitting muammosini hal qilish uchun asosiy yo'riqnoma sifatida xizmat qiladi.*
