# پروژه جامع: شبکه‌های عصبی و یادگیری عمیق
## Fashion-MNIST Classification

---

## ساختار پروژه

```
project/
├── phase1.py              # فاز ۱: MLP از صفر با NumPy
├── phase2.py   # فاز ۲: Dropout، BatchNorm، L2
├── phase3.py       # فاز ۳: مقایسه بهینه‌سازها
├── phase4.py            # فاز ۴: مدل نهایی + تحلیل
└── README.md
```

---

## نصب وابستگی‌ها

```bash
pip install torch torchvision numpy matplotlib scikit-learn
```

---

## اجرای هر فاز

### فاز ۱ — MLP از صفر (NumPy)
```bash
python phase1.py
```
**خروجی:** منحنی خطا (task1-2), نمودار gradient norm (task1-3, task1-4), دقت تست هر مدل

### فاز ۲ — منظم‌سازی (PyTorch)
```bash
python phase2.py
```
**خروجی:** task21_dropout.png, task22_batchnorm.png, task23_l2.png, task24_bias_variance.png

### فاز ۳ — بهینه‌سازها (PyTorch)
```bash
python phase3.py
```
**خروجی:** phase3_optimizers.png + جدول مقایسه در terminal

### فاز ۴ — مدل نهایی (PyTorch)
```bash
python phase4.py
```
**خروجی:** phase4_final_model.png, phase4_reduced_data.png + خلاصه نهایی

---

## تقسیم‌بندی داده

| Split | تعداد |
|-------|-------|
| Train | 50,000 |
| Validation | 10,000 |
| Test | 10,000 |


## نکات مهم

- فاز ۱ از **NumPy خالص** استفاده می‌کند (بدون autograd)
- فازهای ۲ تا ۴ از **PyTorch** استفاده می‌کنند
- seed ثابت (42) برای تکرارپذیری نتایج
