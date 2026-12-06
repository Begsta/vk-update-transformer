# vk-update-transformer — Исследование и модификация адаптера DoRA

Учебный исследовательский проект по параметро-эффективному дообучению (PEFT) трансформеров на основе метода **DoRA (Weight-Decomposed Low-Rank Adaptation)**. В репозитории собраны реализация DoRA с нуля на PyTorch, серия абляционных экспериментов по свойствам вектора масштаба и нормировки, а также архитектурное расширение **Mixture-of-DoRA (MoDoRA)** с маршрутизацией экспертов.

Основная экспериментальная база — классификация текстов новостей **AG News** (`fancyzhx/ag_news`, 4 класса) на предобученной модели **`distilbert/distilbert-base-uncased`** и контролируемые синтетические тесты на CPU.

---

## Команда и вклад участников

| Участник | Директория | Направление работы |
| --- | --- | --- |
| **Станислав Бегдаш** | [`Begdash/`](./Begdash) | Реализация `DoRALinear` с нуля на PyTorch (вариант с `detach()` нормы по §4.3), проверка градиентов и слияния весов (`to_linear()`), синтетика и полное дообучение DistilBERT на AG News |
| **Андрей Павлинич** | [`student_pavlinich/`](./student_pavlinich) | Исследование стратегий инициализации вектора масштаба $m$ (`norm`, `ones`, `random`, `constant=0.5`) на базе `peft` |
| **Сергей Кубанов** | [`student_kubanov/`](./student_kubanov) | Абляционный анализ DoRA vs LoRA на DistilBERT (AG News) и синтетических задачах: необходимость нормировки (`lora_scale`), альтернативные нормы (`L1`, `L2`, `L∞`, `RMS`), лог-параметризация `magnitude` ($m = m_0 e^{s}$, `dora_log`), отдельные lr и weight decay для `magnitude` (`mag_lr`, `mag_wd`), проверка корреляции ΔM/ΔD из статьи. |
| **Лука Чоботов** | [`chobotov-modora-deepseek/`](./chobotov-modora-deepseek) | Разработка векторизованного **Mixture-of-DoRA (MoDoRA)** (`naive`, `balanced_top2`, `deepseek` с shared-экспертом), сравнение точек встраивания (`q/v`, `qkvo`, `ffn`), оценка калибровки (`ECE`), adversarial-устойчивости, latency и `Expert Knock-out` |

---

## Теоретическая основа

В методе **DoRA** матрица весов линейного слоя $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ раскладывается на вектор масштаба (magnitude) $m \in \mathbb{R}^{d_{\text{out}} \times 1}$ и матрицу направлений, обновляемую низкоранговым произведением $BA$:

$$
V = W_0 + BA, \qquad
W_{\mathrm{DoRA}}[i, :] = m_i \frac{V[i, :]}{\lVert V[i, :] \rVert_2},
$$

где $W_0$ — замороженные предобученные веса, $A \in \mathbb{R}^{r \times d_{\text{in}}}$ и $B \in \mathbb{R}^{d_{\text{out}} \times r}$ — обучаемые матрицы ранга $r$, а нормирование выполняется по строкам (по одному значению $m_i$ на каждый выходной признак). При инициализации $B = 0$ и $m_i = \lVert W_0[i, :] \rVert_2$ поведение слоя на старте полностью совпадает с исходным линейным слоем, а после обучения адаптер может быть статически объединён с базовыми весами для инференса без накладных расходов.

---

## Структура репозитория

```text
vk-update-transformer/
├── README.md                          # Общее описание проекта, команды и результатов
├── .gitignore
├── Begdash/                           # Базовая реализация DoRA с нуля и веса модели
│   ├── dora_from_scratch.ipynb        # Ноутбук с реализацией, проверками и обучением на AG News
│   ├── config.json / tokenizer*.json  # Конфигурация и токенизатор экспортированной модели
│   └── model.safetensors              # Веса (хранятся через Git LFS)
├── student_pavlinich/                 # Эксперименты по инициализации вектора magnitude
│   ├── dora_magnitude_init.ipynb      # Ноутбук с экспериментами (peft + DistilBERT)
│   └── results/                       # Чекпоинты для стратегий norm, ones, random, constant
├── student_kubanov/                   # Абляции норм, нормировки и оптимизации magnitude
│   ├── dora_kubanov_final.ipynb       # Синтетика + AG News + анализ ΔM / ΔD
│   └── results/                       # Таблицы метрик (synthetic.csv, quick/, full/)
├── chobotov-modora-deepseek/          # Ансамблевый адаптер Mixture-of-DoRA (MoDoRA)
│   ├── README.md                      # Подробная документация по модулям MoDoRA
│   ├── modora.py                      # DoRALinear, векторизованный MoDoRALinear, aux_loss, knock-out
│   ├── metrics.py                     # Accuracy + 95% CI, ECE, adversarial-тест, latency, графики
│   ├── train.py                       # Пайплайн обучения (AdamW, cosine warmup, checkpointing)
│   ├── experiments.ipynb              # Полный прогон и разбор всех 6 конфигураций
│   ├── requirements.txt               # Зависимости модуля
│   └── results/                       # JSON-метрики, summary.csv и PNG-графики роутинга/knock-out
└── dora_from_scratch.ipynb, *.json, model.safetensors  # Дубли файлов Begdash/ в корне ветки
```

---

## Основные эксперименты и результаты

### 1. Базовая реализация DoRA с нуля (`Begdash/`)

- Реализован слой `DoRALinear` с отсечением градиента через знаменатель нормы (`detach()`, §4.3) и методом слияния весов `to_linear()` (расхождение на синтетике `0.00e+00`, логиты DistilBERT совпадают в пределах численной точности).
- Подключение к проекциям `q_lin` и `v_lin` модели `distilbert-base-uncased` даёт **750 340** обучаемых параметров (**1.12%** от исходной модели).
- Результат на полном официальном тесте AG News (`7 600` примеров, 2 эпохи): **Accuracy = 93.68%**, **Loss = 0.1848**.

### 2. Инициализация вектора масштаба $m$ (`student_pavlinich/`)

Сравнение 4 способов инициализации `lora_magnitude_vector` на подвыборке AG News (`2 000` примеров, 3 эпохи):

| Стратегия | Test Accuracy | Начальный Train Loss | Наблюдение |
| --- | :---: | :---: | --- |
| `norm` (из статьи) | `0.885` | `0.667` | Сохраняет исходные логиты на нулевом шаге |
| `ones` | `0.885` | `0.722` | Выходит на уровень базовой линии за время обучения |
| `random` (около `1.0`) | **`0.887`** | `0.717` | В пределах погрешности; шум не нарушает сходимость |
| `constant` (`0.5`) | `0.859` | `1.004` | Занижение масштаба в 2 раза ухудшает старт и итоговое качество |

### 3. Абляции норм, нормировки и обучения `magnitude` (`student_kubanov/`)

Серия экспериментов на синтетических матричных сдвигах и AG News (`2 000` train, `7 600` test, ранги `2` и `8`, подбор `lr` по валидации, усреднение по 3 сидам):

| Вариант | Test Accuracy (`rank 2 / rank 8`) |
| --- | :---: |
| `head_only` (только классификатор) | `88.10%` |
| `mag_only` (только длины, ~9k параметров) | `88.58%` |
| `lora` | `89.52% / 89.54%` |
| `dora` | `89.57% / 89.55%` |
| `lora_scale` (множитель без нормировки) | `89.54% / 89.55%` |
| `dora:mag_lr=10` / `dora_log:mag_lr=10` | `89.22 ± 0.63% / 89.67%` |
| `dora:norm=rms` | `88.99 ± 0.63% / 89.31%` |

**Основные выводы:**
- На `DistilBERT + AG News` методы `lora`, `dora` и `lora_scale` дают статистически неразличимую точность (~`89.5%`).
- Тип нормы (`L1`, `L2`, `L∞`, `RMS`) влияет преимущественно через масштаб и эффективную скорость обновления длин (при выравнивании `mag_lr` разница исчезает; слишком быстрое обновление при `rms` ухудшает результат).
- Отрицательная корреляция $\Delta M$–$\Delta D$, описанная в статье DoRA, в данном сетапе не воспроизвелась (`+0.44 / +0.54` у DoRA против `+0.76 / +0.89` у LoRA).

### 4. Mixture-of-DoRA / MoDoRA (`chobotov-modora-deepseek/`)

Замена одиночного адаптера DoRA ($r = 8$) на векторизованный ансамбль из 4 маршрутизируемых экспертов ($4 \times r = 2$, мягкий роутинг в `naive` и Top-2 в `balanced_top2`/`deepseek`) с опциональной балансировкой нагрузки и общим (`shared`) экспертом ($r = 4$) по мотивам DeepSeekMoE. Обучение на полном AG News (`118 000` train / `2 000` val / `7 600` test, 3 эпохи, AdamW, cosine schedule):

| Конфигурация | Обучаемых параметров | Test Accuracy (±95% CI) | Test Loss | ECE ↓ | Adversarial Acc | Latency p95 (мс) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_dora_attn` | `750 340` | `93.91% ± 0.54%` | `0.1774` | `0.0099` | **`70.82%`** | **`17.11`** |
| `naive_modora_attn` | `814 852` | **`94.17% ± 0.53%`** | `0.1759` | `0.0110` | `68.72%` | `30.24` |
| `balanced_top2_attn` | `814 852` | `93.68% ± 0.55%` | `0.1823` | `0.0109` | `67.45%` | `31.03` |
| `deepseek_modora_attn` | `897 808` | `94.07% ± 0.53%` | `0.1760` | **`0.0098`** | `69.39%` | `36.17` |
| `deepseek_modora_qkvo` | `1 201 948` | `94.03% ± 0.53%` | `0.1750` | `0.0121` | `69.34%` | `55.29` |
| `deepseek_modora_ffn` | `1 354 000` | `94.05% ± 0.53%` | **`0.1695`** | `0.0134` | `68.61%` | `78.01` |

**Основные выводы:**
- `naive_modora_attn` достигает лучшей точности (`94.17%`), а `deepseek_modora_attn` обеспечивает лучшую калибровку вероятностей (`ECE = 0.0098`) и лучшую устойчивость к предложениям-дистракторам среди MoDoRA-моделей (`69.39%`). Прирост над базой лежит в пределах 95% доверительного интервала.
- Симметричный старт DoRA ($B = 0$) предотвращает routing collapse даже без `load-balancing loss` (энтропия `0.9969`), а общий эксперт более чем вдвое снижает просадку точности при отключении одного из экспертов в тесте `Expert Knock-out`.
- Встраивание в `q_lin / v_lin` является оптимальным: расширение на `qkvo` и `ffn` увеличивает время обучения и задержку в `1.5–2.2×` без прироста точности.
- Подробные графики маршрутизации и тесты `Expert Knock-out` находятся в [`chobotov-modora-deepseek/results/`](./chobotov-modora-deepseek/results).

---

## Быстрый старт и воспроизведение

### Требования

- Python 3.10+
- PyTorch $\ge 2.2$ (для полного обучения на AG News рекомендуется GPU с CUDA)
- Библиотеки Hugging Face (`transformers`, `datasets`, а также `peft` для экспериментов в `student_pavlinich/`)
- [Git LFS](https://git-lfs.com/) (при необходимости скачать сохранённый `model.safetensors`)

### Установка зависимостей

```bash
git clone https://github.com/Begsta/vk-update-transformer.git
cd vk-update-transformer

# Базовые зависимости (на примере модуля chobotov-modora-deepseek)
pip install -r chobotov-modora-deepseek/requirements.txt

# Дополнительно для ноутбука student_pavlinich/
pip install peft
```

### Запуск экспериментов

- **DoRA с нуля:** откройте [`Begdash/dora_from_scratch.ipynb`](./Begdash/dora_from_scratch.ipynb) и выполните `Run All` (для быстрого прогона на CPU установите `QUICK_RUN = True`).
- **Инициализация `magnitude`:** откройте [`student_pavlinich/dora_magnitude_init.ipynb`](./student_pavlinich/dora_magnitude_init.ipynb).
- **Абляции норм и масштаба:** откройте [`student_kubanov/dora_kubanov_final.ipynb`](./student_kubanov/dora_kubanov_final.ipynb) (для пробного запуска используйте `QUICK = True`).
- **MoDoRA:** запустите самопроверку модулей или откройте [`chobotov-modora-deepseek/experiments.ipynb`](./chobotov-modora-deepseek/experiments.ipynb):

```bash
cd chobotov-modora-deepseek
python modora.py
```

---

## Источники и ссылки

- **Статья DoRA:** Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation* ([arXiv:2402.09353](https://arxiv.org/abs/2402.09353))
- **Базовая модель:** [`distilbert/distilbert-base-uncased`](https://huggingface.co/distilbert/distilbert-base-uncased)
- **Датасет:** [`fancyzhx/ag_news`](https://huggingface.co/datasets/fancyzhx/ag_news)
