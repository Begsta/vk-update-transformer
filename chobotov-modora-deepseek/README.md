# Mixture-of-DoRA (MoDoRA) для DistilBERT

Автор: Лука Чоботов

Модификация адаптера DoRA на задаче классификации новостей **AG News** (`distilbert-base-uncased`): замена одиночного адаптера ($r=8$) на векторизованный ансамбль маршрутизируемых DoRA-экспертов ($4 \times r=2$) с балансировкой нагрузки и общим (shared) экспертом ($r=4$) по мотивам DeepSeek-MoE.

## Структура папки

- `modora.py` — `DoRALinear`, векторизованный `MoDoRALinear` (конфигурации `naive`, `balanced_top2`, `deepseek`), инъекция в `attention` (`q/v`), `qkvo` и `ffn`, расчёт `aux_loss`, `get_param_groups` и режим Expert Knock-out.
- `metrics.py` — оценка Accuracy с 95% CI, калибровка вероятностей (ECE), генератор adversarial-примеров, сбор статистики роутинга, Expert Knock-out, профилирование latency и визуализация (тепловые карты + токеновый HTML).
- `train.py` — пайплайн обучения (3 эпохи, AdamW, cosine schedule с 6% warmup, gradient clipping, выбор лучшего чекпоинта по валидации).
- `experiments.ipynb` — полный прогон всех 6 конфигураций с таблицами, графиками и выводами.
- `results/` — сохранённые JSON-метрики, `summary.csv` и PNG-графики.
- `requirements.txt` — зависимости.

## Воспроизведение

```bash
pip install -r requirements.txt
python modora.py