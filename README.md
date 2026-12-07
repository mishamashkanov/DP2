#лабораторные работы

Репозиторий с лабораторными работами по курсу машинного обучения и анализа данных.
Каждая работа оформлена как блокнот Jupyter (`.ipynb`), сохранённый **вместе с результатами
вычислений и графиками** — то есть открывается для просмотра прямо на GitHub, без запуска.

## Среда выполнения

| Компонент | Значение |
|---|---|
| Дистрибутив | Anaconda Distribution (Anaconda3-2026.07-1, Windows x64) |
| Python | 3.12 |
| Основные библиотеки | `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `streamlit` |
| Локальная среда | Anaconda Jupyter Notebook (изолированные окружения conda) |
| Облачная среда | Google Colaboratory |

Работы выполняются преимущественно в **Anaconda Jupyter Notebook**; часть работ —
в **Google Colab** (такие блокноты помечены суффиксом `_colab`).

## Структура репозитория

```
.
├── README.md                     — описание проекта (этот файл)
├── .gitignore                    — исключения для Git
├── start-jupyter.bat             — запуск Jupyter Notebook в окружении проекта
│
├── lab01/                        — ЛР №1. Настройка среды и виртуальные окружения
│   ├── lab01_anaconda.ipynb      — части 1 и 3: Anaconda, окружения, эксперимент на данных
│   ├── lab01_colab.ipynb         — часть 2: Google Colab, аппаратные ускорители (GPU/TPU)
│   ├── make_report.py            — сборка отчёта .docx из блокнотов
│   ├── data/                     — наборы данных, использованные в работе
│   │   ├── iris.csv              — Fisher's Iris, 150 объектов
│   │   └── titanic.csv           — Titanic, 891 объект
│   ├── images/                   — скриншоты графического интерфейса
│   └── logs/                     — протоколы работы с conda в терминале
│       ├── conda_create_lab1_terminal.log
│       ├── conda_list_lab1_terminal.txt
│       └── conda_env_list.txt
│
├── lab02/                        — ЛР №2. Разведочный анализ данных (EDA)
│   ├── lab02_eda.ipynb           — EDA двух наборов данных: аудит, очистка, распределения, выбросы, корреляции
│   ├── app_streamlit.py          — доп. задание: интерактивный дашборд Streamlit (набор Adult)
│   └── data/                     — наборы данных, использованные в работе
│       ├── winequality-red.csv   — Wine Quality (red), 1599 объектов, UCI
│       └── adult.csv             — Adult (Census Income), 32561 объект, UCI
│
├── lab03/                        — ЛР №3. Линейная регрессия
│   ├── lab03_linear_regression.ipynb — парная и множественная регрессия, эксперименты с признаками, метрики
│   ├── advertising_model.joblib  — обученная модель (Advertising, эксперимент В), создаётся блокнотом
│   ├── app_streamlit.py          — доп. задание: симулятор прогноза продаж на Streamlit
│   └── data/                     — наборы данных, использованные в работе
│       ├── Salary_Data.csv       — Salary Data, 30 объектов (стаж → зарплата)
│       └── Advertising.csv       — Advertising (ISLR), 200 объектов (реклама → продажи)
│
├── lab04/                        — ЛР №4. Сравнительный анализ алгоритмов классификации
│   ├── lab04_classification.ipynb — kNN, Decision Tree, SVM, MLP: GridSearchCV, метрики, сравнение
│   ├── models.joblib             — лучшие модели и выборки, создаётся блокнотом
│   ├── app_streamlit.py          — доп. задание: интерактивный выбор классификатора и гиперпараметров
│   └── data/                     — наборы данных, использованные в работе
│       ├── breast_cancer.csv     — Breast Cancer Wisconsin (Diagnostic), 569 объектов
│       └── Telco-Customer-Churn.csv — Telco Customer Churn (IBM), 7043 объекта
│
├── lab05/                        — ЛР №5. Ансамблевые методы классификации
│   └── lab05_ensembles.ipynb     — случайный лес, XGBoost, LightGBM, стэкинг и сравнение с ЛР №4
│
├── lab06/                        — ЛР №6. Методы автоматической кластеризации данных
│   └── lab06_clustering.ipynb    — K-Means, DBSCAN и метод Уорда на Wine и Digits
│
├── lab07/                        — ЛР №7. Методы снижения размерности данных
│   ├── lab07_dimensionality_reduction.ipynb — PCA, t-SNE, UMAP и сравнение SVM
│   └── data/                     — Image Segmentation и Ionosphere из UCI
│
└── lab08/                        — ЛР №8. Анализ табличных данных с Mistral
    ├── lab08_llm_analytics.ipynb — признаки, гипотезы и Markdown-отчёт
    └── data/                     — два набора покупок с Kaggle
```

Единый принцип организации: **одна лабораторная работа — один каталог** `labNN/`,
внутри которого лежат блокноты, использованные наборы данных (`data/`), вспомогательные
изображения (`images/`) и текстовые протоколы (`logs/`).

## Лабораторные работы

### ЛР №1. Настройка среды разработки и управление виртуальными окружениями

**Цель:** освоение развёртывания изолированных сред разработки, управления пакетами через
графический интерфейс и терминал в Anaconda и Google Colaboratory, первичный аудит
аппаратных ресурсов.

| Часть | Содержание | Блокнот |
|---|---|---|
| 1 | Установка Anaconda; создание и активация окружений через GUI (Navigator) и терминал (`conda create` / `conda activate`); установка библиотек обоими способами; программный аудит версий; полный список пакетов | [`lab01/lab01_anaconda.ipynb`](lab01/lab01_anaconda.ipynb) |
| 2 | Google Colab: проверка предустановленных пакетов, `!pip install`, переключение вычислителей CPU/GPU/TPU, вывод сведений об оборудовании (`nvidia-smi`, `torch.cuda`, `jax`, `torch_xla`) | [`lab01/lab01_colab.ipynb`](lab01/lab01_colab.ipynb) |
| 3 | Экспериментальная проверка окружения на двух наборах данных: загрузка через `pandas` и построение графиков | [`lab01/lab01_anaconda.ipynb`](lab01/lab01_anaconda.ipynb) |

**Использованные наборы данных:** Fisher's Iris (150 объектов, 4 числовых признака,
3 класса) и Titanic (891 объект, смешанные типы признаков, пропущенные значения).

**Созданные виртуальные окружения:**

| Окружение | Способ создания | Назначение |
|---|---|---|
| `lab1_gui` | Anaconda Navigator (графический интерфейс) | демонстрация работы с окружениями через GUI |
| `lab1_terminal` | Anaconda Prompt, `conda create` | окружение, в котором выполнен блокнот работы |

### ЛР №2. Разведочный анализ данных

**Цель:** изучение основных методов разведочного анализа данных, выявление скрытых
закономерностей, поиск аномалий, визуализация распределений признаков и подготовка данных
к последующему моделированию.

**Среда:** Anaconda Jupyter Notebook, окружение `lab1_terminal`.

| Часть | Содержание | Файл |
|---|---|---|
| 1 | Подбор двух новых наборов данных (UCI): числовой Wine Quality и смешанный Adult с категориальными признаками | [`lab02/lab02_eda.ipynb`](lab02/lab02_eda.ipynb) |
| 2 | Для каждого набора: первичный аудит (`head`/`tail`, размерность, `.info()`, проверка типов); описательные статистики; обработка пропусков и дубликатов; гистограммы, KDE, violinplot, boxplot; выбросы по правилу IQR; матрица корреляции и heatmap; scatterplot и pairplot; выводы | [`lab02/lab02_eda.ipynb`](lab02/lab02_eda.ipynb) |
| 3 | Доп. задание: дашборд Streamlit для набора Adult — выбор способа очистки, фильтры, выбор признака и типа графика, динамические таблицы | [`lab02/app_streamlit.py`](lab02/app_streamlit.py) |

**Использованные наборы данных:**

| Набор | Объектов × признаков | Особенности | Результаты очистки |
|---|---|---|---|
| [Wine Quality (red)](https://archive.ics.uci.edu/dataset/186/wine+quality) | 1599 × 12 | все признаки числовые, целевой `quality` — порядковый (3…8) | пропусков нет; удалено 240 дубликатов |
| [Adult (Census Income)](https://archive.ics.uci.edu/dataset/2/adult) | 32561 × 15 | 9 категориальных признаков, пропуски закодированы `?` | пропуски заполнены модой; удалено 24 дубликата |

Запуск дашборда:

```bat
conda activate lab1_terminal
cd lab02
streamlit run app_streamlit.py
```

### ЛР №3. Линейная регрессия

**Цель:** изучение математических основ и практическое применение моделей парной и
множественной линейной регрессии (`scikit-learn`), оценка качества моделей метриками
эффективности, эксперименты с различными комбинациями признаков.

**Среда:** Anaconda Jupyter Notebook, окружение `lab1_terminal`.

| Часть | Содержание | Файл |
|---|---|---|
| 1 | Подбор двух новых наборов данных: Salary Data (парная регрессия) и Advertising (множественная) | [`lab03/lab03_linear_regression.ipynb`](lab03/lab03_linear_regression.ipynb) |
| 2 | Аудит данных; `train_test_split` 80/20; `LinearRegression`: парная модель (slope, intercept, линия регрессии) и эксперименты А (`TV`), Б (`TV + radio`), В (`TV + radio + newspaper`); MAE, MSE, R² на тесте; сравнительная таблица | [`lab03/lab03_linear_regression.ipynb`](lab03/lab03_linear_regression.ipynb) |
| 3 | Доп. задание: Streamlit-симулятор — ползунки бюджетов, модель из `joblib`, мгновенный прогноз продаж и обновляемый график | [`lab03/app_streamlit.py`](lab03/app_streamlit.py) |

**Результаты на тестовой выборке:**

| Модель | MAE | MSE | R² |
|---|---|---|---|
| Salary: `YearsExperience` | 6286.45 | 4.98·10⁷ | 0.902 |
| Advertising А: `TV` | 2.444 | 10.205 | 0.677 |
| Advertising Б: `TV + radio` | 1.444 | 3.138 | 0.901 |
| Advertising В: `TV + radio + newspaper` | 1.461 | 3.174 | 0.899 |

Запуск симулятора (после выполнения блокнота, который сохраняет модель):

```bat
conda activate lab1_terminal
cd lab03
streamlit run app_streamlit.py
```

### ЛР №4. Сравнительный анализ алгоритмов классификации

**Цель:** практическое освоение методов машинного обучения для решения задач классификации,
изучение метрик оценки качества классификаторов, исследование влияния гиперпараметров
на точность моделей, применение интерактивной визуализации.

**Среда:** Anaconda Jupyter Notebook, окружение `lab1_terminal`.

| Часть | Содержание | Файл |
|---|---|---|
| 1 | Два новых набора данных: Breast Cancer Wisconsin и Telco Customer Churn; постановка бизнес- и математической задачи; предобработка (заполнение пропусков, `OneHotEncoder`, `StandardScaler` в `Pipeline`); стратифицированное разбиение 80/20 | [`lab04/lab04_classification.ipynb`](lab04/lab04_classification.ipynb) |
| 2 | kNN, Decision Tree, SVM, MLP; подбор гиперпараметров `GridSearchCV` (5-fold stratified CV, F1-macro); лучшие комбинации параметров | [`lab04/lab04_classification.ipynb`](lab04/lab04_classification.ipynb) |
| 3 | Матрицы неточностей, classification report, сводные таблицы метрик для каждого набора | [`lab04/lab04_classification.ipynb`](lab04/lab04_classification.ipynb) |
| 4 | Доп. задание: Streamlit-приложение — выбор набора и классификатора, изменение гиперпараметров, обновляемые матрица неточностей и метрики | [`lab04/app_streamlit.py`](lab04/app_streamlit.py) |

**Результаты на тестовой выборке (F1 — macro):**

| Модель | Breast Cancer: Accuracy | Breast Cancer: F1 | Telco Churn: Accuracy | Telco Churn: F1 |
|---|---|---|---|---|
| kNN | 0.965 | 0.962 | 0.780 | 0.715 |
| Decision Tree | 0.930 | 0.921 | 0.798 | 0.732 |
| SVM | 0.974 | 0.971 | 0.788 | 0.715 |
| MLP | 0.982 | 0.981 | 0.803 | 0.723 |

Запуск приложения (после выполнения блокнота, который сохраняет модели):

```bat
conda activate lab1_terminal
cd lab04
streamlit run app_streamlit.py
```

### ЛР №5. Ансамблевые методы классификации

[Блокнот ЛР №5](lab05/lab05_ensembles.ipynb) использует пайплайны, обученные модели
и разбиения Breast Cancer и Telco Churn из `lab04/models.joblib`. В блокноте сохранены
результаты подбора параметров XGBoost и LightGBM, матрицы неточностей и отчёты
для четырёх ансамблей, а также таблица сравнения с моделями ЛР №4.

Для запуска в Anaconda Jupyter Notebook установите библиотеки в окружение проекта.

```bat
conda activate lab1_terminal
python -m pip install xgboost-cpu lightgbm
```

### ЛР №6. Методы автоматической кластеризации данных

В [блокноте ЛР №6](lab06/lab06_clustering.ipynb) сохранены результаты K-Means, DBSCAN
и агломеративной кластеризации на наборах Wine и Digits из scikit-learn. Включены графики
метода «локтя», подбор параметров DBSCAN, диаграммы рассеяния в проекции PCA, дендрограммы и таблицы
метрик. Среда — Anaconda Jupyter Notebook, окружение `lab1_terminal`.

### ЛР №7. Методы снижения размерности данных

В [блокноте ЛР №7](lab07/lab07_dimensionality_reduction.ipynb) сохранены графики объяснённой
дисперсии PCA, двумерные проекции PCA, t-SNE и UMAP на двух наборах и таблица сравнения
F1-macro и времени обучения SVM до и после PCA. Для запуска в окружении `lab1_terminal`
нужен пакет `umap-learn` (`python -m pip install umap-learn==0.6.0`).

### ЛР №8. Анализ табличных данных с Mistral

В [блокноте ЛР №8](lab08/lab08_llm_analytics.ipynb) сохранены статистика по 100 строкам каждого
датасета, ответы Mistral, оценка предложенных признаков и проверка гипотез на полных выборках.
Для повторного запуска нужен доступ к API из Jupyter.

## Воспроизведение окружения

Создание окружения со всеми необходимыми пакетами:

```bat
conda create -n lab1_terminal python=3.12 numpy pandas matplotlib seaborn scikit-learn jupyter notebook ipykernel -y
conda activate lab1_terminal
python -m ipykernel install --user --name lab1_terminal --display-name "Python (lab1_terminal)"

:: для дополнительных заданий ЛР №2–4 (Streamlit)
conda install streamlit -y
```

Запуск Jupyter Notebook в каталоге репозитория — файл `start-jupyter.bat`
(либо вручную: `conda activate lab1_terminal && jupyter notebook`).

Блокноты с суффиксом `_colab` открываются в Google Colaboratory:
**File → Upload notebook** либо напрямую с GitHub через
**File → Open notebook → GitHub**.

## Отчёт для защиты

Отчёт в формате `.docx` собирается из блокнотов автоматически — текст, код, вывод ячеек
и графики берутся из выполненных блокнотов, скриншоты подхватываются из каталога `images/`:

```bat
cd lab01
python make_report.py
```

Скрипту нужен пакет `python-docx` (`pip install python-docx`). Готовые `Отчет_*.docx`
и `.pdf` в репозиторий не добавляются: они полностью воспроизводятся из блокнотов.
