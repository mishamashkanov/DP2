from pathlib import Path
from textwrap import dedent

import nbformat as nbf


def md(source):
    return nbf.v4.new_markdown_cell(dedent(source).strip())


def code(source):
    return nbf.v4.new_code_cell(dedent(source).strip())


cells = [
    md('''
        # Лабораторная работа №8. Использование LLM для анализа табличных данных

        **Цель** — предложить новые признаки, сформулировать статистические гипотезы и составить отчёт по данным о покупках.

        **Среда** — Anaconda Jupyter Notebook, окружение `lab1_terminal`.
    '''),
    md('''
        ## 1. Данные и описательная статистика

        - [Customer Shopping Trends](https://www.kaggle.com/datasets/iamsouravbanerjee/customer-shopping-trends-dataset) — покупки с указанием товара, категории, возраста клиента, суммы и рейтинга.
        - [E-Commerce Customer Order](https://www.kaggle.com/datasets/akshayshirol/e-commerce-customer-order-dataset) — заказы с датой, категорией и подкатегорией товара, суммой, количеством единиц, сроком доставки и рейтингом.

        В CSV сохранены все строки источников и столбцы, нужные для анализа. Для каждого набора берём 100 случайных строк без повторов с `random_state=42`.
    '''),
    code('''
        import json
        import os
        import time
        from pathlib import Path

        import matplotlib.pyplot as plt
        import pandas as pd
        import requests
        from IPython.display import Markdown, display
        from scipy.stats import pearsonr

        data_dir = Path('data') if Path('data').is_dir() else Path('lab08/data')
        shopping = pd.read_csv(data_dir / 'shopping_trends.csv')
        orders = pd.read_csv(data_dir / 'ecommerce_orders.csv')
        orders['OrderDate'] = pd.to_datetime(orders['OrderDate'], format='%m/%d/%Y')

        datasets = {'Shopping Trends': shopping, 'E-Commerce Orders': orders}
        samples = {name: df.sample(n=100, random_state=42) for name, df in datasets.items()}
        correlations = {}

        for name, sample in samples.items():
            display(Markdown(f'**{name}** — {len(sample)} из {len(datasets[name])} строк'))
            display(sample.head(3))
            display(sample.describe().round(2))
            correlations[name] = sample.corr(numeric_only=True).round(3)
            display(correlations[name])
    '''),
    md('''
        ## 2. Работа с Mistral через API

        Модели передаются схемы таблиц, матрицы корреляций и агрегированные показатели в JSON. Сохранённые ответы получены от модели **Mistral Small 3.2** через [публичный API OVHcloud](https://www.ovhcloud.com/en/public-cloud/ai-endpoints/catalog/mistral-small-3-2-24b-instruct-2506/). Для запуска напрямую через Mistral AI можно задать переменную среды `MISTRAL_API_KEY` перед запуском Jupyter.
    '''),
    code('''
        api_key = os.getenv('MISTRAL_API_KEY')
        if api_key:
            base_url = 'https://api.mistral.ai/v1'
            model = 'mistral-small-latest'
            headers = {'Authorization': f'Bearer {api_key}'}
        else:
            base_url = 'https://oai.endpoints.kepler.ai.cloud.ovh.net/v1'
            model = 'Mistral-Small-3.2-24B-Instruct-2506'
            headers = {}


        def ask_mistral(prompt, data, json_response=False):
            payload = {
                'model': model,
                'messages': [{'role': 'user', 'content': prompt + '\\n' + json.dumps(data, ensure_ascii=False)}],
                'temperature': 0,
                'max_tokens': 1600,
            }
            if json_response:
                payload['response_format'] = {'type': 'json_object'}
            url = f'{base_url}/chat/completions'
            response = requests.post(url, headers=headers, json=payload, timeout=90)
            if response.status_code == 429:
                time.sleep(61)
                response = requests.post(url, headers=headers, json=payload, timeout=90)
            response.raise_for_status()
            content = response.json()['choices'][0]['message']['content']
            return json.loads(content) if json_response else content
    '''),
    md('''
        ### 2.1. Идеи для новых признаков
    '''),
    code('''
        feature_prompt = (
            'Для каждого набора предложи 3–5 простых производных признаков для анализа покупок. '
            'Используй только столбцы из переданной схемы. Для каждого кратко опиши расчёт и пользу. '
            'Если есть дата заказа, включи признак покупки в выходной. '
            'Если есть сумма покупки и категория, включи отношение суммы к среднему чеку категории. '
            'Верни JSON: ключи верхнего уровня — точные названия наборов, значения — списки объектов '
            'с полями name (название признака), calculation (расчёт) и use (польза). Ответь по-русски.'
        )

        schemas = {name: sample.dtypes.astype(str).to_dict() for name, sample in samples.items()}
        ideas = ask_mistral(feature_prompt, schemas, json_response=True)
        for name in samples:
            display(Markdown(f'**{name}**'))
            display(pd.DataFrame(ideas[name]).rename(columns={
                'name': 'Признак', 'calculation': 'Расчёт', 'use': 'Польза',
            }))
    '''),
    md('''
        Для Shopping Trends рассчитываем отношение суммы покупки к среднему чеку категории. Для E-Commerce Orders добавляем признак покупки в выходной (суббота или воскресенье).
    '''),
    code('''
        shopping_sample = samples['Shopping Trends']
        mean_check = shopping_sample.groupby('Category')['Purchase Amount (USD)'].transform('mean')
        shopping_features = shopping_sample.assign(Relative_Check=shopping_sample['Purchase Amount (USD)'] / mean_check)

        orders_sample = samples['E-Commerce Orders']
        orders_features = orders_sample.assign(Is_Weekend=orders_sample['OrderDate'].dt.dayofweek >= 5)

        display(shopping_features[['Category', 'Purchase Amount (USD)', 'Relative_Check']].head().round(2))
        display(orders_features[['OrderDate', 'Is_Weekend']].head())
    '''),
    md('''
        ### 2.2. Формулировка гипотез по корреляциям
    '''),
    code('''
        ratings = {'Shopping Trends': 'Review Rating', 'E-Commerce Orders': 'ReviewScore'}
        hypothesis_prompt = (
            'Матрицы корреляций Пирсона рассчитаны по 100 случайным покупкам в каждом наборе. '
            'Для каждого набора выбери один числовой столбец, отличный от rating, и предложи гипотезу '
            'о положительной или отрицательной линейной связи этого столбца с rating. '
            'Кратко опиши возможное объяснение для бизнеса и учти силу наблюдаемой связи. '
            'Не утверждай причинность. Верни JSON с точными названиями наборов в качестве ключей. '
            'Для каждого набора укажи объект с полями column (точное имя столбца), '
            'direction (positive или negative), hypothesis и explanation (последние два по-русски).'
        )

        correlation_data = {
            name: {'rating': ratings[name], 'correlations': matrix.to_dict()}
            for name, matrix in correlations.items()
        }
        hypotheses = ask_mistral(hypothesis_prompt, correlation_data, json_response=True)
        for name, hypothesis in hypotheses.items():
            display(Markdown(f"**{name}.** {hypothesis['hypothesis']}\\n\\n{hypothesis['explanation']}"))
    '''),
    md('''
        ### 2.3. Отчёт для руководства

        Средние рейтинги и пропуски считаем по 100 строкам каждого набора. Для Shopping Trends топ-3 — товары по числу покупок. В E-Commerce Orders доступны только подкатегории, поэтому считаем топ-3 подкатегорий по сумме `Quantity`.
    '''),
    code('''
        shopping_top = shopping_sample['Item Purchased'].value_counts().head(3).to_dict()
        orders_top = (
            orders_sample.groupby(['ProductCategory', 'ProductSubCategory'])['Quantity']
            .sum().nlargest(3)
        )
        reports = {
            'Shopping Trends': {
                'строк': len(shopping_sample),
                'средний рейтинг по категориям': shopping_sample.groupby('Category')['Review Rating'].mean().round(2).to_dict(),
                'топ-3 товара по числу покупок': shopping_top,
                'число пропусков': int(shopping_sample.isna().sum().sum()),
            },
            'E-Commerce Orders': {
                'строк': len(orders_sample),
                'средний рейтинг по категориям': orders_sample.groupby('ProductCategory')['ReviewScore'].mean().round(2).to_dict(),
                'топ-3 подкатегории по числу единиц': {
                    f'{category} / {subcategory}': int(quantity)
                    for (category, subcategory), quantity in orders_top.items()
                },
                'число пропусков': int(orders_sample.isna().sum().sum()),
            },
        }

        report_prompt = (
            'Составь короткий отчёт для руководства на русском в Markdown по этому JSON. '
            'Сделай отдельный раздел для каждого набора. Укажи размер выборки, категории с наибольшим '
            'и наименьшим средним рейтингом, топ-3 из JSON с количеством и число пропусков. '
            'Используй только переданные данные, сохрани названия категорий и товаров из JSON. '
            'Ответь без приветствий, выводов о причинах и советов.'
        )

        print(json.dumps(reports, ensure_ascii=False, indent=2))
        display(Markdown(ask_mistral(report_prompt, reports)))
    '''),
    md('''
        ## 3. Оценка работы LLM

        ### 3.1. Оценка предложенных признаков

        Оцениваем полезность для анализа покупок и реализуемость по шкале от 1 до 5. Оценка 5 соответствует высокой полезности или простому расчёту из доступных данных.
    '''),
    md('''
        ### 3.2. Проверка гипотез на полных наборах

        Используем односторонний тест корреляции Пирсона с уровнем значимости 0,05. Альтернативная гипотеза — связь в направлении, указанном моделью. В полной выборке есть и те 100 строк, на которых сформулирована гипотеза, поэтому проверка носит разведочный характер.
    '''),
    code('''
        directions = {'positive': 'greater', 'negative': 'less'}
        results = []
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')

        for ax, (name, df) in zip(axes, datasets.items()):
            hypothesis = hypotheses[name]
            predictor, rating = hypothesis['column'], ratings[name]
            pairs = df[[predictor, rating]].dropna()
            r, p = pearsonr(pairs[predictor], pairs[rating], alternative=directions[hypothesis['direction']])
            results.append({
                'Набор': name, 'Признак': predictor, 'Направление': hypothesis['direction'],
                'n': len(pairs), 'r на 100 строках': correlations[name].loc[predictor, rating],
                'r на полном наборе': round(r, 4), 'p': round(p, 4),
                'Гипотеза': 'подтвердилась' if p < 0.05 else 'не подтвердилась',
            })
            ax.scatter(pairs[predictor], pairs[rating], s=10, alpha=0.15)
            ax.set(title=name, xlabel=predictor, ylabel=rating)

        display(pd.DataFrame(results))
        plt.show()
    '''),
]

notebook = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name': 'Python (lab1_terminal)', 'language': 'python', 'name': 'lab1_terminal'},
})
nbf.write(notebook, Path(__file__).with_name('lab08_llm_analytics.ipynb'))
