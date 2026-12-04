import math
from datetime import date
import tkinter as tk
from tkinter import ttk, messagebox
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from matplotlib.ticker import MaxNLocator

from models.lasso.training import (
    DATASETS, NUMERIC, dataset_features, load_data, train_lasso,
)
from PlotPanel import PlotPanel


LABELS = {
    'area_m2': 'Powierzchnia [m²]',
    'rooms': 'Liczba pokoi',
    'build_year': 'Rok budowy',
    'centre_distance_km': 'Odległość od centrum [km]',
    'city': 'Miasto',
    'suburb': 'Dzielnica',
    'property_type': 'Typ nieruchomości',
}


# Zakresy zgodne z czyszczeniem danych w csv_to_db.py.
PREDICTION_LIMITS = {
    'area_m2': (10, 2000),
    'rooms': (1, 20),
    'build_year': (1800, date.today().year),
    'centre_distance_km': (0, 100),
}


def format_metric(name, value, currency):
    if name == 'R²':
        return f'{value:.4f}'
    return f'{value:,.2f}'.replace(',', ' ') + f' {currency}'


class LassoTab(ttk.Frame):

    def __init__(self, parent, connection):
        super().__init__(parent, padding=10)
        self.connection = connection
        self.result = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.poll_id = None

        self.dataset = tk.StringVar(value='Melbourne')
        self.scaling = tk.StringVar(value='Z-score')
        self.alpha = tk.StringVar(value='0.01')
        self.iterations = tk.StringVar(value='100')
        self.tolerance = tk.StringVar(value='0.0001')
        self.metric = tk.StringVar(value='MAE')
        self.status = tk.StringVar(value='Wybierz cechy i rozpocznij uczenie.')
        self.feature_vars = {}
        self.prediction_vars = {}

        self.build_controls()
        self.build_results()
        self.update_features()

    def build_controls(self):
        self.controls = ttk.LabelFrame(self, text='Parametry uczenia', padding=10)
        self.controls.pack(side='left', fill='y', padx=(0, 10))

        ttk.Label(self.controls, text='Zbiór danych:').pack(anchor='w')
        self.dataset_box = ttk.Combobox(
            self.controls, textvariable=self.dataset,
            values=tuple(DATASETS), state='readonly',
        )
        self.dataset_box.pack(fill='x')
        self.dataset_box.bind('<<ComboboxSelected>>', self.change_dataset)

        self.features_box = ttk.LabelFrame(self.controls, text='Cechy wejściowe', padding=5)
        self.features_box.pack(fill='x', pady=8)

        ttk.Label(self.controls, text='Skalowanie cech liczbowych').pack(anchor='w')
        ttk.Combobox(
            self.controls, textvariable=self.scaling,
            values=('Z-score', 'Min-Max', 'Brak'), state='readonly',
        ).pack(fill='x')

        for label, var in [
            ('Alpha', self.alpha),
            ('Maks. liczba iteracji', self.iterations),
            ('Tolerancja', self.tolerance),
        ]:
            ttk.Label(self.controls, text=label).pack(anchor='w', pady=(8, 0))
            ttk.Entry(self.controls, textvariable=var).pack(fill='x')

        ttk.Label(
            self.controls,
            text='Podział: 70% / 20% / 10%\n'
                 'Tylko rekordy bez uzupełnień liczbowych.\n'
                 'Cena standaryzowana podczas uczenia.',
            wraplength=250,
        ).pack(anchor='w', pady=10)

        self.start = ttk.Button(self.controls, text='Rozpocznij uczenie', command=self.start_training)
        self.start.pack(fill='x')
        self.progress = ttk.Progressbar(self.controls, mode='indeterminate')
        self.progress.pack(fill='x', pady=6)
        ttk.Label(self.controls, textvariable=self.status, wraplength=250).pack(anchor='w')

    def update_features(self):
        previous = {name: var.get() for name, var in self.feature_vars.items()}
        for widget in self.features_box.winfo_children():
            widget.destroy()
        self.feature_vars = {}

        for feature in dataset_features(self.dataset.get()):
            var = tk.BooleanVar(value=previous.get(feature, True))
            self.feature_vars[feature] = var
            ttk.Checkbutton(self.features_box, text=LABELS[feature], variable=var).pack(anchor='w')

    def change_dataset(self, event=None):
        self.update_features()
        self.clear_results()
        self.status.set('Zmieniono zbiór. Rozpocznij uczenie.')

    def build_results(self):
        # Prawy panel: Canvas i pionowy pasek przewijania.
        outer = ttk.Frame(self)
        outer.pack(side='left', fill='both', expand=True)

        self.canvas = tk.Canvas(outer, highlightthickness=0, borderwidth=0)
        self.scrollbar = ttk.Scrollbar(outer, orient='vertical', command=self.canvas.yview)
        self.scrollbar.pack(side='right', fill='y')
        self.canvas.pack(side='left', fill='both', expand=True)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.right = ttk.Frame(self.canvas, padding=(0, 0, 8, 8))
        self.right_id = self.canvas.create_window((0, 0), window=self.right, anchor='nw')
        self.right.bind('<Configure>', self.update_scrollregion)
        self.canvas.bind('<Configure>', self.resize_right)

        bar = ttk.Frame(self.right)
        bar.pack(fill='x')
        ttk.Label(bar, text='Metryka wykresu:').pack(side='left')
        choice = ttk.Combobox(
            bar, textvariable=self.metric, values=('MAE', 'RMSE', 'R²'),
            state='readonly', width=10,
        )
        choice.pack(side='left', padx=5)
        choice.bind('<<ComboboxSelected>>', self.draw_history)

        self.plot = self.create_plot(self.right, 380)
        self.summary = ttk.Label(self.right, text='', justify='left')
        self.summary.pack(anchor='w', pady=8)

        coefficients = ttk.LabelFrame(
            self.right, text='Automatyczna selekcja cech – współczynniki Lasso', padding=5,
        )
        coefficients.pack(fill='x', pady=(0, 10))
        self.selected_label = ttk.Label(coefficients, text='')
        self.selected_label.pack(anchor='w')
        table = ttk.Frame(coefficients)
        table.pack(fill='x')
        self.tree = ttk.Treeview(table, columns=('name', 'coef', 'selected'), show='headings', height=6)
        for key, title, width in [
            ('name', 'Cecha po kodowaniu', 300),
            ('coef', 'Współczynnik', 130),
            ('selected', 'Wybrana', 90),
        ]:
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, minwidth=40)
        scroll = ttk.Scrollbar(table, orient='vertical', command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        self.tree.pack(fill='x', expand=True)

        test_box = ttk.LabelFrame(self.right, text='Testowanie modelu', padding=8)
        test_box.pack(fill='x', pady=(0, 10))
        self.test_summary = ttk.Label(test_box, text='Najpierw naucz model.', justify='left')
        self.test_summary.pack(anchor='w', pady=5)
        self.test_plot = self.create_plot(test_box, 660)

        prediction_box = ttk.LabelFrame(self.right, text='Predykcja ceny nowej nieruchomości', padding=8)
        prediction_box.pack(fill='x')
        self.prediction_fields = ttk.Frame(prediction_box)
        self.prediction_fields.pack(fill='x')
        self.predict_button = ttk.Button(
            prediction_box, text='Przewiduj cenę', command=self.predict_price, state='disabled',
        )
        self.predict_button.pack(anchor='w', pady=8)
        self.prediction_label = ttk.Label(prediction_box, text='Najpierw naucz model.', justify='left')
        self.prediction_label.pack(anchor='w')

        # Własny bindtag: kółko działa tylko w prawym panelu tej zakładki.
        self.wheel_tag = f'LassoScroll_{id(self)}'
        self.bind_class(self.wheel_tag, '<MouseWheel>', self.scroll_right)
        self.bind_class(self.wheel_tag, '<Button-4>', self.scroll_right)
        self.bind_class(self.wheel_tag, '<Button-5>', self.scroll_right)
        self.bind_wheel(self.canvas)
        self.bind_wheel(self.scrollbar)

    def create_plot(self, parent, height):
        # Stała wysokość wykresu, aby na małym ekranie nie był ściskany.
        holder = ttk.Frame(parent, height=height)
        holder.pack(fill='x', pady=4)
        holder.pack_propagate(False)
        plot = PlotPanel(holder)
        plot.pack(fill='both', expand=True)
        return plot

    def update_scrollregion(self, event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox('all'))

    def resize_right(self, event):
        self.canvas.itemconfigure(self.right_id, width=event.width)
        self.update_scrollregion()

    def bind_wheel(self, widget):
        # Tabela i rozwijane listy zachowują własne przewijanie.
        if not isinstance(widget, (ttk.Treeview, ttk.Combobox)):
            tags = widget.bindtags()
            if self.wheel_tag not in tags:
                widget.bindtags((self.wheel_tag, *tags))
        for child in widget.winfo_children():
            self.bind_wheel(child)

    def scroll_right(self, event):
        if getattr(event, 'num', None) == 4:
            steps = -1
        elif getattr(event, 'num', None) == 5:
            steps = 1
        else:
            delta = event.delta
            if not delta:
                return
            steps = -int(delta / 120) if abs(delta) >= 120 else (-1 if delta > 0 else 1)
        self.canvas.yview_scroll(steps, 'units')
        return 'break'

    def clear_results(self):
        self.result = None
        self.summary.configure(text='')
        self.selected_label.configure(text='')
        self.tree.delete(*self.tree.get_children())
        self.plot.reset()
        self.plot.draw()
        self.test_plot.reset()
        self.test_plot.draw()
        self.test_summary.configure(text='Najpierw naucz model.')
        self.predict_button.configure(state='disabled')
        self.prediction_label.configure(text='Najpierw naucz model.')
        for widget in self.prediction_fields.winfo_children():
            widget.destroy()
        self.prediction_vars = {}
        self.canvas.yview_moveto(0)

    def start_training(self):
        try:
            dataset = self.dataset.get()
            features = [f for f, var in self.feature_vars.items() if var.get()]
            params = dict(
                alpha=float(self.alpha.get().replace(',', '.')),
                max_iter=int(self.iterations.get()),
                tol=float(self.tolerance.get().replace(',', '.')),
                scaling=self.scaling.get(),
                dataset=dataset,
            )
            frame = load_data(self.connection, features, dataset)
        except Exception as exc:
            messagebox.showerror('Błąd', str(exc), parent=self)
            return

        self.clear_results()
        self.start.configure(state='disabled')
        self.dataset_box.configure(state='disabled')
        self.progress.start(15)
        self.status.set('Trwa uczenie...')
        self.future = self.executor.submit(train_lasso, frame, features, **params)
        self.poll_id = self.after(100, self.poll)

    def poll(self):
        self.poll_id = None
        if not self.future.done():
            self.poll_id = self.after(100, self.poll)
            return

        self.progress.stop()
        self.progress.configure(value=0)
        self.start.configure(state='normal')
        self.dataset_box.configure(state='readonly')
        try:
            self.result = self.future.result()
        except Exception as exc:
            self.status.set('Uczenie nie powiodło się.')
            messagebox.showerror('Błąd uczenia', str(exc), parent=self)
            return

        r = self.result
        currency = DATASETS[r.dataset]['currency']
        reason = 'Osiągnięto zbieżność.' if r.converged else 'Osiągnięto limit iteracji.'
        self.status.set(f'Zakończono: {len(r.history)} iteracji. {reason}\nCzas: {r.elapsed:.3f} s')
        lines = [
            f'{r.dataset} | Uczące: {r.counts[0]} | Walidacyjne: {r.counts[1]} | Testowe: {r.counts[2]}',
            f'Czas uczenia i obliczania metryk: {r.elapsed:.3f} s',
        ]
        for name in r.train:
            train = format_metric(name, r.train[name], currency)
            val = format_metric(name, r.validation[name], currency)
            lines.append(f'{name}: uczenie {train} | walidacja {val}')
        self.training_summary = '\n'.join(lines)
        self.summary.configure(
            text=self.training_summary
        )

        selected = sum(coef != 0 for _, coef in r.coefficients)
        self.selected_label.configure(text=f'Wybrane cechy po kodowaniu: {selected} / {len(r.coefficients)}')
        for name, coef in r.coefficients:
            self.tree.insert('', 'end', values=(name, f'{coef:.6g}', 'Tak' if coef != 0 else 'Nie'))
        self.draw_history()
        self.test_model()
        self.build_prediction_fields()

    def draw_history(self, event=None):
        if self.result is None:
            return
        r = self.result
        ax = self.plot.reset()
        metric = self.metric.get()
        currency = DATASETS[r.dataset]['currency']
        for key, label in [('train', 'Uczenie'), ('validation', 'Walidacja')]:
            ax.plot(
                [v['iteration'] for v in r.history],
                [v[key][metric] for v in r.history],
                marker='.' if len(r.history) < 30 else None,
                label=label,
            )
        ax.set_xlabel('Iteracja')
        ax.set_ylabel(metric + (f' [{currency}]' if metric != 'R²' else ''))
        ax.set_title(f'Przebieg uczenia Lasso – {r.dataset}')
        ax.legend()
        ax.grid(alpha=0.2)
        self.plot.draw()

    def test_model(self):
        if self.result is None:
            return
        r = self.result
        try:
            scores, predicted = r.test()
        except Exception as exc:
            self.test_summary.configure(text='Testowanie nie powiodło się.')
            self.summary.configure(text=self.training_summary + '\nTestowanie nie powiodło się.')
            messagebox.showerror('Błąd testowania', str(exc), parent=self)
            return

        currency = DATASETS[r.dataset]['currency']
        actual = r.y_test.to_numpy()
        lines = [f'{r.dataset} | Rekordy testowe: {len(actual)}']
        for name, value in scores.items():
            lines.append(f'{name}: {format_metric(name, value, currency)}')
        self.test_summary.configure(text='\n'.join(lines))
        test_metrics = ' | '.join(
            f'{name}: {format_metric(name, value, currency)}'
            for name, value in scores.items()
        )
        self.summary.configure(
            text=self.training_summary + '\n\nTestowanie: ' + test_metrics
        )

        # Wykresy w tysiącach waluty, aby skrócić etykiety osi.
        actual_k = actual / 1000
        predicted_k = predicted / 1000

        figure = self.test_plot.figure
        figure.clear()
        ax1, ax2 = figure.subplots(2, 1)

        low = min(actual_k.min(), predicted_k.min())
        high = max(actual_k.max(), predicted_k.max())
        ax1.scatter(actual_k, predicted_k, s=12, alpha=0.45, label='Predykcje')
        ax1.plot([low, high], [low, high], '--', label='Idealna predykcja')
        ax1.set_title('Ceny rzeczywiste i przewidywane')
        ax1.set_xlabel(f'Cena rzeczywista [tys. {currency}]')
        ax1.set_ylabel(f'Cena przewidywana [tys. {currency}]')
        ax1.legend(fontsize=8)

        ax2.scatter(predicted_k, actual_k - predicted_k, s=12, alpha=0.45)
        ax2.axhline(0, linestyle='--', color='gray')
        ax2.set_title('Błędy predykcji (reszty)')
        ax2.set_xlabel(f'Cena przewidywana [tys. {currency}]')
        ax2.set_ylabel(f'Błąd [tys. {currency}]')

        for ax in (ax1, ax2):
            ax.grid(alpha=0.2)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.ticklabel_format(style='plain', axis='both', useOffset=False)
            ax.tick_params(axis='both', labelsize=9)

        self.test_plot.draw()

    def build_prediction_fields(self):
        r = self.result
        categories = r.categories()
        for i, feature in enumerate(r.features):
            var = tk.StringVar()
            self.prediction_vars[feature] = var
            ttk.Label(self.prediction_fields, text=LABELS[feature]).grid(
                row=i, column=0, sticky='w', padx=(0, 12), pady=3,
            )
            if feature in categories:
                values = tuple(str(v) for v in categories[feature])
                entry = ttk.Combobox(self.prediction_fields, textvariable=var, values=values, state='readonly')
            else:
                entry = ttk.Entry(self.prediction_fields, textvariable=var)
            entry.grid(row=i, column=1, sticky='ew', pady=3)
        self.prediction_fields.columnconfigure(1, weight=1)
        self.bind_wheel(self.prediction_fields)
        self.predict_button.configure(state='normal')
        self.prediction_label.configure(text=f'Wprowadź cechy nieruchomości – {r.dataset}.')

    def validate_prediction(self):
        data = {}
        categories = self.result.categories()

        for feature in self.result.features:
            label = LABELS[feature]
            value = self.prediction_vars[feature].get().strip()

            if not value:
                raise ValueError(f'Uzupełnij pole: {label}.')

            if feature in NUMERIC:
                try:
                    value = float(value.replace(',', '.'))
                except ValueError:
                    raise ValueError(f'Podaj liczbę w polu: {label}.') from None

                if not math.isfinite(value):
                    raise ValueError(f'Podaj skończoną liczbę: {label}.')

                if feature in ('rooms', 'build_year') and not value.is_integer():
                    raise ValueError(f'Podaj liczbę całkowitą: {label}.')

                low, high = PREDICTION_LIMITS[feature]
                if not low <= value <= high:
                    raise ValueError(f'{label}: dozwolony zakres od {low} do {high}.')

                if feature in ('rooms', 'build_year'):
                    value = int(value)
            elif value not in categories[feature]:
                raise ValueError(f'Wybierz poprawną wartość z listy: {label}.')

            data[feature] = value

        return data

    def predict_price(self):
        if self.result is None:
            return

        self.prediction_label.configure(text='')
        try:
            data = self.validate_prediction()
        except ValueError as exc:
            self.prediction_label.configure(text=str(exc))
            messagebox.showwarning('Niepoprawne dane', str(exc), parent=self)
            return

        try:
            price = self.result.predict(pd.DataFrame([data]))[0]
            if not math.isfinite(price):
                raise ValueError('Model zwrócił niepoprawny wynik.')

            currency = DATASETS[self.result.dataset]['currency']
            text = f'Przewidywana cena: {format_metric("Cena", price, currency)}'
            if price < 0:
                text += '\nUwaga: model zwrócił ujemną, nierealistyczną cenę.'
            self.prediction_label.configure(text=text)
        except Exception as exc:
            messagebox.showerror('Błąd predykcji', str(exc), parent=self)

    def destroy(self):
        if self.poll_id is not None:
            self.after_cancel(self.poll_id)
        for event in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
            self.unbind_class(self.wheel_tag, event)
        self.executor.shutdown(wait=False, cancel_futures=True)
        super().destroy()
