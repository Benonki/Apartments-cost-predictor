import tkinter as tk
from tkinter import ttk, messagebox
from concurrent.futures import ThreadPoolExecutor
from models.lasso.training import FEATURES, load_data, train_lasso
from PlotPanel import PlotPanel

LABELS = {
    'area_m2': 'Powierzchnia',
    'rooms': 'Liczba pokoi',
    'build_year': 'Rok budowy',
    'centre_distance_km': 'Odległość od centrum',
    'suburb': 'Dzielnica',
    'property_type': 'Typ nieruchomości',
}


class LassoTab(ttk.Frame):

    def __init__(self, parent, connection):
        super().__init__(parent, padding=10)
        self.connection = connection
        self.result = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.poll_id = None

        self.scaling = tk.StringVar(value='Z-score')
        self.alpha = tk.StringVar(value='0.01')
        self.iterations = tk.StringVar(value='100')
        self.tolerance = tk.StringVar(value='0.0001')
        self.metric = tk.StringVar(value='MAE')
        self.status = tk.StringVar(value='Wybierz cechy i rozpocznij uczenie.')
        self.feature_vars = {}

        self.controls = ttk.LabelFrame(self, text='Parametry uczenia', padding=10)
        self.controls.pack(side='left', fill='y', padx=(0, 10))
        ttk.Label(self.controls, text='Zbiór danych: Melbourne (AUD)').pack(anchor='w')

        features_box = ttk.LabelFrame(self.controls, text='Cechy wejściowe', padding=5)
        features_box.pack(fill='x', pady=8)
        for feature in FEATURES:
            var = tk.BooleanVar(value=True)
            self.feature_vars[feature] = var
            ttk.Checkbutton(features_box, text=LABELS[feature], variable=var).pack(anchor='w')

        ttk.Label(self.controls, text='Skalowanie cech liczbowych').pack(anchor='w')
        ttk.Combobox(
            self.controls,
            textvariable=self.scaling,
            values=('Z-score', 'Min-Max', 'Brak'),
            state='readonly',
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
            text=(
                'Podział: 70% / 20% / 10%\n'
                'Tylko oryginalne wartości wybranych cech i ceny.\n'
                'Cena standaryzowana podczas uczenia.'
            ),
            wraplength=250,
        ).pack(anchor='w', pady=10)

        self.start = ttk.Button(self.controls, text='Rozpocznij uczenie', command=self.start_training)
        self.start.pack(fill='x')
        self.progress = ttk.Progressbar(self.controls, mode='indeterminate')
        self.progress.pack(fill='x', pady=6)
        ttk.Label(self.controls, textvariable=self.status, wraplength=250).pack(anchor='w')

        right = ttk.Frame(self)
        right.pack(side='left', fill='both', expand=True)

        bar = ttk.Frame(right)
        bar.pack(fill='x')
        ttk.Label(bar, text='Metryka wykresu:').pack(side='left')
        choice = ttk.Combobox(
            bar,
            textvariable=self.metric,
            values=('MAE', 'RMSE', 'R²'),
            state='readonly',
            width=10,
        )
        choice.pack(side='left', padx=5)
        choice.bind('<<ComboboxSelected>>', self.draw_history)

        self.plot = PlotPanel(right)
        self.plot.pack(fill='both', expand=True)

        self.summary = ttk.Label(right, text='', justify='left')
        self.summary.pack(anchor='w', pady=5)

        coefficients = ttk.LabelFrame(
            right,
            text='Automatyczna selekcja cech – współczynniki Lasso',
            padding=5,
        )
        coefficients.pack(fill='x')
        self.tree = ttk.Treeview(
            coefficients,
            columns=('name', 'coef', 'selected'),
            show='headings',
            height=6,
        )
        for key, title, width in [
            ('name', 'Cecha po kodowaniu', 300),
            ('coef', 'Współczynnik', 130),
            ('selected', 'Wybrana', 90),
        ]:
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width)

        scroll = ttk.Scrollbar(coefficients, orient='vertical', command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        self.tree.pack(fill='x', expand=True)

    def start_training(self):
        try:
            features = [f for f, v in self.feature_vars.items() if v.get()]
            params = dict(
                alpha=float(self.alpha.get().replace(',', '.')),
                max_iter=int(self.iterations.get()),
                tol=float(self.tolerance.get().replace(',', '.')),
                scaling=self.scaling.get(),
            )
            frame = load_data(self.connection, features)
        except Exception as exc:
            messagebox.showerror('Błąd', str(exc), parent=self)
            return

        self.result = None
        self.summary.configure(text='')
        self.tree.delete(*self.tree.get_children())
        self.plot.reset()
        self.plot.draw()

        self.start.configure(state='disabled')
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
        self.start.configure(state='normal')

        try:
            self.result = self.future.result()
        except Exception as exc:
            self.status.set('Uczenie nie powiodło się.')
            messagebox.showerror('Błąd uczenia', str(exc), parent=self)
            return

        r = self.result
        self.status.set(
            f'Zakończono: {len(r.history)} iteracji. '
            + (
                'Osiągnięto zbieżność.' if r.converged
                else 'Osiągnięto limit iteracji bez potwierdzonej zbieżności.'
            )
        )

        self.summary.configure(
            text=(
                f'Melbourne | Uczące: {r.counts[0]} | '
                f'Walidacyjne: {r.counts[1]} | '
                f'Testowe: {r.counts[2]} (odłożone)\n'
                + '\n'.join(
                    (
                        f'{name}: uczenie {r.train[name]:,.2f} | '
                        f'walidacja {r.validation[name]:,.2f} AUD'
                    ).replace(',', ' ')
                    if name != 'R²'
                    else (
                        f'{name}: uczenie {r.train[name]:.4f} | '
                        f'walidacja {r.validation[name]:.4f}'
                    )
                    for name in r.train
                )
            )
        )

        for name, coef in r.coefficients:
            self.tree.insert('', 'end', values=(name, f'{coef:.6g}', 'Tak' if coef != 0 else 'Nie'))
        self.draw_history()

    def draw_history(self, event=None):
        if self.result is None:
            return

        ax = self.plot.reset()
        h = self.result.history
        metric = self.metric.get()

        for key, label in [('train', 'Uczenie'), ('validation', 'Walidacja')]:
            ax.plot(
                [v['iteration'] for v in h],
                [v[key][metric] for v in h],
                marker='.' if len(h) < 30 else None,
                label=label,
            )

        ax.set_xlabel('Iteracja')
        ax.set_ylabel(metric + (' [AUD]' if metric != 'R²' else ''))
        ax.set_title('Przebieg uczenia Lasso – Melbourne')
        ax.legend()
        ax.grid(alpha=0.2)
        self.plot.draw()

    def destroy(self):
        if self.poll_id is not None:
            self.after_cancel(self.poll_id)
        self.executor.shutdown(wait=False, cancel_futures=True)
        super().destroy()