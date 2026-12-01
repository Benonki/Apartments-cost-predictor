from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import messagebox, ttk

from models.ridge.training import FEATURES, load_data, train_ridge
from PlotPanel import PlotPanel


LABELS = {
    'area_m2': 'Powierzchnia',
    'rooms': 'Liczba pokoi',
    'build_year': 'Rok budowy',
    'centre_distance_km': 'Odległość od centrum',
    'city': 'Miasto',
    'property_type': 'Typ nieruchomości',
}


class RidgeTab(ttk.Frame):
    def __init__(self, parent, connection):
        super().__init__(parent, padding=10)
        self.connection = connection
        self.result = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.poll_id = None
        self.feature_vars = {}
        self.scaling = tk.StringVar(value='Z-score')
        self.alpha = tk.StringVar(value='0.1')
        self.iterations = tk.StringVar(value='100')
        self.tolerance = tk.StringVar(value='0.0001')
        self.metric = tk.StringVar(value='MAE')
        self.status = tk.StringVar(value='Wybierz cechy i rozpocznij uczenie.')

        self.controls = ttk.LabelFrame(self, text='Parametry uczenia', padding=10)
        controls = self.controls
        controls.pack(side='left', fill='y', padx=(0, 10))
        ttk.Label(controls, text='Zbiór danych: Polska (PLN)').pack(anchor='w')
        features_box = ttk.LabelFrame(controls, text='Cechy wejściowe', padding=5)
        features_box.pack(fill='x', pady=8)
        for feature in FEATURES:
            var = tk.BooleanVar(value=True)
            self.feature_vars[feature] = var
            ttk.Checkbutton(features_box, text=LABELS[feature], variable=var).pack(anchor='w')

        ttk.Label(controls, text='Skalowanie cech liczbowych').pack(anchor='w')
        ttk.Combobox(
            controls,
            textvariable=self.scaling,
            values=('Z-score', 'Min-Max', 'Brak'),
            state='readonly',
        ).pack(fill='x')
        for label, var in [
            ('Alpha', self.alpha),
            ('Maks. liczba iteracji', self.iterations),
            ('Tolerancja', self.tolerance),
        ]:
            ttk.Label(controls, text=label).pack(anchor='w', pady=(8, 0))
            ttk.Entry(controls, textvariable=var).pack(fill='x')
        ttk.Label(
            controls,
            text=(
                'Podział: 70% / 20% / 10%\n'
                'Tylko oryginalne wartości wybranych cech i ceny.\n'
                'Cena standaryzowana podczas uczenia.'
            ),
            wraplength=250,
            justify='left',
        ).pack(anchor='w', pady=10)
        self.start = ttk.Button(controls, text='Rozpocznij uczenie', command=self.start_training)
        self.start.pack(fill='x')
        self.progress = ttk.Progressbar(controls, mode='indeterminate')
        self.progress.pack(fill='x', pady=6)
        ttk.Label(controls, textvariable=self.status, wraplength=250).pack(anchor='w')

        right = ttk.Frame(self)
        right.pack(side='left', fill='both', expand=True)

        bar = ttk.Frame(right)
        bar.pack(fill='x')
        ttk.Label(bar, text='Metryka wykresu:').pack(side='left')
        choice = ttk.Combobox(
            bar, textvariable=self.metric, values=('MAE', 'RMSE', 'R²'),
            state='readonly', width=10,
        )
        choice.pack(side='left', padx=5)
        choice.bind('<<ComboboxSelected>>', self.draw_history)
        self.plot = PlotPanel(right)
        self.plot.pack(fill='both', expand=True)
        self.summary = ttk.Label(right, text='', justify='left', wraplength=1000)
        self.summary.pack(anchor='w', pady=5)

        table = ttk.LabelFrame(right, text='Współczynniki Ridge', padding=5)
        table.pack(fill='x')
        self.tree = ttk.Treeview(table, columns=('name', 'coef'), show='headings', height=6)
        self.tree.heading('name', text='Cecha po kodowaniu')
        self.tree.heading('coef', text='Współczynnik')
        self.tree.column('name', width=300)
        self.tree.column('coef', width=130)
        scroll = ttk.Scrollbar(table, orient='vertical', command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        self.tree.pack(fill='x', expand=True)

    def start_training(self):
        try:
            features = [f for f, var in self.feature_vars.items() if var.get()]
            params = dict(
                alpha=float(self.alpha.get().replace(',', '.')),
                max_iter=int(self.iterations.get()),
                tol=float(self.tolerance.get().replace(',', '.')),
                scaling=self.scaling.get(),
            )
            frame = load_data(self.connection, features)
        except Exception as error:
            messagebox.showerror('Błąd', str(error), parent=self)
            return

        self.result = None
        self.summary.configure(text='')
        self.tree.delete(*self.tree.get_children())
        self.plot.reset()
        self.plot.draw()
        self.start.configure(state='disabled')
        self.progress.start(15)
        self.status.set('Trwa uczenie...')
        self.future = self.executor.submit(train_ridge, frame, features, **params)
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
        except Exception as error:
            self.status.set('Uczenie nie powiodło się.')
            messagebox.showerror('Błąd uczenia', str(error), parent=self)
            return

        result = self.result
        self.status.set(
            f"Zakończono: {result.history[-1]['iteration']} iteracji. "
            + (
                'Osiągnięto zbieżność.' if result.converged
                else 'Osiągnięto limit iteracji bez potwierdzonej zbieżności.'
            )
        )
        lines = [
            f'Polska | Uczące: {result.counts[0]} | Walidacyjne: {result.counts[1]} | Testowe: {result.counts[2]}',
        ]
        for metric in ('MAE', 'RMSE', 'R²'):
            values = [getattr(result, split)[metric] for split in ('train', 'validation', 'test')]
            formatted = [f'{value:.4f}' if metric == 'R²' else f'{value:,.2f}'.replace(',', ' ') for value in values]
            unit = '' if metric == 'R²' else ' PLN'
            lines.append(f'{metric}: uczenie {formatted[0]} | walidacja {formatted[1]} | test {formatted[2]}{unit}')
        self.summary.configure(text='\n'.join(lines))
        self.tree.insert('', 'end', values=('Wyraz wolny', f'{result.model.intercept_:.6g}'))
        for name, coefficient in result.coefficients:
            self.tree.insert('', 'end', values=(name, f'{coefficient:.6g}'))
        self.draw_history()

    def draw_history(self, event=None):
        if self.result is None:
            return
        axes = self.plot.reset()
        history = self.result.history
        metric = self.metric.get()
        for key, label in (('train', 'Uczenie'), ('validation', 'Walidacja')):
            axes.plot(
                [row['iteration'] for row in history],
                [row[key][metric] for row in history],
                marker='.' if len(history) < 30 else None,
                label=label,
            )
        axes.set_xlabel('Iteracja')
        axes.set_ylabel(metric + ('' if metric == 'R²' else ' [PLN]'))
        axes.set_title('Przebieg uczenia Ridge – Polska')
        axes.legend()
        axes.grid(alpha=0.2)
        self.plot.draw()

    def destroy(self):
        if self.poll_id is not None:
            self.after_cancel(self.poll_id)
            self.poll_id = None
        self.executor.shutdown(wait=False, cancel_futures=True)
        super().destroy()
