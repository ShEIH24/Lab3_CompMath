import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.interpolate import lagrange, CubicSpline, interp1d
from scipy.optimize import curve_fit


class InterpolationApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Восстановление дискретно заданной функции")
        self.root.geometry("1200x800")

        # Исходные данные из таблицы
        self.x_data = np.array([1, 2, 3, 4, 5, 6, 7, 8])
        self.y_data = np.array([0.6, 2.3, 2.1, 3.5, 4.2, 6.0, 7.8, 9.2])

        self.create_widgets()

    def create_widgets(self):
        # Фрейм для управления
        control_frame = ttk.LabelFrame(self.root, text="Выбор метода интерполяции", padding=10)
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)

        # Кнопки для различных методов
        ttk.Button(control_frame, text="Полином Лагранжа",
                   command=self.lagrange_interpolation).pack(side=tk.LEFT, padx=5)

        ttk.Button(control_frame, text="Кубический сплайн",
                   command=self.cubic_spline_interpolation).pack(side=tk.LEFT, padx=5)

        ttk.Button(control_frame, text="Линейная интерполяция",
                   command=self.linear_interpolation).pack(side=tk.LEFT, padx=5)

        ttk.Button(control_frame, text="МНК (полином 2-й степени)",
                   command=self.least_squares_poly2).pack(side=tk.LEFT, padx=5)

        ttk.Button(control_frame, text="МНК (полином 3-й степени)",
                   command=self.least_squares_poly3).pack(side=tk.LEFT, padx=5)

        ttk.Button(control_frame, text="МНК (полином 4-й степени)",
                   command=self.least_squares_poly4).pack(side=tk.LEFT, padx=5)

        ttk.Button(control_frame, text="Сравнить все методы",
                   command=self.compare_all_methods).pack(side=tk.LEFT, padx=5)

        # Фрейм для таблицы исходных данных
        table_frame = ttk.LabelFrame(self.root, text="Исходные данные", padding=10)
        table_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)

        # Создание таблицы
        columns = ['№', 'x', 'f(x)']
        self.tree = ttk.Treeview(table_frame, columns=columns, show='headings', height=4)

        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=100, anchor='center')

        # Заполнение таблицы данными
        for i, (x, y) in enumerate(zip(self.x_data, self.y_data), 1):
            self.tree.insert('', tk.END, values=(i, f'{x:.1f}', f'{y:.1f}'))

        self.tree.pack(fill=tk.X)

        # Фрейм для результатов
        self.result_frame = ttk.LabelFrame(self.root, text="Результаты", padding=10)
        self.result_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)

        self.result_text = tk.Text(self.result_frame, height=6, wrap=tk.WORD)
        self.result_text.pack(fill=tk.BOTH, expand=True)

        # Фрейм для графика
        self.plot_frame = ttk.LabelFrame(self.root, text="График", padding=10)
        self.plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=5)

    def clear_plot(self):
        """Очистка предыдущего графика"""
        for widget in self.plot_frame.winfo_children():
            widget.destroy()

    def lagrange_interpolation(self):
        """Интерполяция полиномом Лагранжа"""
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "Метод: Интерполяция полиномом Лагранжа\n")
        self.result_text.insert(tk.END, f"Степень полинома: {len(self.x_data) - 1}\n\n")

        # Построение полинома Лагранжа
        poly = lagrange(self.x_data, self.y_data)

        # Вывод коэффициентов
        coeffs = poly.coefficients
        self.result_text.insert(tk.END, "Коэффициенты полинома (от старшей степени к младшей):\n")
        for i, coef in enumerate(coeffs):
            self.result_text.insert(tk.END, f"a{len(coeffs) - i - 1} = {coef:.6f}\n")

        # Создание точек для графика
        x_smooth = np.linspace(self.x_data.min(), self.x_data.max(), 300)
        y_smooth = poly(x_smooth)

        # Вычисление погрешности
        y_interpolated = poly(self.x_data)
        mse = np.mean((self.y_data - y_interpolated) ** 2)
        self.result_text.insert(tk.END, f"\nСредняя квадратичная погрешность: {mse:.6f}\n")

        self.plot_results(x_smooth, y_smooth, "Полином Лагранжа")

    def cubic_spline_interpolation(self):
        """Интерполяция кубическими сплайнами"""
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "Метод: Интерполяция кубическими сплайнами\n")
        self.result_text.insert(tk.END, "Используется естественный граничный условия\n\n")

        # Построение кубического сплайна
        cs = CubicSpline(self.x_data, self.y_data, bc_type='natural')

        # Создание точек для графика
        x_smooth = np.linspace(self.x_data.min(), self.x_data.max(), 300)
        y_smooth = cs(x_smooth)

        # Вычисление погрешности
        y_interpolated = cs(self.x_data)
        mse = np.mean((self.y_data - y_interpolated) ** 2)
        self.result_text.insert(tk.END, f"Средняя квадратичная погрешность: {mse:.10f}\n")
        self.result_text.insert(tk.END, "\nКубический сплайн проходит точно через все узлы интерполяции\n")
        self.result_text.insert(tk.END, "и обеспечивает гладкость первой и второй производной.\n")

        self.plot_results(x_smooth, y_smooth, "Кубический сплайн")

    def linear_interpolation(self):
        """Линейная интерполяция"""
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "Метод: Линейная интерполяция\n")
        self.result_text.insert(tk.END, "Соединение точек прямыми отрезками\n\n")

        # Построение линейной интерполяции
        f_linear = interp1d(self.x_data, self.y_data, kind='linear')

        # Создание точек для графика
        x_smooth = np.linspace(self.x_data.min(), self.x_data.max(), 300)
        y_smooth = f_linear(x_smooth)

        # Вычисление погрешности (должна быть 0 в узлах)
        y_interpolated = f_linear(self.x_data)
        mse = np.mean((self.y_data - y_interpolated) ** 2)
        self.result_text.insert(tk.END, f"Средняя квадратичная погрешность: {mse:.10f}\n")
        self.result_text.insert(tk.END, "\nЛинейная интерполяция проста, но не обеспечивает гладкость.\n")

        self.plot_results(x_smooth, y_smooth, "Линейная интерполяция")

    def least_squares_poly2(self):
        """Метод наименьших квадратов - полином 2-й степени"""
        self.least_squares_approximation(2)

    def least_squares_poly3(self):
        """Метод наименьших квадратов - полином 3-й степени"""
        self.least_squares_approximation(3)

    def least_squares_poly4(self):
        """Метод наименьших квадратов - полином 4-й степени"""
        self.least_squares_approximation(4)

    def least_squares_approximation(self, degree):
        """Аппроксимация методом наименьших квадратов"""
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, f"Метод: Аппроксимация МНК (полином {degree}-й степени)\n\n")

        # Вычисление коэффициентов полинома
        coeffs = np.polyfit(self.x_data, self.y_data, degree)
        poly = np.poly1d(coeffs)

        # Вывод коэффициентов
        self.result_text.insert(tk.END, "Коэффициенты полинома:\n")
        for i, coef in enumerate(coeffs):
            self.result_text.insert(tk.END, f"a{degree - i} = {coef:.6f}\n")

        # Вывод уравнения
        self.result_text.insert(tk.END, f"\nУравнение: f(x) = ")
        equation_parts = []
        for i, coef in enumerate(coeffs):
            power = degree - i
            if power == 0:
                equation_parts.append(f"{coef:.3f}")
            elif power == 1:
                equation_parts.append(f"{coef:.3f}x")
            else:
                equation_parts.append(f"{coef:.3f}x^{power}")
        self.result_text.insert(tk.END, " + ".join(equation_parts) + "\n")

        # Создание точек для графика
        x_smooth = np.linspace(self.x_data.min(), self.x_data.max(), 300)
        y_smooth = poly(x_smooth)

        # Вычисление метрик качества
        y_approximated = poly(self.x_data)
        residuals = self.y_data - y_approximated
        mse = np.mean(residuals ** 2)
        rmse = np.sqrt(mse)

        # Коэффициент детерминации R²
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((self.y_data - np.mean(self.y_data)) ** 2)
        r_squared = 1 - (ss_res / ss_tot)

        self.result_text.insert(tk.END, f"\nСредняя квадратичная погрешность (MSE): {mse:.6f}\n")
        self.result_text.insert(tk.END, f"Корень из MSE (RMSE): {rmse:.6f}\n")
        self.result_text.insert(tk.END, f"Коэффициент детерминации R²: {r_squared:.6f}\n")

        self.plot_results(x_smooth, y_smooth, f"МНК (степень {degree})")

    def compare_all_methods(self):
        """Сравнение всех методов на одном графике"""
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "Сравнение всех методов интерполяции и аппроксимации\n\n")

        self.clear_plot()

        # Создание графика
        fig, ax = plt.subplots(figsize=(10, 6))

        # Исходные точки
        ax.scatter(self.x_data, self.y_data, color='red', s=100, zorder=5,
                   label='Исходные данные', marker='o')

        x_smooth = np.linspace(self.x_data.min(), self.x_data.max(), 300)

        # Полином Лагранжа
        poly_lagrange = lagrange(self.x_data, self.y_data)
        y_lagrange = poly_lagrange(x_smooth)
        ax.plot(x_smooth, y_lagrange, label='Лагранж', linewidth=2)

        # Кубический сплайн
        cs = CubicSpline(self.x_data, self.y_data)
        y_spline = cs(x_smooth)
        ax.plot(x_smooth, y_spline, label='Кубический сплайн', linewidth=2)

        # Линейная интерполяция
        f_linear = interp1d(self.x_data, self.y_data, kind='linear')
        y_linear = f_linear(x_smooth)
        ax.plot(x_smooth, y_linear, label='Линейная', linewidth=2, linestyle='--')

        # МНК степень 2
        coeffs2 = np.polyfit(self.x_data, self.y_data, 2)
        poly2 = np.poly1d(coeffs2)
        y_poly2 = poly2(x_smooth)
        ax.plot(x_smooth, y_poly2, label='МНК (степень 2)', linewidth=2, linestyle='-.')

        # МНК степень 3
        coeffs3 = np.polyfit(self.x_data, self.y_data, 3)
        poly3 = np.poly1d(coeffs3)
        y_poly3 = poly3(x_smooth)
        ax.plot(x_smooth, y_poly3, label='МНК (степень 3)', linewidth=2, linestyle=':')

        # МНК степень 4
        coeffs4 = np.polyfit(self.x_data, self.y_data, 4)
        poly4 = np.poly1d(coeffs4)
        y_poly4 = poly4(x_smooth)
        ax.plot(x_smooth, y_poly4, label='МНК (степень 4)', linewidth=2, linestyle=(0, (5, 5)))

        ax.set_xlabel('x', fontsize=12)
        ax.set_ylabel('f(x)', fontsize=12)
        ax.set_title('Сравнение методов интерполяции и аппроксимации', fontsize=14)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

        # Вывод статистики
        methods = [
            ('Лагранж', poly_lagrange(self.x_data)),
            ('Кубический сплайн', cs(self.x_data)),
            ('Линейная', f_linear(self.x_data)),
            ('МНК (степень 2)', poly2(self.x_data)),
            ('МНК (степень 3)', poly3(self.x_data)),
            ('МНК (степень 4)', poly4(self.x_data))
        ]

        self.result_text.insert(tk.END, "Средняя квадратичная погрешность (MSE):\n")
        for name, y_pred in methods:
            mse = np.mean((self.y_data - y_pred) ** 2)
            self.result_text.insert(tk.END, f"{name:20s}: {mse:.8f}\n")

        self.result_text.insert(tk.END, "\n" + "=" * 50 + "\n")
        self.result_text.insert(tk.END, "ВЫВОДЫ:\n")
        self.result_text.insert(tk.END, "1. Интерполяция (Лагранж, сплайн) проходит через все точки\n")
        self.result_text.insert(tk.END, "2. Аппроксимация (МНК) сглаживает данные\n")
        self.result_text.insert(tk.END, "3. Кубический сплайн обеспечивает наилучшую гладкость\n")
        self.result_text.insert(tk.END, "4. МНК устойчив к выбросам и шуму в данных\n")

        # Встраивание графика
        canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def plot_results(self, x_smooth, y_smooth, method_name):
        """Построение графика результатов"""
        self.clear_plot()

        # Создание графика
        fig, ax = plt.subplots(figsize=(10, 6))

        # Исходные точки
        ax.scatter(self.x_data, self.y_data, color='red', s=100, zorder=5,
                   label='Исходные данные', marker='o')

        # Интерполированная/аппроксимированная кривая
        ax.plot(x_smooth, y_smooth, 'b-', linewidth=2, label=method_name)

        ax.set_xlabel('x', fontsize=12)
        ax.set_ylabel('f(x)', fontsize=12)
        ax.set_title(f'Восстановление функции: {method_name}', fontsize=14)
        ax.legend(loc='best', fontsize=11)
        ax.grid(True, alpha=0.3)

        # Встраивание графика в tkinter
        canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)


# Запуск приложения
if __name__ == "__main__":
    root = tk.Tk()
    app = InterpolationApp(root)
    root.mainloop()