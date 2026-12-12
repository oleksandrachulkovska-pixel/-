#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>

using namespace std;

// Права частина диференціального рівняння (Варіант 25)
double f(double /*x*/, double y) {
    return (1.5 * y - 2.0) + y;
}

// Значення полінома P2(x) = a0 + a1*x + a2*x^2
double evalPoly(const vector<double>& a, double x) {
    return a[0] + a[1] * x + a[2] * x * x;
}

// Розв'язання СЛАР 3x3 методом Гауса з вибором головного елемента
vector<double> solveGauss(vector<vector<double>> A, vector<double> B) {
    int n = 3;
    for (int i = 0; i < n; ++i) {
        int maxRow = i;
        for (int k = i + 1; k < n; ++k) {
            if (fabs(A[k][i]) > fabs(A[maxRow][i])) maxRow = k;
        }
        swap(A[i], A[maxRow]);
        swap(B[i], B[maxRow]);

        for (int k = i + 1; k < n; ++k) {
            double factor = A[k][i] / A[i][i];
            for (int j = i; j < n; ++j) A[k][j] -= factor * A[i][j];
            B[k] -= factor * B[i];
        }
    }

    vector<double> x(n);
    for (int i = n - 1; i >= 0; --i) {
        x[i] = B[i];
        for (int j = i + 1; j < n; ++j) x[i] -= A[i][j] * x[j];
        x[i] /= A[i][i];
    }
    return x;
}

// Структура та функція для статистичного аналізу вибірки
struct Stats {
    double mean, var, std_dev, rmse, dmax;
};

Stats calcStats(const vector<double>& y, const vector<double>& ref) {
    int N = (int)y.size();
    double sum = 0.0;
    for (double v : y) sum += v;
    double mean = sum / N;

    double ss_var = 0.0, ss_err = 0.0, dmax = 0.0;
    for (int i = 0; i < N; ++i) {
        ss_var += (y[i] - mean) * (y[i] - mean);
        double err = fabs(y[i] - ref[i]);
        ss_err += err * err;
        if (err > dmax) dmax = err;
    }
    double var = ss_var / (N - 1);
    return { mean, var, sqrt(var), sqrt(ss_err / N), dmax };
}

int main() {
    double x0 = 0.6, y0 = 3.6, h = 0.002;
    int n_iter = 15, N = n_iter + 1;

    vector<double> xs(N), y_euler(N), y_rk4(N);
    xs[0] = x0; y_euler[0] = y0; y_rk4[0] = y0;

    // 1-2. Чисельне інтегрування методами Ейлера та Рунге-Кутта 4-го порядку
    for (int i = 0; i < n_iter; ++i) {
        double x = xs[i];
        xs[i + 1] = x0 + (i + 1) * h;

        y_euler[i + 1] = y_euler[i] + h * f(x, y_euler[i]);

        double yr = y_rk4[i];
        double k1 = f(x, yr);
        double k2 = f(x + h / 2.0, yr + h * k1 / 2.0);
        double k3 = f(x + h / 2.0, yr + h * k2 / 2.0);
        double k4 = f(x + h, yr + h * k3);
        y_rk4[i + 1] = yr + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }

    // 3. Апроксимація МНК (ступінь полінома 2)
    double sx = 0, sx2 = 0, sx3 = 0, sx4 = 0, sy = 0, sxy = 0, sx2y = 0;
    for (int i = 0; i < N; ++i) {
        double x = xs[i], y = y_rk4[i], x2 = x * x;
        sx += x; sx2 += x2; sx3 += x2 * x; sx4 += x2 * x2;
        sy += y; sxy += x * y; sx2y += x2 * y;
    }

    vector<vector<double>> A = { { (double)N, sx, sx2 },{ sx, sx2, sx3 },{ sx2, sx3, sx4 } };
    vector<double> B = { sy, sxy, sx2y };
    vector<double> coeffs = solveGauss(A, B);

    vector<double> y_mnk(N);
    for (int i = 0; i < N; ++i) y_mnk[i] = evalPoly(coeffs, xs[i]);

    // Виведення таблиці результатів
    cout << fixed << setprecision(6);
    cout << "i\tx_i\t\ty_Euler\t\ty_RK4\t\tP2(x)\t\t|yE-yRK|\t|yRK-P2|\n";
    for (int i = 0; i < N; ++i) {
        cout << i << "\t" << xs[i] << "\t" << y_euler[i] << "\t"
            << y_rk4[i] << "\t" << y_mnk[i] << "\t"
            << fabs(y_euler[i] - y_rk4[i]) << "\t"
            << fabs(y_rk4[i] - y_mnk[i]) << "\n";
    }

    // Виведення коефіцієнтів полінома МНК
    cout << "\na0 = " << coeffs[0]
        << ", a1 = " << coeffs[1]
        << ", a2 = " << coeffs[2] << "\n";

    // 4. Статистичний аналіз
    Stats st_e = calcStats(y_euler, y_rk4);
    Stats st_rk = calcStats(y_rk4, y_rk4);
    Stats st_m = calcStats(y_mnk, y_rk4);

    double ss_tot = 0.0, ss_res = 0.0;
    for (int i = 0; i < N; ++i) {
        ss_tot += (y_rk4[i] - st_rk.mean) * (y_rk4[i] - st_rk.mean);
        ss_res += (y_rk4[i] - y_mnk[i]) * (y_rk4[i] - y_mnk[i]);
    }
    double r2 = 1.0 - ss_res / ss_tot;

    cout << "\nMean (E | RK | MNK): " << st_e.mean << " | " << st_rk.mean << " | " << st_m.mean << "\n";
    cout << "Var  (E | RK | MNK): " << st_e.var << " | " << st_rk.var << " | " << st_m.var << "\n";
    cout << "Std  (E | RK | MNK): " << st_e.std_dev << " | " << st_rk.std_dev << " | " << st_m.std_dev << "\n";
    cout << scientific << setprecision(2);
    cout << "RMSE (E | MNK): " << st_e.rmse << " | " << st_m.rmse << "\n";
    cout << "Dmax (E | MNK): " << st_e.dmax << " | " << st_m.dmax << "\n";
    cout << fixed << setprecision(9) << "R^2 = " << r2 << "\n";

    return 0;
}