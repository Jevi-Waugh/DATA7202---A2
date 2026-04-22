
# DATA7202 Assignment 2 -- Analysis Code
# Question 4 -- Random Forest: Optimal m via R2 Score

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_friedman1
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

n_points = 1000
x, y = make_friedman1(n_samples=n_points, n_features=20, noise=2.0, random_state=100)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=100)

m_values = np.arange(1, x.shape[1] + 1)
r2_scores = []

for m in m_values:
    rf = RandomForestRegressor(n_estimators=500, max_features=m, random_state=42, n_jobs=-1)
    rf.fit(x_train, y_train)
    r2_scores.append(r2_score(y_test, rf.predict(x_test)))

r2_scores = np.array(r2_scores)
optimal_m = m_values[np.argmax(r2_scores)]
optimal_r2 = r2_scores.max()

print(f"Optimal m = {optimal_m}  (R2 = {optimal_r2:.4f})")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(m_values, r2_scores, marker='o', linewidth=2)
ax.axvline(optimal_m, color='red', linestyle='--', label=f'Optimal m = {optimal_m}')
ax.scatter([optimal_m], [optimal_r2], color='red', zorder=5)
ax.set_xlabel('m  (max_features)', fontsize=12)
ax.set_ylabel('Test R2 Score', fontsize=12)
ax.set_title('Random Forest (500 trees): Test R2 vs. m', fontsize=13)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('images/q4_r2_vs_m.png', dpi=150)
plt.show()

# Question 5 -- Gradient Boosting: Training Loss vs. Learning Rate gamma
from sklearn.datasets import make_blobs
from sklearn.metrics import zero_one_loss
from sklearn.ensemble import GradientBoostingClassifier

X_train, y_train = make_blobs(n_samples=1000, n_features=20, centers=5,
                               random_state=100, cluster_std=6)

gammas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
train_losses = []

for gamma in gammas:
    clf = GradientBoostingClassifier(n_estimators=80, learning_rate=gamma, random_state=42)
    clf.fit(X_train, y_train)
    loss = zero_one_loss(y_train, clf.predict(X_train))
    train_losses.append(loss)
    print(f"gamma = {gamma:.1f}  ->  training loss = {loss:.4f}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(gammas, train_losses, marker='o', linewidth=2, color='steelblue')
ax.set_xlabel('Learning rate gamma', fontsize=12)
ax.set_ylabel('Training loss (0-1 loss)', fontsize=12)
ax.set_title('Gradient Boosting (B=80): Training Loss vs. gamma', fontsize=13)
ax.set_xticks(gammas)
ax.set_ylim(-0.05, 0.5)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('images/q5_loss_vs_gamma.png', dpi=150)
plt.show()


# Question 6 -- PCR and Lasso on Hitters Data
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, KFold

df_hitters = pd.read_csv('dataset/Hitters.csv')
df_hitters = df_hitters.dropna(subset=['Salary'])
df_hitters = pd.get_dummies(df_hitters, columns=['League', 'Division', 'NewLeague'],
                             drop_first=True)

X = df_hitters.drop('Salary', axis=1).astype(float).values
y = df_hitters['Salary'].values

print(f"Dataset shape after dropping NAs: {X.shape[0]} observations, {X.shape[1]} predictors")

# --- (a) PCR: 10-fold CV MSE vs number of principal components ---
kf = KFold(n_splits=10, shuffle=True, random_state=42)
n_components_range = range(1, X.shape[1] + 1)
mse_pcr = []

for n in n_components_range:
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=n)),
        ('reg', LinearRegression())
    ])
    scores = cross_val_score(pipe, X, y, cv=kf, scoring='neg_mean_squared_error')
    mse_pcr.append(-scores.mean())

optimal_n = list(n_components_range)[np.argmin(mse_pcr)]
print(f"Optimal number of components: {optimal_n},  CV MSE: {min(mse_pcr):.2f}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(list(n_components_range), mse_pcr, marker='o', linewidth=2)
ax.axvline(optimal_n, color='red', linestyle='--', label=f'Optimal = {optimal_n}')
ax.scatter([optimal_n], [min(mse_pcr)], color='red', zorder=5)
ax.set_xlabel('Number of principal components', fontsize=12)
ax.set_ylabel('10-Fold CV MSE', fontsize=12)
ax.set_title('PCR: CV MSE vs. Number of Components', fontsize=13)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('images/q6a_pcr_mse.png', dpi=150)
plt.show()

# --- (b) Lasso: 10-fold CV MSE vs lambda ---
lambdas = list(range(10, 1010, 10))
mse_lasso = []

for lam in lambdas:
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('lasso', Lasso(alpha=lam, max_iter=100000))
    ])
    scores = cross_val_score(pipe, X, y, cv=kf, scoring='neg_mean_squared_error')
    mse_lasso.append(-scores.mean())

best_lambda = lambdas[np.argmin(mse_lasso)]
print(f"Best lambda: {best_lambda},  CV MSE: {min(mse_lasso):.2f}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(lambdas, mse_lasso, linewidth=2, color='steelblue')
ax.axvline(best_lambda, color='red', linestyle='--', label=f'Best lambda = {best_lambda}')
ax.scatter([best_lambda], [min(mse_lasso)], color='red', zorder=5)
ax.set_xlabel('lambda', fontsize=12)
ax.set_ylabel('10-Fold CV MSE', fontsize=12)
ax.set_title('Lasso: CV MSE vs. lambda', fontsize=13)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('images/q6b_lasso_mse.png', dpi=150)
plt.show()


# Question 7 -- Poisson Regression on Ships Data
import statsmodels.api as sm

df_ships = pd.read_csv('dataset/ships.csv')

X_ships = sm.add_constant(df_ships[['type', 'construction', 'operation', 'months']])
y_ships = df_ships['damage']

poisson_model = sm.GLM(y_ships, X_ships, family=sm.families.Poisson()).fit()
print(poisson_model.summary())

ci = poisson_model.conf_int()
ci.columns = ['2.5%', '97.5%']
print("\n95% Confidence Intervals:")
print(ci)

# --- (b) Bootstrap 1000 samples: SE and 95% CIs ---
np.random.seed(42)
n_boot = 1000
boot_coefs = []

for _ in range(n_boot):
    idx = np.random.choice(len(df_ships), len(df_ships), replace=True)
    df_b = df_ships.iloc[idx].reset_index(drop=True)
    X_b = sm.add_constant(df_b[['type', 'construction', 'operation', 'months']])
    y_b = df_b['damage']
    try:
        m = sm.GLM(y_b, X_b, family=sm.families.Poisson()).fit(disp=False)
        boot_coefs.append(m.params.values)
    except Exception:
        pass

boot_coefs = np.array(boot_coefs)
boot_se    = boot_coefs.std(axis=0)
boot_mean  = boot_coefs.mean(axis=0)
boot_lower = boot_mean - 1.96 * boot_se
boot_upper = boot_mean + 1.96 * boot_se

param_names = ['const', 'type', 'construction', 'operation', 'months']
print("Bootstrap Standard Errors and 95% CIs:")
print(f"{'Param':<15} {'SE':>10} {'2.5%':>12} {'97.5%':>12}")
for name, se, lo, hi in zip(param_names, boot_se, boot_lower, boot_upper):
    print(f"{name:<15} {se:>10.5f} {lo:>12.5f} {hi:>12.5f}")


# Question 8 -- Multiple Regression on Softdrink Data
from scipy import stats
from statsmodels.stats.outliers_influence import OLSInfluence

df_sd = pd.read_csv('dataset/softdrink.csv')
X_sd = sm.add_constant(df_sd[['Cases', 'Distance']])
y_sd = df_sd['Time']

ols_model = sm.OLS(y_sd, X_sd).fit()
print(ols_model.summary())
print(f"\nResidual standard deviation: {np.sqrt(ols_model.mse_resid):.4f}")

# --- (b) Residual plots ---
fitted = ols_model.fittedvalues
resid  = ols_model.resid

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].scatter(fitted, resid, edgecolors='k', alpha=0.7)
axes[0].axhline(0, color='red', linestyle='--')
axes[0].set_xlabel('Fitted values')
axes[0].set_ylabel('Residuals')
axes[0].set_title('Residuals vs Fitted')
axes[0].grid(True, alpha=0.3)

(osm, osr), (slope, intercept, _) = stats.probplot(resid, dist='norm')
axes[1].scatter(osm, osr, edgecolors='k', alpha=0.7)
axes[1].plot(osm, slope * np.array(osm) + intercept, color='red')
axes[1].set_xlabel('Theoretical quantiles')
axes[1].set_ylabel('Sample quantiles')
axes[1].set_title('Normal Q-Q')
axes[1].grid(True, alpha=0.3)

axes[2].hist(resid, bins=8, edgecolor='black', color='steelblue', alpha=0.8)
axes[2].set_xlabel('Residuals')
axes[2].set_ylabel('Frequency')
axes[2].set_title('Histogram of Residuals')
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('images/q8b_residuals.png', dpi=150)
plt.show()

# --- (c) Cook's Distance ---
influence = OLSInfluence(ols_model)
cooks_d   = np.array(influence.cooks_distance[0])

most_inf   = np.argmax(cooks_d)
second_inf = np.argsort(cooks_d)[-2]

print(f"Most influential:     observation {most_inf + 1},  Cook's D = {cooks_d[most_inf]:.4f}")
print(f"2nd most influential: observation {second_inf + 1},  Cook's D = {cooks_d[second_inf]:.4f}")

fig, ax = plt.subplots(figsize=(10, 5))
ax.stem(range(1, len(cooks_d) + 1), cooks_d, markerfmt='o', linefmt='steelblue',
        basefmt='k-')
ax.axhline(4 / len(cooks_d), color='red', linestyle='--',
           label=f'Threshold 4/n = {4/len(cooks_d):.3f}')
ax.annotate(f'Obs {most_inf+1}', xy=(most_inf+1, cooks_d[most_inf]),
            xytext=(most_inf+1+0.5, cooks_d[most_inf]), fontsize=10, color='red')
ax.annotate(f'Obs {second_inf+1}', xy=(second_inf+1, cooks_d[second_inf]),
            xytext=(second_inf+1+0.5, cooks_d[second_inf]), fontsize=10, color='darkorange')
ax.set_xlabel('Observation index', fontsize=12)
ax.set_ylabel("Cook's Distance", fontsize=12)
ax.set_title("Cook's Distance Plot", fontsize=13)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('images/q8c_cooks.png', dpi=150)
plt.show()
