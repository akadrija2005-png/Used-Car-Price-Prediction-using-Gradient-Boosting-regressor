# Used Car Price Prediction - Adrija Kundu, 5th Semester CSE
import matplotlib

import re, warnings, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
import shap

from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, TargetEncoder
from sklearn.model_selection import train_test_split, KFold, cross_validate, RandomizedSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from sklearn.inspection import permutation_importance
warnings.filterwarnings('ignore')

LAVENDER, YELLOW, PURPLE, VIOLET, INK = '#B57EDC', '#FFD60A', '#7B2CBF', '#9D4EDD', '#2E1A47'
PALETTE = [PURPLE, YELLOW, LAVENDER, VIOLET, '#FFEA70', '#5A189A']
CMAP = LinearSegmentedColormap.from_list('lav', [YELLOW, '#FFF7C2', '#FBF8FF', LAVENDER, PURPLE])

sns.set_theme(style='whitegrid', palette=PALETTE, rc={
    'figure.facecolor': '#FBF8FF', 'axes.facecolor': '#F4ECFF', 'grid.color': '#FFFFFF',
    'axes.edgecolor': LAVENDER, 'text.color': INK, 'axes.labelcolor': INK,
    'xtick.color': INK, 'ytick.color': INK, 'axes.titleweight': 'bold',
    'axes.titlesize': 13, 'figure.dpi': 90, 'savefig.facecolor': '#FBF8FF'})

lakh = FuncFormatter(lambda v, _: f'{v/1e5:,.0f}L')   # ₹1L = ₹1,00,000
RS = 42

raw = pd.read_csv('cardekho_imputated.csv')
print('Shape:', raw.shape)
print(raw.head())

raw.info()
raw.describe().T.round(2)

body = raw.drop(columns=['Unnamed: 0'])
print('Missing values     :', int(body.isna().sum().sum()))
print('Duplicate rows     :', int(body.duplicated().sum()))
print('Rows with 0 seats  :', int((body.seats == 0).sum()))
print('Over 10 lakh km    :', int((body.km_driven > 1_000_000).sum()))
body.select_dtypes(exclude='number').nunique().to_frame('unique values')

df = body.drop_duplicates().drop(columns='car_name').copy()      # car_name = brand + model

# A car cannot have 0 seats: use the most common seat count of the same model
seat_mode = df[df.seats > 0].groupby('model').seats.agg(lambda s: s.mode().iloc[0])
bad = df.seats == 0
df.loc[bad, 'seats'] = df.loc[bad, 'model'].map(seat_mode).fillna(5).astype(int)

df = df[df.km_driven <= 1_000_000].reset_index(drop=True)        # implausible odometer entries
print(f'Rows before: {len(raw):,}  |  after cleaning: {len(df):,}  |  removed: {len(raw)-len(df):,}')

fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
sns.histplot(df.selling_price, bins=80, color=PURPLE, ax=ax[0])
ax[0].set_title('Selling price (original scale)'); ax[0].xaxis.set_major_formatter(lakh)
sns.histplot(np.log10(df.selling_price), bins=50, color=YELLOW, edgecolor=PURPLE, ax=ax[1])
ax[1].set_title('Selling price (log10 scale)'); ax[1].set_xlabel('log10(selling_price)')
plt.tight_layout(); plt.show()
print(f'Median ₹{df.selling_price.median():,.0f} | Mean ₹{df.selling_price.mean():,.0f} | '
      f'Skew {df.selling_price.skew():.2f} | Log skew {np.log(df.selling_price).skew():.2f}')

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for a, col in zip(ax, ['seller_type', 'fuel_type', 'transmission_type']):
    vc = df[col].value_counts()
    bars = a.bar(vc.index, vc.values, color=PALETTE[:len(vc)], edgecolor=INK)
    a.bar_label(bars, labels=[f'{v:,}\n{v/len(df):.1%}' for v in vc.values], fontsize=9)
    a.set_title(f'Distribution of {col}'); a.set_ylim(0, vc.max()*1.18); a.tick_params(axis='x', rotation=20)
plt.tight_layout(); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(16, 6))
for a, col, c in zip(ax, ['brand', 'model'], [PURPLE, YELLOW]):
    vc = df[col].value_counts().head(15)
    sns.barplot(x=vc.values, y=vc.index, color=c, edgecolor=INK, ax=a)
    a.bar_label(a.containers[0], padding=3, fontsize=9)
    a.set_title(f'Top 15 {col}s by number of listings'); a.set_xlabel('Listings'); a.set_ylabel('')
plt.tight_layout(); plt.show()

nums = ['vehicle_age', 'km_driven', 'mileage', 'engine', 'max_power', 'seats']
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for i, (a, col) in enumerate(zip(axes.ravel(), nums)):
    sns.histplot(df[col], bins=30, ax=a, color=[PURPLE, YELLOW, VIOLET][i % 3], edgecolor=INK)
    a.set_title(f'Distribution of {col}')
plt.tight_layout(); plt.show()

fig, ax = plt.subplots(1, 3, figsize=(16, 5))
for a, col in zip(ax, ['transmission_type', 'fuel_type', 'seller_type']):
    sns.boxplot(data=df, x=col, y='selling_price', hue=col, legend=False, palette=PALETTE[:df[col].nunique()], ax=a, fliersize=2)
    a.set_yscale('log'); a.yaxis.set_major_formatter(lakh)
    a.set_title(f'Price by {col} (log scale)'); a.tick_params(axis='x', rotation=20)
plt.tight_layout(); plt.show()
for col in ['transmission_type', 'fuel_type', 'seller_type']:
    print(df.groupby(col).selling_price.agg(['median', 'count']).astype(int), '\n')

age = df.groupby('vehicle_age').selling_price.agg(['median', 'count'])
age = age[age['count'] >= 20]
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(age.index, age['median'], marker='o', color=PURPLE, lw=3, markerfacecolor=YELLOW, markersize=9)
ax.fill_between(age.index, age['median'], color=LAVENDER, alpha=.35)
ax.yaxis.set_major_formatter(lakh); ax.set_title('Depreciation: median price vs vehicle age')
ax.set_xlabel('Vehicle age (years)'); ax.set_ylabel('Median price'); plt.show()
print(age.astype(int).T.to_string())

fig, ax = plt.subplots(1, 3, figsize=(17, 5))
for a, col, c in zip(ax, ['max_power', 'engine', 'km_driven'], [PURPLE, VIOLET, LAVENDER]):
    a.scatter(df[col], df.selling_price, s=8, alpha=.35, color=c)
    a.set_yscale('log'); a.yaxis.set_major_formatter(lakh); a.set_xlabel(col); a.set_title(f'Price vs {col}')
ax[2].set_xscale('log')
plt.tight_layout(); plt.show()

bp = df.groupby('brand').selling_price.agg(['median', 'count']).query('count >= 20').sort_values('median', ascending=False)
fig, ax = plt.subplots(figsize=(14, 5))
ax.bar(bp.index, bp['median'], color=[YELLOW if i < 5 else PURPLE for i in range(len(bp))], edgecolor=INK)
ax.yaxis.set_major_formatter(lakh); ax.tick_params(axis='x', rotation=45)
ax.set_title('Brand value: median price (brands with 20+ listings; top 5 in yellow)'); plt.show()
print(bp.astype(int).T.to_string())

corr = df.select_dtypes('number').corr()
plt.figure(figsize=(9, 6.5))
sns.heatmap(corr, annot=True, fmt='.2f', cmap=CMAP, vmin=-1, vmax=1, linewidths=1, linecolor='white')
plt.title('Correlation between numerical features'); plt.show()

X, y = df.drop(columns='selling_price'), df.selling_price
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RS)
print(X_train.shape, X_test.shape)

num_cols  = ['vehicle_age', 'km_driven', 'mileage', 'engine', 'max_power', 'seats']
high_card = ['brand', 'model']
low_card  = ['seller_type', 'fuel_type', 'transmission_type']

prep = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('te', Pipeline([('encode', TargetEncoder(target_type='continuous', cv=KFold(5, shuffle=True, random_state=RS))),
                     ('scale', StandardScaler())]), high_card),
    ('ohe', OneHotEncoder(handle_unknown='ignore', drop='first', sparse_output=False), low_card),
], verbose_feature_names_out=False)

def make_pipe(model):
    return Pipeline([('prep', clone(prep)), ('model', model)])

def evaluate_model(true, pred):
    return {'MAE': mean_absolute_error(true, pred),
            'RMSE': np.sqrt(mean_squared_error(true, pred)),
            'R2': r2_score(true, pred),
            'MAPE %': mean_absolute_percentage_error(true, pred) * 100}

cv = KFold(5, shuffle=True, random_state=RS)

models = {
    'Linear Regression': LinearRegression(),
    'Ridge': Ridge(),
    'Lasso': Lasso(),
    'K-Neighbors': KNeighborsRegressor(),
    'Decision Tree': DecisionTreeRegressor(random_state=RS),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=RS),
    'Gradient Boosting': GradientBoostingRegressor(random_state=RS),
}
rows = {}
for name, m in models.items():
    pipe = make_pipe(m)
    scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring='r2')
    pipe.fit(X_train, y_train)
    tr, te = evaluate_model(y_train, pipe.predict(X_train)), evaluate_model(y_test, pipe.predict(X_test))
    rows[name] = {'CV R2': scores['test_score'].mean(), 'CV std': scores['test_score'].std(),
                  'Train R2': tr['R2'], 'Test R2': te['R2'], 'Test RMSE': te['RMSE'],
                  'Test MAE': te['MAE'], 'Test MAPE %': te['MAPE %']}
results = pd.DataFrame(rows).T.sort_values('CV R2', ascending=False)
results.round(3)

order = results.index[::-1]
fig, ax = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
results.loc[order, ['Train R2', 'Test R2']].plot.barh(ax=ax[0], color=[LAVENDER, PURPLE], edgecolor=INK)
ax[0].set_title('R² (higher is better)'); ax[0].set_xlim(.5, 1.05); ax[0].legend(loc='upper center', bbox_to_anchor=(.5, -.08), ncol=2)
results.loc[order, 'Test RMSE'].plot.barh(ax=ax[1], color=YELLOW, edgecolor=INK)
ax[1].set_title('Test RMSE (lower is better)'); ax[1].xaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v/1e5:.1f}L'))
results.loc[order, 'Test MAE'].plot.barh(ax=ax[2], color=VIOLET, edgecolor=INK)
ax[2].set_title('Test MAE (lower is better)'); ax[2].xaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v/1e5:.1f}L'))
plt.tight_layout(); plt.show()

def log_model(pipe):
    return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)

scoring = {'R2': 'r2', 'MAE': 'neg_mean_absolute_error', 'MAPE': 'neg_mean_absolute_percentage_error'}
exp = {}
for name, est in {'Raw price': make_pipe(GradientBoostingRegressor(random_state=RS)),
                  'Log price': log_model(make_pipe(GradientBoostingRegressor(random_state=RS)))}.items():
    s = cross_validate(est, X_train, y_train, cv=cv, scoring=scoring)
    exp[name] = {'CV R2': s['test_R2'].mean(), 'CV MAE': -s['test_MAE'].mean(), 'CV MAPE %': -s['test_MAPE'].mean()*100}
pd.DataFrame(exp).T.round(3)

param = {
    'regressor__model__n_estimators': [200, 300, 500],
    'regressor__model__learning_rate': [0.03, 0.05, 0.1],
    'regressor__model__max_depth': [3, 4, 5],
    'regressor__model__min_samples_split': [5, 10, 20],
    'regressor__model__subsample': [0.8, 1.0],
    'regressor__model__loss': ['squared_error', 'huber'],
}
search = RandomizedSearchCV(log_model(make_pipe(GradientBoostingRegressor(random_state=RS))), param,
                            n_iter=20, cv=KFold(3, shuffle=True, random_state=RS),
                            scoring='neg_mean_absolute_percentage_error', random_state=RS)
search.fit(X_train, y_train)
best = search.best_estimator_
print('Best parameters:')
for k, v in search.best_params_.items():
    print(f'  {k.split("__")[-1]:18s}: {v}')
print(f'Best CV MAPE: {-search.best_score_:.2%}')

pred_tr, pred = best.predict(X_train), best.predict(X_test)
default = make_pipe(GradientBoostingRegressor(random_state=RS)).fit(X_train, y_train)
final_table = pd.DataFrame({
    'Default GB (test)': evaluate_model(y_test, default.predict(X_test)),
    'Tuned GB (train)': evaluate_model(y_train, pred_tr),
    'Tuned GB (test)': evaluate_model(y_test, pred)}).T
final_table.round(3)

res = y_test - pred
pct = res / y_test * 100
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
ax[0].scatter(y_test, pred, s=10, alpha=.5, color=PURPLE)
lim = [y_test.min(), y_test.max()]
ax[0].plot(lim, lim, color=YELLOW, lw=3); ax[0].set_xscale('log'); ax[0].set_yscale('log')
ax[0].xaxis.set_major_formatter(lakh); ax[0].yaxis.set_major_formatter(lakh)
ax[0].set_title('Actual vs predicted'); ax[0].set_xlabel('Actual'); ax[0].set_ylabel('Predicted')
ax[1].scatter(pred, pct, s=10, alpha=.5, color=VIOLET); ax[1].axhline(0, color=YELLOW, lw=3)
ax[1].set_xscale('log'); ax[1].xaxis.set_major_formatter(lakh); ax[1].set_ylim(-100, 75)
ax[1].set_title('Percentage residuals'); ax[1].set_xlabel('Predicted'); ax[1].set_ylabel('(actual - predicted) / actual %')
sns.histplot(pct.clip(-75, 75), bins=50, color=LAVENDER, edgecolor=INK, ax=ax[2])
ax[2].axvline(0, color=YELLOW, lw=3); ax[2].set_title('Error distribution (%)'); ax[2].set_xlabel('% error')
plt.tight_layout(); plt.show()
for t in (10, 20, 30):
    print(f'Predictions within ±{t}% of actual: {(pct.abs() <= t).mean():.1%}')

seg = pd.cut(y_test, [0, 3e5, 5e5, 8e5, 15e5, np.inf], labels=['<3L', '3-5L', '5-8L', '8-15L', '15L+'])
err = pd.DataFrame({'segment': seg, 'abs': res.abs(), 'pct': pct.abs()}).groupby('segment', observed=True).agg(
    cars=('abs', 'size'), MAE=('abs', 'mean'), MedianAPE=('pct', 'median'))
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
ax[0].bar(err.index.astype(str), err.MAE, color=PURPLE, edgecolor=INK); ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v/1e5:.1f}L'))
ax[0].set_title('Average rupee error by price band')
ax[1].bar(err.index.astype(str), err.MedianAPE, color=YELLOW, edgecolor=INK); ax[1].set_title('Median % error by price band')
plt.tight_layout(); plt.show()
err.round(1)

reg = best.regressor_
gb, pp = reg['model'], reg['prep']
Xtr_t, Xte_t = pp.transform(X_train), pp.transform(X_test)
curve = lambda Xm, yy: [mean_absolute_percentage_error(yy, np.exp(p))*100 for p in gb.staged_predict(Xm)]
tr_c, te_c = curve(Xtr_t, y_train), curve(Xte_t, y_test)
plt.figure(figsize=(11, 4.5))
plt.plot(tr_c, color=PURPLE, lw=3, label='Train'); plt.plot(te_c, color=YELLOW, lw=3, label='Test')
plt.title('Sequential boosting: error after each new tree'); plt.xlabel('Number of trees'); plt.ylabel('MAPE %'); plt.legend(); plt.show()
print(f'After 1 tree: {te_c[0]:.1f}% | after 50: {te_c[49]:.1f}% | after {len(te_c)}: {te_c[-1]:.1f}% (test)')

names = pp.get_feature_names_out()
rf = make_pipe(RandomForestRegressor(n_estimators=100, random_state=RS)).fit(X_train, y_train)
imp = pd.DataFrame({'Gradient Boosting (tuned)': gb.feature_importances_,
                    'Random Forest': rf['model'].feature_importances_}, index=names)
fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
for a, col, c in zip(ax, imp.columns, [PURPLE, YELLOW]):
    imp[col].sort_values().plot.barh(ax=a, color=c, edgecolor=INK); a.set_title(col)
plt.tight_layout(); plt.show()
imp.sort_values('Gradient Boosting (tuned)', ascending=False).head(6).round(3)

pi = permutation_importance(best, X_test, y_test, n_repeats=5, random_state=RS,
                            scoring='neg_mean_absolute_percentage_error')
perm = pd.Series(pi.importances_mean*100, index=X_test.columns).sort_values()
plt.figure(figsize=(10, 5)); perm.plot.barh(color=VIOLET, edgecolor=INK)
plt.title('Permutation importance'); plt.xlabel('Increase in MAPE (percentage points)'); plt.show()
print(perm[::-1].round(2).to_string())

sample = pd.DataFrame(Xte_t[:800], columns=names)
sv = shap.TreeExplainer(gb)(sample)
shap.plots.beeswarm(sv, max_display=12, color=CMAP.from_list('yp', [YELLOW, LAVENDER, PURPLE]), show=False)
plt.title('SHAP beeswarm: impact on log(price)'); plt.show()

i = 0
contrib = pd.Series(sv.values[i], index=names)
contrib = contrib[contrib.abs().sort_values(ascending=False).index][:8][::-1]
plt.figure(figsize=(10, 5))
effect = (np.exp(contrib) - 1) * 100
plt.barh(effect.index, effect.values, color=[PURPLE if v > 0 else YELLOW for v in effect], edgecolor=INK)
plt.axvline(0, color=INK); plt.xlabel('Effect on price (%)  |  purple raises, yellow lowers')
plt.title(f'Why car #{i} got its price'); plt.show()
print(X_test.iloc[i].to_string())
print(f'\nActual: ₹{y_test.iloc[i]:,.0f} | Predicted: ₹{pred[i]:,.0f}')

quantile = {q: log_model(make_pipe(GradientBoostingRegressor(loss='quantile', alpha=q, n_estimators=200,
                                                             max_depth=4, random_state=RS))).fit(X_train, y_train)
            for q in (0.1, 0.9)}
lo, hi = quantile[0.1].predict(X_test), quantile[0.9].predict(X_test)
print(f'Share of test prices inside the range: {((y_test >= lo) & (y_test <= hi)).mean():.1%} (nominal 80%)')

joblib.dump({'model': best, 'low': quantile[0.1], 'high': quantile[0.9],
             'known_models': sorted(X_train.model.unique())}, 'car_price_pipeline.pkl', compress=3)

bundle = joblib.load('car_price_pipeline.pkl')

def to_number(value):
    """Turn 1197, '1197 CC', '81.8 bhp' or '20.4 kmpl' into a number."""
    found = re.search(r'\d+(\.\d+)?', str(value).replace(',', ''))
    if not found:
        raise ValueError(f'No number found in {value!r}')
    return float(found.group())

def predict_car_price(car):
    row = dict(car)
    for col in num_cols:
        row[col] = to_number(row[col])
    frame = pd.DataFrame([row])[list(X_train.columns)]
    price = bundle['model'].predict(frame)[0]
    low = min(bundle['low'].predict(frame)[0], price)
    high = max(bundle['high'].predict(frame)[0], price)
    note = '' if row['model'] in bundle['known_models'] else 'Unseen model: treat with caution'
    return {'Estimate ₹': round(price, -3), 'Low ₹': round(low, -3), 'High ₹': round(high, -3), 'Note': note}

cars = {
    'Maruti Swift, 5 yrs': dict(brand='Maruti', model='Swift', vehicle_age=5, km_driven=40000, seller_type='Individual',
        fuel_type='Petrol', transmission_type='Manual', mileage='20.0 kmpl', engine='1197 CC', max_power='81.8 bhp', seats=5),
    'Hyundai Creta, 3 yrs': dict(brand='Hyundai', model='Creta', vehicle_age=3, km_driven=30000, seller_type='Dealer',
        fuel_type='Diesel', transmission_type='Automatic', mileage=17.0, engine=1582, max_power=126.2, seats=5),
    'BMW 5 series, 6 yrs': dict(brand='BMW', model='5', vehicle_age=6, km_driven=55000, seller_type='Dealer',
        fuel_type='Diesel', transmission_type='Automatic', mileage=18.1, engine=1995, max_power=188, seats=5),
}
pd.DataFrame({k: predict_car_price(v) for k, v in cars.items()}).T
